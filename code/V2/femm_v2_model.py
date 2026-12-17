"""Build and evaluate native FEMM models for the full-slot V2 geometry."""

from collections import Counter
from copy import deepcopy
import json
import math
import re
import subprocess
from threading import Timer
from time import perf_counter
from types import SimpleNamespace
from dataclasses import replace

import numpy as np
from shapely import STRtree, get_parts, polygonize_full, union_all
from shapely.affinity import rotate
from shapely.errors import GEOSException
from shapely.geometry import LineString, Point
from shapely.ops import polylabel

from femm_ga_model import FemmGA, MIN_ANGLE, SMART_MESH
from femm_model import femm_executable, rotate_xy, solve_models_visible, waveform_rows
from femm_v2_geometry import V2Geometry
from ga_optimizer import GAConfig, fitness
from run_femm_dxf_check import cycle_metrics, import_model
from run_femm_to_test import DESIGN, POSITIONS, SOURCE, arc_coordinates, prepare_template


MERGE_MM = 1e-6
BOUNDARY_MM = 4e-5
CANDIDATE_TIMEOUT_S = 45 * POSITIONS
GA_POPULATION = 120
GA_INITIAL_GENERATIONS = 60
EVALUATION_ERRORS = (OSError, ValueError, RuntimeError, GEOSException, subprocess.SubprocessError)


class NativeEdges:
    """Join the two sides of each slot seam and keep the radial cuts as arcs."""

    def __init__(self, model):
        self.model = model
        self.points = model.geometry['NumPoints']
        self.segments = model.geometry['NumSegments']
        self.arcs = model.geometry['NumArcSegments']
        used = {int(i) for edge in self.segments + self.arcs for i in edge[:2]}
        self.indices = {self.key(self.points[i][:2]): i for i in sorted(used)}
        self.segment_keys = {tuple(sorted(map(int, edge[:2]))) for edge in self.segments}

    @staticmethod
    def key(xy):
        return tuple(round(float(value), 6) for value in xy)

    def index(self, xy):
        key = self.key(xy)
        if key not in self.indices:
            self.indices[key] = len(self.points)
            self.points.append([*map(str, key), '0', '0'])
        return self.indices[key]

    def xy(self, i):
        return np.asarray(self.points[i][:2], dtype=float)

    def line(self, first, last):
        key = tuple(sorted((first, last)))
        if first != last and key not in self.segment_keys:
            self.segments.append([str(first), str(last), '-1', '0', '0', '0'])
            self.segment_keys.add(key)

    def add_stator(self, domains, candidates):
        radii = (domains[0].tooth.bore, domains[0].tooth.tip)
        circles = [{i for xy, i in self.indices.items() if abs(math.hypot(*xy) - radius) < BOUNDARY_MM}
                   for radius in radii]
        seams = [set() for _ in domains]
        for k, (domain, topology) in enumerate(zip(domains, candidates, strict=True)):
            # Node the air/steel/PM interfaces within this sector. PM boundaries
            # are already present in the air and steel polygon cuts.
            contours = union_all([shape.boundary for shape in (topology.air, topology.steel)
                                  if not shape.is_empty], grid_size=MERGE_MM)
            for contour in get_parts(contours):
                xy = np.asarray(contour.coords)
                local = domain.unwrap(xy)
                left = abs(local[:, 0] - domain.lower[0]) < BOUNDARY_MM
                right = abs(local[:, 0] - domain.upper[0]) < BOUNDARY_MM
                bore = abs(local[:, 1] - domain.lower[1]) < BOUNDARY_MM
                tip = abs(local[:, 1] - domain.upper[1]) < BOUNDARY_MM
                flags = np.column_stack((left, right, bore, tip))
                local[left, 0], local[right, 0] = domain.lower[0], domain.upper[0]
                local[bore, 1], local[tip, 1] = domain.lower[1], domain.upper[1]
                # Preserve normalized Cartesian PM corners through the polar
                # round trip. Only points on a domain boundary are snapped.
                xy[flags.any(axis=1)] = domain.xy(local[flags.any(axis=1)])
                internal = ~(flags[:-1] & flags[1:]).any(axis=1)
                for first, last in zip(xy[:-1][internal], xy[1:][internal], strict=True):
                    self.line(self.index(first), self.index(last))
                # Curved polygon tessellation points are unnecessary for the
                # native arcs. Keep only intersections and sector corners.
                anchors = (np.r_[False, internal] | np.r_[internal, False] | (flags.sum(axis=1) == 2))
                for active, indices in zip(flags.T, (seams[k - 1], seams[k], *circles), strict=True):
                    indices.update(self.index(point) for point in xy[active & anchors])
        for seam in seams:
            ordered = sorted(seam, key=lambda i: np.linalg.norm(self.xy(i)))
            for a, b in zip(ordered, ordered[1:]):
                self.line(a, b)
        for circle in circles:
            angles = {i: math.atan2(*self.xy(i)[::-1]) for i in circle}
            ordered = sorted(circle, key=angles.get)
            for first, last in zip(ordered, ordered[1:] + ordered[:1]):
                sweep = math.degrees((angles[last] - angles[first]) % math.tau)
                if sweep > 0:
                    self.arcs.append([str(first), str(last), str(sweep), '2', '0', '0', '0', '0'])

    def compact(self):
        used = sorted({int(i) for edge in self.segments + self.arcs for i in edge[:2]})
        ids = {old: str(new) for new, old in enumerate(used)}
        for edge in self.segments + self.arcs:
            edge[:2] = [ids[int(i)] for i in edge[:2]]
        self.model.geometry['NumPoints'] = [self.points[i] for i in used]


def label_faces(model, motor, replicas):
    """Assign material to actual closed faces and check fixed and PM labels."""
    nodes = np.asarray([row[:2] for row in model.geometry['NumPoints']], dtype=float)
    edges = [LineString(nodes[[int(row[0]), int(row[1])]]) for row in model.geometry['NumSegments']]
    for row in model.geometry['NumArcSegments']:
        a, b = nodes[[int(row[0]), int(row[1])]]
        sweep = float(row[2])
        xy = arc_coordinates(a, b, sweep, max(3, math.ceil(sweep / 0.15) + 1))
        xy[0], xy[-1] = a, b
        edges.append(LineString(xy))
    faces, cuts, dangles, invalid = polygonize_full(get_parts(union_all(edges, grid_size=MERGE_MM)))
    if invalid.length or cuts.length + dangles.length > 0.01:
        raise ValueError(f'Open or invalid CAD edges (cut {cuts.length:.4g} mm, dangle {dangles.length:.4g} mm)')
    faces = list(get_parts(faces))
    face_tree = STRtree(faces)
    labels = model.geometry['NumBlockLabels']
    occupied = set()
    for row in labels:
        matches = face_tree.query(Point(*map(float, row[:2])), predicate='within')
        if len(matches) != 1 or matches[0] in occupied:
            raise ValueError(f'Fixed FEMM label has no unique closed CAD face at {row[:2]}')
        occupied.add(matches[0])

    magnets = [pm for copies in replicas.values() for topology in copies for pm in topology.magnets]
    pm_tree = STRtree([pm.shape for pm in magnets])
    steel = union_all([*motor.fixed_steel.values(),
                       *(copy.steel for copies in replicas.values() for copy in copies)], grid_size=MERGE_MM)
    installed_pm_faces = Counter()
    for i, face in enumerate(faces):
        if i in occupied:
            continue
        if face.area < 1e-6:
            raise ValueError(f'Degenerate FEMM face ({face.area:.3g} mm²)')
        point = polylabel(face, tolerance=0.03)
        matches = pm_tree.query(point, predicate='within')
        angle, mesh_mm = 0, 1.2
        if len(matches):
            index, = matches
            magnet = magnets[index]
            if face.symmetric_difference(magnet.shape).area > 0.001:
                raise ValueError('A PM was clipped or divided by the FEMM geometry')
            material, angle, mesh_mm = 3, magnet.magnetization_deg, 0.45
            installed_pm_faces[index] += 1
        else:
            material = 2 if steel.covers(point) else 1
        labels.append([str(point.x), str(point.y), str(material), str(mesh_mm), '0', str(angle), '0', '0', '0'])
    if len(installed_pm_faces) != len(magnets) or any(count != 1 for count in installed_pm_faces.values()):
        raise ValueError('FEMM model is missing a unique label for each installed stator PM')
    return len(faces)


class V2NativeGeometry:
    def __init__(self, template, motor):
        self.template = template
        self.motor = motor
        names = re.findall(r'<BlockName>\s*=\s*"([^"]+)"', template.header)
        if names[:4] != ['Air', 'M235-35A', 'Y25', 'Copper']:
            raise ValueError(f'Unexpected FEMM material order: {names}')
        self.template.header = re.sub(r'(\[DoSmartMesh\]\s*=\s*)\d+', r'\g<1>0', template.header)
        self.template.geometry['NumBlockLabels'] = [
            row for row in template.geometry['NumBlockLabels'] if (row[2], row[6]) != ('2', '0')]
        points = np.asarray([p[:2] for p in template.geometry['NumPoints']], dtype=float)
        radii = np.array([radius for d in motor.domains.values() for radius in d.radii])
        retained = []
        for edge in template.geometry['NumArcSegments']:
            first, last = points[list(map(int, edge[:2]))]
            samples = arc_coordinates(first, last, float(edge[2]), 3)
            radius = np.linalg.norm(samples, axis=1)
            if not np.any(np.all(abs(radius[:, None] - radii) < BOUNDARY_MM, axis=0)):
                retained.append(edge)
        # The original DXF can have arcs spanning several sectors. Replace their
        # coincident portions with the new split circles exactly once.
        self.template.geometry['NumArcSegments'] = retained
        teeth = [SimpleNamespace(tooth=replace(d.tooth, half_angle=d.half_angle)) for d in motor.domains.values()]
        regions = prepare_template(template, teeth)
        self.domains = {name: [region for region in regions
                               if region.tooth.radial_sign == domain.tooth.radial_sign]
                        for name, domain in motor.domains.items()}

    def build(self, topology):
        model = deepcopy(self.template)
        replicas = self.motor.replicate(topology)
        edges = NativeEdges(model)
        for name, domains in self.domains.items():
            edges.add_stator(domains, replicas[name])
        edges.compact()
        return model, label_faces(model, self.motor, replicas)


def solve_headless(directory, models, times):
    """Use the V1 solve operations with V2 exit-code and position diagnostics."""
    program = directory / 'solve.py'
    program.write_text('from femm import *\nimport json\n'
                       f'for index, path in enumerate({[p.as_posix() for p in models]!r}):\n'
                       '    opendocument(path)\n'
                       '    mi_smartmesh(0)\n'
                       '    mi_analyze()\n'
                       '    mi_loadsolution()\n'
                       '    mo_groupselectblock(1)\n'
                       '    torque = mo_blockintegral(22)\n'
                       '    ia, _, la = mo_getcircuitproperties("Phase_A")\n'
                       '    ib, _, lb = mo_getcircuitproperties("Phase_B")\n'
                       '    ic, _, lc = mo_getcircuitproperties("Phase_C")\n'
                       '    print("POSITION " + json.dumps([index, torque, ia, ib, ic, la, lb, lc, '
                       'mo_numelements()]), flush=True)\n'
                       '    mo_close()\n'
                       '    mi_close()\n', encoding='utf-8')
    result = subprocess.run([str(femm_executable().resolve()), '-run', str(program)], cwd=directory,
                            capture_output=True, text=True, errors='replace', timeout=CANDIDATE_TIMEOUT_S)
    lines = [line.removeprefix('POSITION ') for line in result.stdout.splitlines() if line.startswith('POSITION ')]
    if result.returncode or len(lines) != len(times):
        diagnostics = (result.stderr.strip() or result.stdout.strip())[-1200:]
        raise RuntimeError(f'FEMM headless exit code {result.returncode}, '
                           f'{len(lines)}/{len(times)} positions completed. {diagnostics}')
    return waveform_rows([json.loads(line) for line in lines], times)


class FemmV2(FemmGA):
    """Use the V1 native FEMM import, rotor motion and operating conditions."""

    def __init__(self, baseline):
        self.motor = V2Geometry()
        config = GAConfig(population_size=GA_POPULATION, generations=GA_INITIAL_GENERATIONS,
                          mutation_rate=1 / self.motor.gene_count)
        super().__init__(config, baseline)
        self.rotor_cycle_deg = 6 * self.conditions['speed_rpm'] / self.conditions['frequency_hz']
        pole_span = 360 / 28
        if not math.isclose(self.rotor_cycle_deg / (2 * pole_span), 1, abs_tol=1e-9):
            raise ValueError('OPT sampling interval is not two rotor pole pitches')
        for shape in (self.motor.rotor, self.motor.rotor_pm):
            shifted = rotate(shape, self.rotor_cycle_deg, origin=(0, 0))
            if shape.symmetric_difference(shifted).area > 0.002:
                raise ValueError('The OPT rotor geometry does not repeat over the electrical cycle')
        labels = [(x, y, direction) for x, y, material, _, _, direction, _, moving in self.labels
                  if moving and material == 'Y25']
        if len(labels) != 28:
            raise ValueError('Expected 28 PMs in the OPT rotor')
        for x, y, direction in labels:
            a, b = rotate_xy(x, y, math.radians(self.rotor_cycle_deg))
            if not any(math.hypot(a - px, b - py) < 1e-4 and
                       abs(math.remainder(direction + self.rotor_cycle_deg - pd, 360)) < 1e-7
                       for px, py, pd in labels):
                raise ValueError('The OPT rotor PM magnetization does not repeat over the electrical cycle')

    def prepare_geometry(self):
        with self.scratch_directory('femm5_v2_template_') as directory:
            template = import_model(directory, SOURCE, self.labels, self.materials, self.variables,
                                    self.conditions, smart_mesh=SMART_MESH, min_angle=MIN_ANGLE)
        self.native = V2NativeGeometry(template, self.motor)

    def pm_metrics(self, topology):
        counts = self.motor.material_summary(topology)
        rotor = self.motor.rotor_pm_volume_cm3
        inner = counts['inner']['pm_volume_cm3']
        outer = counts['outer']['pm_volume_cm3']
        return dict(region_counts=counts, rotor_pm_volume_cm3=rotor, stator_pm_volume_inner_cm3=inner,
                    stator_pm_volume_outer_cm3=outer, total_pm_volume_cm3=rotor + inner + outer,
                    installed_stator_pm_count=sum(row['installed_pm_count'] for row in counts.values()))

    def evaluate(self, weights, visible):
        start = perf_counter()
        row = dict(status='failed', fitness=None, meets_torque_baseline=False, worker='visible' if visible else 'headless')
        stage = 'geometry'
        try:
            topology = self.motor.decode(weights)
            row.update(self.pm_metrics(topology))
            model, row['geometry_faces'] = self.native.build(topology)
            stage = 'solver'
            with self.scratch_directory('femm5_v2_candidate_') as directory:
                models = model.position_models(directory, self.variables, self.conditions, self.times)
                if visible:
                    waveform = self.solve_visible(models)
                else:
                    waveform = solve_headless(directory, models, self.times)
            stage = 'result extraction'
            if len(waveform) != POSITIONS or not all(math.isfinite(v) for sample in waveform for v in sample.values()):
                raise ValueError('Incomplete or non-finite FEMM waveform')
            if [sample['index'] for sample in waveform] != list(range(POSITIONS)):
                raise ValueError('Invalid FEMM snapshot order')
            mesh = [sample['mesh_elements'] for sample in waveform]
            if min(mesh) <= 0:
                raise ValueError('A solver snapshot has no mesh elements')
            metrics = cycle_metrics(waveform, self.conditions['frequency_hz'], self.baseline.resistance)
            torque, pf = metrics['average_torque_nm'], metrics['pf_common_flux_derivative']
            ripple = metrics['sampled_torque_ripple_pct']
            score = fitness(torque, pf, self.baseline.torque, self.baseline.power_factor, self.config.torque_penalty)
            if not all(math.isfinite(v) for v in (torque, pf, score)) or (
                    ripple is not None and not math.isfinite(ripple)):
                raise ValueError('Non-finite FEMM performance metrics')
            row.update(status='ok', average_torque_nm=torque, power_factor=pf, torque_ripple_pct=ripple,
                       fitness=score, meets_torque_baseline=torque >= self.baseline.torque, error='',
                       torque_per_total_pm_nm_cm3=torque / row['total_pm_volume_cm3'],
                       mesh_elements_min=min(mesh), mesh_elements_max=max(mesh), completed_positions=len(waveform))
        except EVALUATION_ERRORS as error:
            waveform = []
            row.update(error=f'{type(error).__name__}: {error}', failure_stage=stage)
        row['runtime_s'] = perf_counter() - start
        return row, waveform

    def solve_visible(self, models):
        if self.visible is None:
            self.open_visible_worker()
        gui = self.visible
        timer = Timer(CANDIDATE_TIMEOUT_S, gui.process.kill)
        timer.daemon = True
        timer.start()
        try:
            return solve_models_visible(gui, models, self.times)
        except (RuntimeError, OSError):
            self.close_visible_worker()
            raise
        finally:
            timer.cancel()
