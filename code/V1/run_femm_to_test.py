"""Run 20 random dual-stator NGNet candidates with FEMM 5."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from shapely import get_parts, polygonize, set_precision, STRtree, transform, union_all
from shapely.errors import GEOSException
from shapely.geometry import LineString, Point, box
from shapely.ops import polylabel

from femm_model import FemmPreview, ROOT, solve_models
from ngnet import NGNet, Tooth, parts
from run_femm_dxf_check import case_inputs, cycle_metrics, import_model, section_faces, write_csv

DESIGN = 'VM_6_28'
SOURCE = ROOT / 'data' / 'opt.dxf'
OUTPUT = ROOT / 'data' / 'femm5_ngnet'
REFERENCE = ROOT / 'data' / 'femm_dxf_test' / DESIGN / 'comparison.json'
POSITIONS = 32
SEED = 628
TOL = 2e-6


def arc_coordinates(start, end, degrees, count):
    start, end = np.asarray(start), np.asarray(end)
    chord = end - start
    sweep = math.radians(degrees)
    center = (start + end) / 2 + np.array([-chord[1], chord[0]]) / (2 * math.tan(sweep / 2))
    vector = start - center
    angle = math.atan2(vector[1], vector[0]) + np.linspace(0, sweep, count)
    return center + np.linalg.norm(vector) * np.column_stack((np.cos(angle), np.sin(angle)))


class Domain:
    """Unwrap one tooth sector so that its four exact boundaries are straight."""

    def __init__(self, net, sector):
        self.net = net
        self.tooth = net.tooth
        self.angle = 2 * math.pi * sector / self.tooth.repeats
        self.scale = self.tooth.half_width / math.radians(self.tooth.half_angle)
        width, depth = self.tooth.half_width, self.tooth.depth
        self.lower = np.array([-width, 0.0])
        self.upper = np.array([width, depth])
        self.rectangle = box(*self.lower, *self.upper)
        self.boundary_nodes = []

    def unwrap(self, points):
        angle = np.arctan2(points[:, 1], points[:, 0]) - self.angle
        angle = np.arctan2(np.sin(angle), np.cos(angle))
        radius = np.hypot(points[:, 0], points[:, 1])
        return np.column_stack((self.scale * angle, self.tooth.radial_sign * (radius - self.tooth.bore)))

    def xy(self, points):
        angle = np.asarray(points)[..., 0] / self.scale + self.angle
        radius = self.tooth.bore + self.tooth.radial_sign * np.asarray(points)[..., 1]
        return np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))

    def near_domain(self, points, tolerance):
        return np.all((self.lower - tolerance <= points) & (points <= self.upper + tolerance), axis=1)

    def remember_boundary(self, points):
        local = self.unwrap(points)
        boundary = np.any((abs(local - self.lower) < TOL) | (abs(local - self.upper) < TOL), axis=1)
        self.boundary_nodes = np.clip(local[self.near_domain(local, TOL) & boundary], self.lower, self.upper)

    def polygons(self, air):
        # The NGNet field is defined on the unwrapped sector at angle zero.
        def unwrap_at_zero(points):
            theta = np.arctan2(points[:, 1], points[:, 0])
            depth = self.tooth.radial_sign * (np.hypot(points[:, 0], points[:, 1]) - self.tooth.bore)
            return np.column_stack((self.scale * theta, depth))

        local = transform(air, unwrap_at_zero).simplify(0.035, preserve_topology=True)
        cut = set_precision(local, 1e-7).intersection(self.rectangle)
        steel = self.rectangle.difference(cut)
        return [(material, polygon) for material, shape in ((1, cut), (2, steel)) for polygon in parts(shape)]

    def split_edge(self, start, finish):
        delta = finish - start
        length = np.linalg.norm(delta)
        if length <= TOL:
            return
        position = (self.boundary_nodes - start) @ delta / length**2
        error = self.boundary_nodes - start - position[:, None] * delta
        split = position[(position > TOL / length) & (position < 1 - TOL / length)
                         & (np.linalg.norm(error, axis=1) < TOL)]
        points = [start, *(start + ratio * delta for ratio in sorted(split)), finish]
        circular = abs(delta[1]) < TOL
        for a, b in zip(points, points[1:]):
            if np.linalg.norm(b - a) <= TOL:
                continue
            if circular:
                yield a, b, math.degrees((b[0] - a[0]) / self.scale)
            else:
                # Limit chord error when mapping a long inclined line into the annulus.
                steps = max(1, math.ceil(abs(b[0] - a[0]) / 2.8))
                chord_points = np.linspace(a, b, steps + 1)
                for first, last in zip(chord_points, chord_points[1:]):
                    yield first, last, 0.0


def prepare_template(model, nets):
    regions = [Domain(net, sector) for net in nets for sector in range(net.tooth.repeats)]
    points = np.array([row[:2] for row in model.geometry['NumPoints']], dtype=float)
    for region in regions:
        region.remember_boundary(points)

    for section in ('NumSegments', 'NumArcSegments'):
        retained = []
        for edge in model.geometry[section]:
            a, b = points[[int(edge[0]), int(edge[1])]]
            samples = (arc_coordinates(a, b, float(edge[2]), 9) if section == 'NumArcSegments'
                       else np.linspace(a, b, 9))
            coordinates = [region.unwrap(samples) for region in regions]
            if any(region.near_domain(local, TOL).all() for region, local in zip(regions, coordinates)):
                continue
            if any(region.near_domain(local, -TOL).any() for region, local in zip(regions, coordinates)):
                raise ValueError(f'Imported edge crosses a design domain: {a} to {b}')
            retained.append(edge)
        model.geometry[section] = retained
    return regions


def assign_stator_materials(model, domains, original_steel):
    """Assign material to the actual closed CAD faces created by the tooth cuts."""
    geometry = model.geometry
    nodes = np.asarray([row[:2] for row in geometry['NumPoints']], dtype=float)
    edges = [LineString(nodes[[int(row[0]), int(row[1])]]) for row in geometry['NumSegments']]
    for row in geometry['NumArcSegments']:
        a, b = nodes[[int(row[0]), int(row[1])]]
        degrees = float(row[2])
        arc = arc_coordinates(a, b, degrees, max(3, math.ceil(degrees / 0.15) + 1))
        arc[0], arc[-1] = a, b
        edges.append(LineString(arc))
    # Noding resolves intersections and shared arcs for the label search only.
    # The FEMM geometry retains its original, exact arc and segment entities.
    faces = [face for face in get_parts(polygonize(get_parts(union_all(edges, grid_size=1e-6))))
             if face.area >= 0.001]
    tree = STRtree(faces)
    labels = geometry['NumBlockLabels']
    occupied = set()
    for row in labels:
        occupied.update(tree.query(Point(*map(float, row[:2])), predicate='within'))

    for index, face in enumerate(faces):
        if index in occupied:
            continue
        point = polylabel(face, tolerance=0.025)
        xy = np.asarray(point.coords)
        material = None
        for region, polygons in domains:
            local = Point(*region.unwrap(xy)[0])
            if region.rectangle.covers(local):
                material = next((kind for kind, poly in polygons if poly.covers(local)), None)
                if material is None:
                    raise ValueError('Could not assign material inside an NGNet region')
                break
        if material is None and any(steel.covers(point) for steel in original_steel):
            material = 2
        if material is not None:
            labels.append([str(point.x), str(point.y), str(material), '1.2', '0', '0', '0', '1', '0'])


def apply_topology(template, regions, outer_air, inner_air, original_steel):
    model = deepcopy(template)
    points = model.geometry['NumPoints']
    indices = {}
    for section in ('NumSegments', 'NumArcSegments'):
        for edge in model.geometry[section]:
            for index in map(int, edge[:2]):
                indices[tuple(round(float(value), 6) for value in points[index][:2])] = index

    def index_for(point):
        key = tuple(round(float(value), 6) for value in point)
        if key not in indices:
            indices[key] = len(points)
            points.append([*map(str, key), '0', '0'])
        return indices[key]

    rendered, domains = [], []
    for region in regions:
        polygons = region.polygons(outer_air if region.tooth.radial_sign == 1 else inner_air)
        domains.append((region, polygons))
        edges = set()
        for material, polygon in polygons:
            rings = [region.xy(ring.segmentize(0.35).coords)
                     for ring in (polygon.exterior, *polygon.interiors)]
            rendered.append((material, rings))
            for ring in (polygon.exterior, *polygon.interiors):
                coords = np.asarray(ring.coords)
                for start, finish in zip(coords, coords[1:]):
                    for a, b, sweep in region.split_edge(start, finish):
                        first, last = map(index_for, region.xy([a, b]))
                        if first == last:
                            continue
                        key = min(first, last), max(first, last)
                        if key in edges:
                            continue
                        edges.add(key)
                        if abs(sweep) > 1e-5:
                            if sweep < 0:
                                first, last = last, first
                            model.geometry['NumArcSegments'].append(
                                [str(first), str(last), str(abs(sweep)), '2', '0', '0', '0', '0'])
                        else:
                            model.geometry['NumSegments'].append([str(first), str(last), '-1', '0', '0', '0'])

    all_edges = model.geometry['NumSegments'] + model.geometry['NumArcSegments']
    used = sorted({int(i) for edge in all_edges for i in edge[:2]})
    compact = {old: str(new) for new, old in enumerate(used)}
    model.geometry['NumPoints'] = [points[index] for index in used]
    for edge in all_edges:
        edge[:2] = [compact[int(index)] for index in edge[:2]]
    assign_stator_materials(model, domains, original_steel)
    return model, rendered


def plot_topology(template, rendered, row, destination, details=()):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    from matplotlib.path import Path as PlotPath
    from matplotlib.patches import Patch, PathPatch

    fig = Figure(figsize=(6.6, 6.7), layout='tight')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    nodes = np.array([point[:2] for point in template.geometry['NumPoints']], dtype=float)
    lines = [nodes[[int(edge[0]), int(edge[1])]] for edge in template.geometry['NumSegments']]
    lines.extend(arc_coordinates(nodes[int(edge[0])], nodes[int(edge[1])], float(edge[2]), 90)
                 for edge in template.geometry['NumArcSegments'])
    ax.add_collection(LineCollection(lines, linewidths=0.55, colors='#6a8192'))
    for material, rings in rendered:
        path = PlotPath.make_compound_path(*(PlotPath(ring, closed=True) for ring in rings))
        ax.add_patch(PathPatch(path, facecolor='#e1f5f5' if material == 1 else '#224a61',
                               edgecolor='#277b78', linewidth=0.4))
    ax.legend(handles=[Patch(facecolor='#224a61', label='Steel in TO domain'),
                       Patch(facecolor='#e1f5f5', edgecolor='#277b78', label='Air in TO domain')],
              loc='lower right', fontsize=8, frameon=False)
    if row['status'] == 'ok':
        caption = (f"{row['average_torque_nm']:.3f} N·m  |  PF {row['power_factor']:.4f}"
                   f"  |  Ripple {row['torque_ripple_pct']:.2f}%")
    else:
        caption = 'Evaluation failed'
    title = '\n'.join((f"NGNet candidate {row['candidate']:02}", caption, *details))
    ax.set(xlim=(-81, 81), ylim=(-81, 81), aspect='equal', xlabel='x (mm)', ylabel='y (mm)', title=title)
    fig.savefig(destination, dpi=150, format='png')


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--headless', action='store_true', help='Skip the FEMM preview window')
    parser.add_argument('--export-models-only', action='store_true',
                        help='Export initial-position FEM models from saved weights without solving')
    options = parser.parse_args()
    if not 1 <= options.workers <= 20:
        parser.error('--workers must be between 1 and 20')
    drawing, labels, materials, variables, conditions, _ = case_inputs(SOURCE, DESIGN)
    faces = section_faces(drawing[1])
    original_steel = (faces[1][0], faces[42][1])
    archive = ROOT / 'Maxwell_archive' / 'OPT.aedt'
    nets = (NGNet(Tooth.read_outer(archive), (8, 4)), NGNet(Tooth.read_inner(archive), (6, 4)))
    reference = json.loads(REFERENCE.read_text())
    resistance = reference['phase_resistance_ohm']
    baseline = reference['femm']
    times = np.arange(POSITIONS) / (POSITIONS * conditions['frequency_hz'])
    weights_file = OUTPUT / 'weights.json'
    if options.export_models_only:
        manifest = json.loads(weights_file.read_text())
        if (manifest['source'] != SOURCE.name or manifest['design'] != DESIGN
                or manifest['operating_conditions'] != conditions):
            raise ValueError('Saved candidates do not match the current OPT model')
        population = np.asarray(manifest['weights'], dtype=float)
        if population.shape != (20, 56) or not np.isfinite(population).all():
            raise ValueError('Expected 20 saved candidates with 56 finite weights each')
    else:
        population = np.random.default_rng(SEED).uniform(-1, 1, (20, 56))
        manifest = {
            'seed': SEED, 'outer_centers': [8, 4], 'inner_centers': [6, 4],
            'positions': POSITIONS, 'smart_mesh': False, 'min_angle': 30, 'phase_resistance_ohm': resistance,
            'source': SOURCE.name, 'design': DESIGN, 'operating_conditions': conditions, 'weights': population.tolist(),
        }
    model_output = OUTPUT / 'models'
    model_output.mkdir(parents=True, exist_ok=True)
    if not options.export_models_only:
        weights_file.write_text(json.dumps(manifest, indent=2) + '\n')

    preview = None
    with tempfile.TemporaryDirectory(prefix='femm5_template_') as scratch:
        directory = Path(scratch)
        template = import_model(directory, SOURCE, labels, materials, variables, conditions,
                                smart_mesh=manifest['smart_mesh'], min_angle=manifest['min_angle'])
        if not options.headless and not options.export_models_only:
            try:
                preview = FemmPreview(OUTPUT)
                preview.show((directory / 'imported.fem').read_bytes())
            except Exception as error:
                preview = None
                print(f'FEMM preview unavailable. Solves will continue. {error}', flush=True)
    regions = prepare_template(template, nets)

    def build_model(weights):
        air = nets[0].air(weights[:32]), nets[1].air(weights[32:])
        return apply_topology(template, regions, *air, original_steel)

    if options.export_models_only:
        with tempfile.TemporaryDirectory(prefix='femm5_export_') as scratch:
            for index, weights in enumerate(population, 1):
                model, _ = build_model(weights)
                initial, = model.position_models(Path(scratch), variables, conditions, times[:1])
                (model_output / f'candidate_{index:02}.fem').write_bytes(initial.read_bytes())
        print(f'Exported 20 initial-position models to {model_output}.')
        return 0

    def evaluate(index, weights):
        row = dict(candidate=index, status='failed', average_torque_nm=None, power_factor=None,
                   torque_ripple_pct=None, fitness=None, error='')
        rendered, waveform, saved = [], [], None
        try:
            model, rendered = build_model(weights)
            with tempfile.TemporaryDirectory(prefix=f'femm5_ngnet_{index:02}_') as scratch:
                directory = Path(scratch)
                models = model.position_models(directory, variables, conditions, times)
                (model_output / f'candidate_{index:02}.fem').write_bytes(models[0].read_bytes())
                waveform = solve_models(directory, models, times)
                metrics = cycle_metrics(waveform, conditions['frequency_hz'], resistance)
                torque = metrics['average_torque_nm']
                pf = metrics['pf_common_flux_derivative']
                fitness = (torque / baseline['average_torque_nm'] + pf / baseline['pf_common_flux_derivative']) / 2
                if not np.isfinite([torque, pf, fitness]).all():
                    raise ValueError('Non-finite performance metrics')
                row.update(status='ok', average_torque_nm=torque, power_factor=pf, fitness=fitness,
                           torque_ripple_pct=metrics['sampled_torque_ripple_pct'])
                saved = models[0].read_bytes()
        except (OSError, ValueError, RuntimeError, GEOSException, subprocess.SubprocessError) as error:
            row['error'] = str(error)
        return row, rendered, waveform, saved

    print(f'{DESIGN}: 20 random NGNet cases, {POSITIONS} positions, {options.workers} FEMM 5 workers.', flush=True)
    results, waveforms = {}, {}
    best = None
    with ThreadPoolExecutor(max_workers=options.workers) as pool:
        jobs = [pool.submit(evaluate, index, weights) for index, weights in enumerate(population, 1)]
        for job in as_completed(jobs):
            row, rendered, waveform, saved = job.result()
            index = row['candidate']
            results[index] = row
            write_csv(OUTPUT / 'results.csv', [results[k] for k in sorted(results)])
            plot_topology(template, rendered, row, OUTPUT / f'candidate_{index:02}.png')
            if waveform:
                waveforms[index] = waveform
                write_csv(OUTPUT / 'waveforms.csv',
                          [dict(candidate=k, **sample) for k in sorted(waveforms) for sample in waveforms[k]])
            if saved is not None and (best is None or row['fitness'] > best['fitness']):
                best = row
                (OUTPUT / 'best_candidate.fem').write_bytes(saved)
            if preview is not None and saved is not None:
                try:
                    preview.show(saved)
                except Exception as error:
                    preview = None
                    print(f'FEMM preview closed. Solves will continue. {error}', flush=True)
            print(f"{index:02} {row['status']}: torque={row['average_torque_nm']}, "
                  f"PF={row['power_factor']}, ripple={row['torque_ripple_pct']} {row['error']}", flush=True)
    success = sum(row['status'] == 'ok' for row in results.values())
    print(f'{success}/20 solved. Output: {OUTPUT}', flush=True)
    return int(success != len(population))


if __name__ == '__main__':
    raise SystemExit(run())
