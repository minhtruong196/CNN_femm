"""Evaluate GA chromosomes through the validated FEMM 5 NGNet pipeline."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import file_digest
import json
import math
from pathlib import Path
from queue import SimpleQueue
import shutil
import subprocess
import tempfile
import time

import numpy as np
from shapely import set_precision, union_all
from shapely.errors import GEOSException

from femm_model import FemmGui, FemModel, ROOT, femm_executable, solve_models, solve_models_visible
from ga_optimizer import INNER_CENTERS, OUTER_CENTERS, OUTER_WEIGHTS, fitness
from ngnet import NGNet, Tooth, parts
from run_femm_dxf_check import case_inputs, cycle_metrics, import_model, section_faces
from run_femm_to_test import DESIGN, POSITIONS, SOURCE, apply_topology, plot_topology, prepare_template


BASELINE_FILE = ROOT / 'data' / 'femm5_checks' / DESIGN / 'comparison.json'
OPT_INPUTS = ROOT / 'data' / 'femm5_opt.json'
SMART_MESH = False
MIN_ANGLE = 30
SHARING_VIOLATIONS = (32, 33)
CLEANUP_DELAYS = (0, 0.1, 0.25, 0.5, 1.0)


@dataclass(frozen=True)
class Baseline:
    torque: float
    power_factor: float
    resistance: float


def load_baseline(path=BASELINE_FILE):
    data = json.loads(path.read_text(encoding='utf-8'))
    if (data['design'], data['dxf'], data['smart_mesh'], data['min_angle_deg'], data['femm_positions']) != (
            DESIGN, SOURCE.name, SMART_MESH, MIN_ANGLE, POSITIONS):
        raise ValueError(f'Saved baseline does not match the validated OPT setup: {path}')
    femm = data['femm']
    baseline = Baseline(femm['average_torque_nm'], femm['pf_common_flux_derivative'],
                        data['phase_resistance_ohm'])
    if not all(math.isfinite(value) and value > 0 for value in asdict(baseline).values()):
        raise ValueError(f'Invalid FEMM OPT baseline: {path}')
    return baseline


def load_opt_inputs(path=OPT_INPUTS):
    data = json.loads(path.read_text(encoding='utf-8'))
    if (data['version'], data['design'], data['dxf']) != (1, DESIGN, SOURCE.name):
        raise ValueError(f'Input data does not match the validated OPT design: {path}')
    return data


def material_region_counts(domain, air):
    # Count on a common grid so roundoff at the clipped boundary cannot
    # create a thin steel rim or join otherwise separate steel regions.
    precision = 1e-7
    rectangle = set_precision(domain.rectangle, precision)
    cut = union_all([polygon for kind, polygon in domain.polygons(air) if kind == 1],
                    grid_size=precision).intersection(rectangle)
    return dict(air=len(parts(cut)), steel=len(parts(rectangle.difference(cut))))


def remove_scratch(directory):
    """Retry Windows sharing violations and return any remaining cleanup error."""
    for delay in CLEANUP_DELAYS:
        if delay:
            time.sleep(delay)
        try:
            shutil.rmtree(directory)
            return None
        except OSError as error:
            if isinstance(error, FileNotFoundError) and not directory.exists():
                return None
            if getattr(error, 'winerror', None) not in SHARING_VIOLATIONS or delay == CLEANUP_DELAYS[-1]:
                return error


class FemmGA:
    def __init__(self, config, baseline):
        self.config = config
        self.baseline = baseline
        inputs = load_opt_inputs()
        parameters = (inputs['geometry'], inputs['windings'], inputs['materials'], inputs['operating_conditions'])
        drawing, self.labels, self.materials, self.variables, self.conditions, _ = case_inputs(
            SOURCE, DESIGN, parameters=parameters)
        faces = section_faces(drawing[1])
        self.original_steel = (faces[1][0], faces[42][1])
        teeth = inputs['tooth_heads']
        self.nets = (NGNet(Tooth(**teeth['outer']), OUTER_CENTERS),
                     NGNet(Tooth(**teeth['inner']), INNER_CENTERS))
        self.times = np.arange(POSITIONS) / (POSITIONS * self.conditions['frequency_hz'])
        self.visible = None
        self.deferred_cleanup = SimpleQueue()

    def specification(self):
        executable = femm_executable()
        files = (SOURCE, OPT_INPUTS, executable, executable.with_name('femm_gui.exe'),
                 *[Path(__file__).with_name(name) for name in (
                     'ngnet.py', 'run_femm_to_test.py', 'run_femm_dxf_check.py', 'femm_model.py',
                     'femm_ga_model.py', 'ga_optimizer.py')])
        hashes = {}
        for path in files:
            with path.open('rb') as stream:
                hashes[path.name] = file_digest(stream, 'sha256').hexdigest()
        return dict(version=1, ga=asdict(self.config), design=DESIGN, positions=POSITIONS,
                    smart_mesh=SMART_MESH, min_angle=MIN_ANGLE, outer_centers=list(OUTER_CENTERS),
                    inner_centers=list(INNER_CENTERS), conditions=self.conditions,
                    baseline_file=BASELINE_FILE.relative_to(ROOT).as_posix(),
                    baseline=asdict(self.baseline), input_sha256=hashes)

    def prepare_geometry(self):
        with self.scratch_directory('femm5_ga_template_') as directory:
            self.template = import_model(directory, SOURCE, self.labels, self.materials, self.variables,
                                         self.conditions, smart_mesh=SMART_MESH, min_angle=MIN_ANGLE)
        self.regions = prepare_template(self.template, self.nets)

    @contextmanager
    def scratch_directory(self, prefix):
        directory = Path(tempfile.mkdtemp(prefix=prefix))
        try:
            yield directory
        finally:
            # A filesystem cleanup error must not replace a solver result or error.
            error = remove_scratch(directory)
            if error is not None:
                self.deferred_cleanup.put(directory)
                print(f'FEMM scratch cleanup deferred for {directory}. {error}', flush=True)

    def retry_deferred_cleanup(self):
        while not self.deferred_cleanup.empty():
            directory = self.deferred_cleanup.get()
            error = remove_scratch(directory)
            if error is not None:
                print(f'FEMM scratch directory could not be removed: {directory}. {error}', flush=True)

    def open_visible_worker(self):
        self.visible = FemmGui()

    def close_visible_worker(self):
        if self.visible is not None:
            self.visible.close()
            self.visible = None

    def air_domains(self, weights):
        return self.nets[0].air(weights[:OUTER_WEIGHTS]), self.nets[1].air(weights[OUTER_WEIGHTS:])

    def evaluate(self, weights, visible):
        try:
            model, _ = apply_topology(self.template, self.regions, *self.air_domains(weights), self.original_steel)
            with self.scratch_directory('femm5_ga_candidate_') as directory:
                models = model.position_models(directory, self.variables, self.conditions, self.times)
                if visible:
                    waveform = self.solve_visible(models)
                else:
                    waveform = solve_models(directory, models, self.times)
                if not all(math.isfinite(value) for sample in waveform for value in sample.values()):
                    raise ValueError('Non-finite waveform values')
            metrics = cycle_metrics(waveform, self.conditions['frequency_hz'], self.baseline.resistance)
            torque = metrics['average_torque_nm']
            pf = metrics['pf_common_flux_derivative']
            ripple = metrics['sampled_torque_ripple_pct']
            score = fitness(torque, pf, self.baseline.torque, self.baseline.power_factor, self.config.torque_penalty)
            if not all(math.isfinite(value) for value in (torque, pf, score)) or (
                    ripple is not None and not math.isfinite(ripple)):
                raise ValueError('Non-finite performance metrics')
            return dict(status='ok', average_torque_nm=torque, power_factor=pf, torque_ripple_pct=ripple,
                        fitness=score, meets_torque_baseline=torque >= self.baseline.torque, error=''), waveform
        except (OSError, ValueError, RuntimeError, GEOSException, subprocess.SubprocessError) as error:
            return dict(status='failed', fitness=None, meets_torque_baseline=False, error=str(error)), []

    def solve_visible(self, models):
        if self.visible is None:
            self.open_visible_worker()
        try:
            return solve_models_visible(self.visible, models, self.times)
        except RuntimeError:
            # Release any open position files before removing the scratch folder.
            self.close_visible_worker()
            raise

    def export_selected(self, row, directory):
        air = self.air_domains(np.asarray(row['weights']))
        domains = [next(region for region in self.regions if region.net is net) for net in self.nets]
        counts = {name: material_region_counts(domain, shape)
                  for name, domain, shape in zip(('outer', 'inner'), domains, air, strict=True)}
        model, rendered = apply_topology(self.template, self.regions, *air, self.original_steel)
        initial, = model.position_models(directory, self.variables, self.conditions, self.times[:1])
        details = [f"Generation {row['generation']}  |  Fitness {row['fitness']:.6f}"]
        details.extend(f"{name.capitalize()} stator · Air regions {count['air']}  |  Steel regions {count['steel']}"
                       for name, count in counts.items())
        plot_topology(FemModel(initial), rendered, row, directory / 'best_candidate.png', details)
        initial.rename(directory / 'best_candidate.fem')
        return counts
