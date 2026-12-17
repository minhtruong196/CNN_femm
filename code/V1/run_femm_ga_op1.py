"""Run V1 air/steel optimization on the screened OP1 design."""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import file_digest
import json
import math
from pathlib import Path
from queue import SimpleQueue
import re
import sqlite3

import numpy as np
from shapely import orient_polygons, union_all
from shapely.geometry import Polygon

from femm_ga_model import Baseline, FemmGA
from femm_model import ROOT, femm_executable
from ga_checkpoint import Checkpoint, write_json
from ga_optimizer import DESIGN_VARIABLES, GAConfig, INNER_CENTERS, OUTER_CENTERS
from ngnet import NGNet, Tooth, parts
from run_femm_dxf_check import case_inputs, import_model, section_faces
from run_femm_ga import generation_target, lock_output, optimize, worker_count
from run_femm_to_test import Domain, POSITIONS, prepare_template


DESIGN = 'VM_6_29'
MIN_ANGLE = 25
DEFAULT_GENERATIONS = 50
OUTPUT = ROOT / 'data' / 'femm5_ga_v1_op1'
SOURCE = ROOT / 'data' / 'opt1.dxf'
INPUTS = ROOT / 'data' / 'femm5_op1.json'


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


class FemmOP1(FemmGA):
    def __init__(self, config):
        inputs = json.loads(INPUTS.read_text(encoding='utf-8'))
        if (inputs['version'], inputs['design'], inputs['dxf']) != (1, DESIGN, SOURCE.name):
            raise ValueError('Invalid OP1 input settings')
        if sha256(SOURCE) != inputs['dxf_sha256']:
            raise ValueError(f'{SOURCE.name} does not match the OP1 FEMM baseline')
        baseline = inputs['femm_baseline']
        if (baseline['min_angle_deg'], baseline['positions'], baseline['smart_mesh']) != (MIN_ANGLE, POSITIONS, False):
            raise ValueError('OP1 baseline does not match the GA solver setup')
        self.baseline = Baseline(baseline['torque'], baseline['power_factor'], baseline['resistance'])
        if not all(math.isfinite(value) and value > 0 for value in asdict(self.baseline).values()):
            raise ValueError('Invalid OP1 FEMM baseline values')
        self.config = config
        parameters = (inputs['geometry'], inputs['windings'], inputs['materials'], inputs['operating_conditions'])
        drawing, self.labels, self.materials, self.variables, self.conditions, _ = case_inputs(
            SOURCE, DESIGN, parameters=parameters)
        self.faces = section_faces(drawing[1])
        self.original_steel = self.faces[1][0], self.faces[42][1]
        teeth = inputs['tooth_heads']
        self.nets = (NGNet(Tooth(**teeth['outer']), OUTER_CENTERS),
                     NGNet(Tooth(**teeth['inner']), INNER_CENTERS))
        self.times = np.arange(POSITIONS) / (POSITIONS * self.conditions['frequency_hz'])
        self.visible = None
        self.deferred_cleanup = SimpleQueue()

    def specification(self):
        executable = femm_executable()
        code = Path(__file__)
        files = (SOURCE, INPUTS, code, executable, executable.with_name('femm_gui.exe'),
                 executable.parent.parent / 'pyfemm' / 'femm.py',
                 *(code.with_name(name) for name in ('femm_model.py', 'femm_ga_model.py', 'ga_optimizer.py',
                                                    'ngnet.py', 'run_femm_ga.py', 'run_femm_to_test.py',
                                                    'run_femm_dxf_check.py')))
        return dict(version=1, ga=asdict(self.config), design=DESIGN, min_angle=MIN_ANGLE,
                    smart_mesh=False, positions=POSITIONS, conditions=self.conditions,
                    dxf=SOURCE.relative_to(ROOT).as_posix(),
                    baseline_file=INPUTS.relative_to(ROOT).as_posix(),
                    baseline=asdict(self.baseline), input_sha256={path.name: sha256(path) for path in files})

    def prepare_geometry(self):
        with self.scratch_directory('femm5_v1_op1_template_') as directory:
            self.template = import_model(directory, SOURCE, self.labels, self.materials, self.variables,
                                         self.conditions, smart_mesh=False, min_angle=MIN_ANGLE)
        self.template.header = re.sub(r'(\[DoSmartMesh\]\s*=\s*)\d+', r'\g<1>0', self.template.header)
        self.regions = prepare_template(self.template, self.nets)


def export_domains(simulation):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch, PathPatch
    from matplotlib.path import Path as PlotPath

    grouped = [[Domain(net, sector) for sector in range(net.tooth.repeats)] for net in simulation.nets]
    regions = [[Polygon(d.xy(d.rectangle.exterior.segmentize(0.08).coords)) for d in group]
               for group in grouped]
    faces = simulation.faces
    windings = [union_all([faces[i][0] for i in layers]) for layers in (range(43, 55), range(30, 42))]
    rotor = union_all([faces[i][0] for i in range(2, 30)])
    rotor_pm = union_all([faces[i][0] for i in range(55, 83)])
    styles = {'Original stator steel': '#546778', 'Windings': '#c07942', 'Rotor steel': '#8896a7',
              'Rotor PM': '#a196bc', 'Outer V1 domain': '#4db4ac', 'Inner V1 domain': '#80c16e'}

    def draw(ax, shape, color, alpha=1):
        for poly in parts(orient_polygons(shape)):
            rings = [PlotPath(np.asarray(ring.coords), closed=True) for ring in (poly.exterior, *poly.interiors)]
            ax.add_patch(PathPatch(PlotPath.make_compound_path(*rings), facecolor=color,
                                   edgecolor='#314451', linewidth=0.45, alpha=alpha))

    def background(ax):
        for stator, coils in zip(simulation.original_steel, windings[::-1], strict=True):
            draw(ax, stator, styles['Original stator steel'])
            draw(ax, coils, styles['Windings'])
        draw(ax, rotor, styles['Rotor steel'])
        draw(ax, rotor_pm, styles['Rotor PM'])
        ax.set(aspect='equal', xlabel='x (mm)', ylabel='y (mm)')

    fig = Figure(figsize=(15, 6.8), layout='constrained')
    FigureCanvasAgg(fig)
    full, *closeups = fig.subplots(1, 3, gridspec_kw={'width_ratios': (1.2, 1, 1)})
    fig.suptitle('OP1 · VM_6_29 | V1 tooth-head design domains', fontweight='bold', fontsize=15)
    background(full)
    full.set(xlim=(-72, 72), ylim=(-72, 72), title='Full machine · 6 copies per stator')
    dimensions = {}
    for ax, name, group, shapes, coils in zip(closeups, ('Outer', 'Inner'), grouped, regions, windings, strict=True):
        color = styles[f'{name} V1 domain']
        for shape in shapes:
            draw(full, shape, color, 0.65)
        background(ax)
        draw(ax, shapes[0], color, 0.65)
        tooth = group[0].tooth
        xmin, ymin, xmax, ymax = shapes[0].bounds
        ax.set(xlim=(xmin - 6, xmax + 6), ylim=(ymin - 4, ymax + 4),
               title=f'{name} stator · ±{tooth.half_angle:.2f}°\nRadial depth {tooth.depth:.2f} mm')
        overlap = max(shape.intersection(coils).area for shape in shapes)
        if overlap > 0.002:
            raise ValueError(f'{name} OP1 design domain overlaps windings by {overlap:.6f} mm²')
        dimensions[name.lower()] = dict(bore_radius_mm=tooth.bore, tip_radius_mm=tooth.tip,
                                        half_angle_deg=tooth.half_angle, depth_mm=tooth.depth,
                                        max_winding_overlap_mm2=overlap)
    fig.legend(handles=[Patch(facecolor=color, label=label) for label, color in styles.items()],
               loc='outside lower center', ncol=3, frameon=False)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / 'op1_design_domains.png', dpi=165)
    write_json(OUTPUT / 'op1_design_domains.json', dict(design=DESIGN, design_variables=DESIGN_VARIABLES,
                                                       min_angle_deg=MIN_ANGLE, domains=dimensions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domains-only', action='store_true', help='Export domain images without starting FEMM.')
    parser.add_argument('--workers', help='Parallel FEMM workers. Default: 5.')
    parser.add_argument('--generations', type=int, help='Total generation target, including a saved checkpoint.')
    args = parser.parse_args()
    if args.generations is not None and args.generations < 1:
        parser.error('--generations must be at least 1')
    try:
        config = GAConfig(generations=args.generations or DEFAULT_GENERATIONS)
        simulation = FemmOP1(config)
        export_domains(simulation)
        if args.domains_only:
            print(f'OP1 domain images: {OUTPUT}', flush=True)
            return 0
        workers = min(worker_count(args.workers), config.population_size)
        with lock_output(OUTPUT), closing(sqlite3.connect(OUTPUT / 'checkpoint.sqlite3')) as db:
            checkpoint = Checkpoint(db, simulation.specification())
            target = generation_target(checkpoint, args.generations)
            checkpoint.set_generation_target(target)
            simulation.config = replace(config, generations=target)
            print(f'OP1 V1: {config.population_size} × {target}, {DESIGN_VARIABLES} variables, '
                  f'Min Angle {MIN_ANGLE}°, {workers} workers. Output: {OUTPUT}')
            try:
                return optimize(checkpoint, simulation, OUTPUT, workers)
            finally:
                simulation.retry_deferred_cleanup()
    except KeyboardInterrupt:
        print('Stopped. Open the same runner to resume the OP1 checkpoint.', flush=True)
        return 130
    except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyError) as error:
        parser.exit(1, f'OP1 V1 could not complete: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
