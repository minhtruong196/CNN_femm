"""Run or resume Vernier V2 Stage 2: 20 random topologies in FEMM 5."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from hashlib import file_digest
import json
import math
from pathlib import Path
import sqlite3
from textwrap import shorten
from time import perf_counter

import numpy as np

from shared_pipeline import V1_CODE
from femm_ga_model import BASELINE_FILE, MIN_ANGLE, OPT_INPUTS, SMART_MESH, load_baseline
from femm_model import FemModel, ROOT, femm_executable
from femm_v2_model import EVALUATION_ERRORS, FemmV2, V2NativeGeometry
from ga_checkpoint import Checkpoint, RESULT_FIELDS, WAVEFORM_FIELDS, atomic_output, write_csv, write_json
from run_femm_ga import equivalent_layout_inputs, evaluate_generation, lock_output, worker_count
from run_femm_to_test import DESIGN, POSITIONS, SOURCE
from run_femm_v2_geometry import figure, legend, paint_motor, paint_topology


OUTPUT = ROOT / 'data' / 'femm5_v2_screening'
V1_SUMMARY = ROOT / 'data' / 'femm5_ga_v1' / 'summary.json'
CASE_COUNT = 20
SEED = 20628


def specification(simulation):
    executable = femm_executable()
    code = Path(__file__).parent
    files = [SOURCE, OPT_INPUTS, BASELINE_FILE, executable, executable.with_name('femm_gui.exe'),
             executable.parent.parent / 'pyfemm' / 'femm.py',
             *(code / name for name in ('femm_v2_geometry.py', 'femm_v2_model.py')),
             *(V1_CODE / name for name in ('ngnet.py', 'femm_model.py', 'run_femm_dxf_check.py',
                                         'run_femm_to_test.py', 'femm_ga_model.py', 'ga_optimizer.py'))]
    hashes = {}
    for path in files:
        with path.open('rb') as source:
            hashes[path.name] = file_digest(source, 'sha256').hexdigest()
    return dict(kind='vernier_v2_screening', version=1, input_sha256=hashes,
                ga=dict(generations=1, population_size=CASE_COUNT, seed=SEED),
                positions=POSITIONS, min_angle=MIN_ANGLE, smart_mesh=SMART_MESH,
                variables=simulation.motor.gene_count,
                conditions=simulation.conditions, rotor_cycle_deg=simulation.rotor_cycle_deg,
                baseline=asdict(simulation.baseline), torque_penalty=simulation.config.torque_penalty)


def compare(row, baseline, rotor_volume):
    return dict(average_torque_nm=row['average_torque_nm'], power_factor=row['power_factor'],
                torque_ripple_pct=row.get('torque_ripple_pct'),
                torque_delta_pct=100 * (row['average_torque_nm'] / baseline.torque - 1),
                power_factor_delta_pct=100 * (row['power_factor'] / baseline.power_factor - 1),
                total_pm_volume_cm3=row.get('total_pm_volume_cm3', rotor_volume),
                torque_per_total_pm_nm_cm3=row.get('torque_per_total_pm_nm_cm3',
                                                   row['average_torque_nm'] / rotor_volume))


def load_v1_comparison(baseline, rotor_volume):
    try:
        selected = json.loads(V1_SUMMARY.read_text(encoding='utf-8'))['selected']
        if selected['status'] == 'ok':
            return dict(generation=selected['generation'], candidate=selected['candidate'],
                        **compare(selected, baseline, rotor_volume))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def format_value(row, key, decimals):
    value = row.get(key)
    return f'{value:.{decimals}f}' if value is not None else '—'


def render_candidate(simulation, row, destination, title):
    motor = simulation.motor
    fig = figure((9, 9.6), title)
    ax = fig.subplots()
    paint_motor(ax, motor, simulation.conditions['initial_rotor_deg'])
    try:
        topology = motor.decode(row['weights'])
        for copies in motor.replicate(topology).values():
            for copy in copies:
                paint_topology(ax, copy)
        metrics = dict(simulation.pm_metrics(topology), **row)
    except EVALUATION_ERRORS:
        metrics = row
    counts = [' · '.join((name.capitalize(), f'Air {data["air_regions"]}',
                          f'Steel {data["steel_regions"]}', f'PM {data["pm_regions"]}'))
              for name, data in metrics.get('region_counts', {}).items()]
    title = [f"Torque {format_value(row, 'average_torque_nm', 4)} N·m  ·  PF "
             f"{format_value(row, 'power_factor', 4)}  ·  Ripple {format_value(row, 'torque_ripple_pct', 2)}%"
             f"  ·  Fitness {format_value(row, 'fitness', 5)}", *counts,
             f"PM volume (cm³)  ·  Rotor {format_value(metrics, 'rotor_pm_volume_cm3', 2)}  ·  "
             f"Inner {format_value(metrics, 'stator_pm_volume_inner_cm3', 2)}  ·  "
             f"Outer {format_value(metrics, 'stator_pm_volume_outer_cm3', 2)}  ·  "
             f"Total {format_value(metrics, 'total_pm_volume_cm3', 2)}",
             f"Installed stator PMs {metrics.get('installed_stator_pm_count', '—')}  ·  "
             f"Torque / total PM volume {format_value(row, 'torque_per_total_pm_nm_cm3', 4)} N·m/cm³"]
    if row['status'] == 'failed':
        title.append(shorten(f"Failed ({row['failure_stage']}) · {row['error']}", 100, placeholder='…'))
    ax.set(xlim=(-72, 72), ylim=(-72, 72), title='\n'.join(title))
    legend(fig, ['Air', 'Steel', 'PM', 'Fixed stator steel', 'Winding', 'Rotor PM', 'Air gaps'])
    with atomic_output(destination, binary=True) as stream:
        fig.savefig(stream, dpi=145, format='png')


def export_png(simulation, row):
    candidate = row['candidate']
    render_candidate(simulation, row, OUTPUT / f'candidate_{candidate:02}.png',
                     f'Vernier V2 | Screening candidate {candidate:02}')


def fem_region_counts(simulation, model, stats):
    counts_by_stator = {}
    for name, domain in simulation.motor.domains.items():
        inner_radius, outer_radius = domain.radii
        counts = Counter()
        for label in model.geometry['NumBlockLabels']:
            x, y = map(float, label[:2])
            radius = math.hypot(x, y)
            angle = math.degrees(math.atan2(y, x))
            if (label[6] == '0' and inner_radius < radius < outer_radius
                    and -domain.half_angle <= angle < domain.half_angle):
                counts[label[2]] += 1
        counts_by_stator[name] = dict(stats[name], air_regions=counts['1'], steel_regions=counts['2'],
                                      pm_regions=counts['3'])
    return counts_by_stator


def export_models(simulation, rows):
    if not rows:
        return []
    output = OUTPUT / 'models'
    output.mkdir(exist_ok=True)
    native = getattr(simulation, 'native', None)
    use_saved_pose = native is None
    if use_saved_pose:
        # The archived OPT model is already at the first rotor position.
        setup = json.loads(BASELINE_FILE.with_name('setup.json').read_text(encoding='utf-8'))
        if setup['initial_rotor_deg'] != simulation.conditions['initial_rotor_deg']:
            raise ValueError('The archived OPT model does not match the screening rotor position')
        template = FemModel(BASELINE_FILE.with_name(f'{DESIGN}.fem'))
        native = V2NativeGeometry(template, simulation.motor)
    exported = []
    with simulation.scratch_directory('femm5_v2_screening_export_') as scratch:
        for row in rows:
            name = f"candidate_{row['candidate']:02}.fem"
            destination = output / name
            if not destination.exists():
                try:
                    model, _ = native.build(simulation.motor.decode(row['weights']))
                    if use_saved_pose:
                        initial = scratch / 'model.fem'
                        model.write(initial)
                    else:
                        initial, = model.position_models(scratch, simulation.variables,
                                                         simulation.conditions, simulation.times[:1])
                    with atomic_output(destination, binary=True) as stream:
                        stream.write(initial.read_bytes())
                except EVALUATION_ERRORS as error:
                    print(f'Could not export {name}: {error}', flush=True)
                    continue
            exported.append(f'models/{name}')
    print(f'Exported or found {len(exported)}/{len(rows)} initial-position FEM models in {output}.', flush=True)
    return exported


def export_results(checkpoint, simulation):
    rows = list(checkpoint.rows(1))
    completed = [row for row in rows if row['status'] != 'pending']
    ok = [row for row in completed if row['status'] == 'ok']
    failed = [row for row in completed if row['status'] == 'failed']
    models = export_models(simulation, completed)
    for row in completed:
        path = OUTPUT / 'models' / f"candidate_{row['candidate']:02}.fem"
        if path.is_file():
            row['region_counts_source'] = 'femm_faces'
            row['region_counts'] = fem_region_counts(simulation, FemModel(path), row['region_counts'])
        elif row.get('region_counts'):
            row['region_counts_source'] = 'ngnet_polygons'
        for name, counts in row.get('region_counts', {}).items():
            for field in ('air_regions', 'steel_regions', 'pm_regions', 'pm_overlap_rejections'):
                row[f'{name}_{field}'] = counts[field]
    extra_fields = ('worker', 'runtime_s', 'failure_stage', 'geometry_faces', 'region_counts_source',
                    'completed_positions',
                    'mesh_elements_min', 'mesh_elements_max', 'rotor_pm_volume_cm3',
                    'stator_pm_volume_inner_cm3', 'stator_pm_volume_outer_cm3', 'total_pm_volume_cm3',
                    'installed_stator_pm_count', 'torque_per_total_pm_nm_cm3',
                    *(f'{name}_{field}' for name in ('outer', 'inner')
                      for field in ('air_regions', 'steel_regions', 'pm_regions', 'pm_overlap_rejections')))
    write_csv(OUTPUT / 'results.csv', (*RESULT_FIELDS, *extra_fields), rows)
    write_json(OUTPUT / 'weights.json', {'configuration': checkpoint.specification,
                                        'candidates': [{'candidate': row['candidate'], 'weights': row['weights']}
                                                       for row in rows]})
    samples = (dict(evaluation=key, **sample) for key, waveform in checkpoint.db.execute(
        'SELECT id, waveform FROM evaluations WHERE ok = 1 ORDER BY id') for sample in json.loads(waveform))
    write_csv(OUTPUT / 'waveforms.csv', WAVEFORM_FIELDS, samples)
    baseline = simulation.baseline
    rotor = simulation.motor.rotor_pm_volume_cm3
    eligible = [row for row in ok if row['meets_torque_baseline']]
    best = max(ok, key=lambda row: row['fitness'], default=None)
    selected = max(eligible, key=lambda row: row['fitness'], default=None)
    sessions = [dict(workers=workers, wall_s=elapsed) for workers, elapsed in checkpoint.db.execute(
        'SELECT workers, elapsed FROM screening_sessions ORDER BY id')]
    summary = dict(status='complete' if len(completed) == CASE_COUNT else 'partial', candidates=CASE_COUNT,
                   successful=len(ok), failed=len(failed), pending=CASE_COUNT - len(completed),
                   run_sessions=sessions, worker_results=dict(Counter(row['worker'] for row in completed)),
                   nominal_positions=CASE_COUNT * POSITIONS, successful_positions=len(ok) * POSITIONS,
                   solve_wall_s=sum(session['wall_s'] for session in sessions),
                   candidate_runtime_s=sum(row['runtime_s'] for row in completed),
                   rotor_cycle_deg=simulation.rotor_cycle_deg, rotor_step_deg=simulation.rotor_cycle_deg / POSITIONS,
                   baseline=dict(average_torque_nm=baseline.torque, power_factor=baseline.power_factor,
                                 rotor_pm_volume_cm3=rotor, torque_per_total_pm_nm_cm3=baseline.torque / rotor),
                   v1_at_export=load_v1_comparison(baseline, rotor),
                   best_successful=best, best_meeting_opt_torque=selected,
                   best_vs_opt=compare(best, baseline, rotor) if best else None,
                   failures=[{key: row[key] for key in ('candidate', 'worker', 'failure_stage', 'error')}
                             for row in failed])
    summary['initial_position_models'] = models
    write_json(OUTPUT / 'summary.json', summary)
    for row in completed:
        export_png(simulation, row)
    print(f'{len(ok)}/{CASE_COUNT} successful, {len(failed)} failed. Output: {OUTPUT}', flush=True)
    return int(len(ok) != CASE_COUNT)


def screen(simulation, workers, export_models_only=False):
    spec = specification(simulation)
    if export_models_only and not (OUTPUT / 'checkpoint.sqlite3').is_file():
        raise ValueError(f'No existing screening checkpoint in {OUTPUT}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with lock_output(OUTPUT), closing(sqlite3.connect(OUTPUT / 'checkpoint.sqlite3')) as db:
        checkpoint = Checkpoint(db, spec, equivalent_inputs=equivalent_layout_inputs(spec['input_sha256']))
        if export_models_only:
            rows = [row for row in checkpoint.rows(1) if row['status'] != 'pending']
            return int(len(export_models(simulation, rows)) != len(rows))
        db.execute('CREATE TABLE IF NOT EXISTS screening_sessions '
                   '(id INTEGER PRIMARY KEY, workers INTEGER NOT NULL, elapsed REAL NOT NULL)')
        if checkpoint.latest_generation() is None:
            rng = np.random.default_rng(SEED)
            population = [simulation.motor.random_genes(rng).tolist() for _ in range(CASE_COUNT)]
            checkpoint.add_generation(1, population, rng.bit_generator.state)
        interrupted = False
        if checkpoint.pending(1):
            start = perf_counter()
            try:
                simulation.prepare_geometry()
                print(f'Stage 2: {CASE_COUNT} V2 cases, {POSITIONS} positions, {workers} workers (1 visible).',
                      flush=True)
                evaluate_generation(checkpoint, 1, simulation, workers)
            except KeyboardInterrupt:
                interrupted = True
            finally:
                simulation.close_visible_worker()
                simulation.retry_deferred_cleanup()
                with db:
                    db.execute('INSERT INTO screening_sessions(workers, elapsed) VALUES (?, ?)',
                               (workers, perf_counter() - start))
        result = export_results(checkpoint, simulation)
        return 130 if interrupted else result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', help='Parallel FEMM workers. Default for empty or invalid input: 5.')
    parser.add_argument('--export-models-only', action='store_true',
                        help='Rebuild initial-position FEM models from the saved batch without starting FEMM.')
    options = parser.parse_args()
    workers = 0 if options.export_models_only else min(worker_count(options.workers), CASE_COUNT)
    try:
        simulation = FemmV2(load_baseline())
        return screen(simulation, workers, options.export_models_only)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f'Vernier V2 Stage 2 could not complete: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
