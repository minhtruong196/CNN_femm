"""Run or resume the OP1 uneven-tooth conventional GA in FEMM 5."""

import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from textwrap import shorten

import numpy as np

from v3_pipeline import V1_CODE, V2_CODE
from femm_model import ROOT
from femm_v2_model import EVALUATION_ERRORS
from femm_v3_op1_geometry import DOMAIN_COLORS, export_domains
from femm_v3_op1_model import FemmV3
from ga_checkpoint import Checkpoint, HISTORY_FIELDS, RESULT_FIELDS, WAVEFORM_FIELDS
from ga_checkpoint import atomic_output, write_csv, write_json
from ga_optimizer import selection_score
from run_femm_ga import evaluate_generation, generation_target, lock_output, summarize, worker_count
from run_femm_ga_op1 import MIN_ANGLE, sha256
from run_femm_ga_v2 import PM_FIELDS, next_population
from run_femm_to_test import POSITIONS
from run_femm_v2_geometry import figure, legend, paint_motor, paint_topology
from run_femm_v2_screening import compare, format_value


OUTPUT = ROOT / 'data' / 'femm5_ga_v3_op1'
GEOMETRY_OUTPUT = ROOT / 'data' / 'femm5_v3_op1_geometry'
REGION_FIELDS = tuple(f'{name}_{material}_regions' for name in DOMAIN_COLORS for material in ('air', 'steel'))


def specification(simulation):
    spec = simulation.specification()
    code = Path(__file__).parent
    for path in (code / 'run_femm_ga_v3_op1.py', code / 'femm_v3_op1_geometry.py',
                 code / 'femm_v3_op1_model.py', code / 'v3_pipeline.py',
                 V2_CODE / 'femm_v2_geometry.py', V2_CODE / 'femm_v2_model.py',
                 V2_CODE / 'run_femm_ga_v2.py', V2_CODE / 'shared_pipeline.py', V1_CODE / 'ga_checkpoint.py'):
        spec['input_sha256'][path.name] = sha256(path)
    return dict(spec, kind='vernier_v3_op1_ga', variables=simulation.motor.gene_count,
                domains=simulation.motor.geometry_report()['domains'], rotor_cycle_deg=simulation.rotor_cycle_deg)


def export_history(checkpoint, output, waveforms=False):
    rows = list(checkpoint.rows())
    for row in rows:
        for name, counts in row.get('region_counts', {}).items():
            for material in ('air', 'steel'):
                row[f'{name}_{material}_regions'] = counts[f'{material}_regions']
    write_csv(output / 'results.csv', (*RESULT_FIELDS, 'worker', 'runtime_s', 'failure_stage',
                                       'mesh_elements_min', 'mesh_elements_max', *PM_FIELDS, *REGION_FIELDS), rows)
    write_json(output / 'weights.json', {
        'configuration': checkpoint.specification,
        'candidates': [{key: row[key] for key in ('generation', 'candidate', 'weights')} for row in rows],
    })
    history = (json.loads(row[0]) for row in checkpoint.db.execute(
        'SELECT summary FROM generations WHERE summary IS NOT NULL ORDER BY number'))
    write_csv(output / 'convergence.csv', HISTORY_FIELDS, history)
    if waveforms:
        samples = (dict(evaluation=evaluation, **sample) for evaluation, stored in checkpoint.db.execute(
            'SELECT id, waveform FROM evaluations WHERE ok = 1 ORDER BY id') for sample in json.loads(stored))
        write_csv(output / 'waveforms.csv', WAVEFORM_FIELDS, samples)


def export_candidate(simulation, row, path, title):
    motor = simulation.motor
    fig = figure((9, 9.6), title)
    ax = fig.subplots()
    paint_motor(ax, motor, simulation.conditions['initial_rotor_deg'])
    counts = row.get('region_counts', {})
    try:
        topology = motor.decode(row['weights'])
        for copies in motor.replicate(topology).values():
            for copy in copies:
                paint_topology(ax, copy)
        counts = counts or motor.material_summary(topology)
    except EVALUATION_ERRORS:
        pass
    details = [f"Torque {format_value(row, 'average_torque_nm', 4)} N·m  |  "
               f"PF {format_value(row, 'power_factor', 4)}  |  "
               f"Ripple {format_value(row, 'torque_ripple_pct', 2)}%  |  "
               f"Fitness {format_value(row, 'fitness', 5)}"]
    details.extend(f'{name.replace("_", " ").title()} · Air {values["air_regions"]} · '
                   f'Steel {values["steel_regions"]}' for name, values in counts.items())
    if row['status'] == 'failed':
        details.append(shorten(f"Failed ({row['failure_stage']}) · {row['error']}", 100, placeholder='…'))
    ax.set(xlim=(-72, 72), ylim=(-72, 72), title='\n'.join(details))
    legend(fig, ['Air', 'Steel', 'Fixed stator steel', 'Winding', 'Rotor steel', 'Rotor PM', 'Air gaps'])
    with atomic_output(path, binary=True) as stream:
        fig.savefig(stream, dpi=145, format='png')


def export_progress(simulation, rows, generation, output):
    best = max((row for row in rows if row['status'] == 'ok'), key=selection_score, default=None)
    if best is None:
        export_candidate(simulation, rows[0], output / 'progress.png',
                         f'OP1 V3 | Generation {generation} | No successful FEMM result')
        return
    status = 'Meets OP1 torque' if best['meets_torque_baseline'] else 'Below OP1 torque'
    export_candidate(simulation, best, output / 'progress.png', f'OP1 V3 | Generation {generation} | {status}')


def export_final(checkpoint, simulation, output):
    selected = max((row for row in checkpoint.rows()
                    if row['status'] == 'ok' and row['meets_torque_baseline']),
                   key=selection_score, default=None)
    baseline = simulation.baseline
    rotor_volume = simulation.motor.rotor_pm_volume_cm3
    summary = dict(completed_generations=checkpoint.latest_generation()[0],
                   population_size=simulation.config.population_size, variables=simulation.motor.gene_count,
                   op1=dict(average_torque_nm=baseline.torque, power_factor=baseline.power_factor,
                            rotor_pm_volume_cm3=rotor_volume,
                            torque_per_total_pm_nm_cm3=baseline.torque / rotor_volume))
    if selected is None:
        message = 'No successful candidate reached the OP1 average torque.'
        write_json(output / 'summary.json', dict(summary, status='no_eligible_candidate', message=message))
        print(message, flush=True)
        return

    if not hasattr(simulation, 'native'):
        simulation.prepare_geometry()
    model, _ = simulation.native.build(simulation.motor.decode(selected['weights']))
    with simulation.scratch_directory('femm5_ga_v3_op1_final_') as scratch:
        initial, = model.position_models(scratch, simulation.variables, simulation.conditions, simulation.times[:1])
        with atomic_output(output / 'best_candidate.fem', binary=True) as stream:
            stream.write(initial.read_bytes())
    export_candidate(simulation, selected, output / 'best_candidate.png',
                     f'OP1 V3 | Final selection · Generation {selected["generation"]}, '
                     f'candidate {selected["candidate"]:03}')
    comparison = compare(selected, baseline, rotor_volume)
    comparison['total_pm_volume_delta_pct'] = 0.0
    comparison['torque_per_total_pm_delta_pct'] = comparison['torque_delta_pct']
    write_json(output / 'summary.json', dict(summary, status='selected', selected=selected,
                                            selected_vs_op1=comparison))
    print(f"Selected generation {selected['generation']}, candidate {selected['candidate']:03}, "
          f"fitness {selected['fitness']:.6f}.", flush=True)


def optimize(checkpoint, simulation, output, workers):
    config = simulation.config
    rng = np.random.default_rng(config.seed)
    latest = checkpoint.latest_generation()
    if latest is None:
        population = [simulation.motor.random_genes(rng).tolist() for _ in range(config.population_size)]
        checkpoint.add_generation(1, population, rng.bit_generator.state)
        latest = checkpoint.latest_generation()
    else:
        print(f'Resuming OP1 checkpoint at generation {latest[0]}.', flush=True)
    generation, state, summary = latest
    rng.bit_generator.state = json.loads(state)
    try:
        while True:
            if summary is None:
                print(f'Generation {generation}/{config.generations}', flush=True)
                if checkpoint.pending(generation):
                    if not hasattr(simulation, 'native'):
                        simulation.prepare_geometry()
                    evaluate_generation(checkpoint, generation, simulation, workers)
                rows = list(checkpoint.rows(generation))
                summary = summarize(generation, rows, checkpoint.evaluation_count(generation))
                checkpoint.finish_generation(generation, summary)
                export_history(checkpoint, output)
                try:
                    export_progress(simulation, rows, generation, output)
                except EVALUATION_ERRORS as error:
                    print(f'Progress PNG could not be updated for generation {generation}. {error}', flush=True)
                print(f"  {summary['solved']}/{len(rows)} solved · Best fitness {summary['best_fitness']} · "
                      f"{summary['meets_torque_baseline']} meet OP1 torque.", flush=True)
            if generation >= config.generations:
                break
            ranked = sorted(checkpoint.rows(generation), key=selection_score, reverse=True)
            generation += 1
            checkpoint.add_generation(generation, next_population(ranked, config, rng), rng.bit_generator.state)
            summary = None
    finally:
        simulation.close_visible_worker()
        simulation.retry_deferred_cleanup()
        export_history(checkpoint, output, waveforms=True)
    export_final(checkpoint, simulation, output)


def run(simulation, output, workers, requested):
    output.mkdir(parents=True, exist_ok=True)
    with lock_output(output), closing(sqlite3.connect(output / 'checkpoint.sqlite3')) as connection:
        checkpoint = Checkpoint(connection, specification(simulation))
        target = generation_target(checkpoint, requested)
        checkpoint.set_generation_target(target)
        simulation.config = replace(simulation.config, generations=target)
        print(f'OP1 V3: {simulation.config.population_size} candidates × {target} generations, '
              f'{simulation.motor.gene_count} variables, {POSITIONS} rotor positions, '
              f'Min Angle {MIN_ANGLE}°, {workers} workers (1 visible). Output: {output}', flush=True)
        print(f'OP1: {simulation.baseline.torque!r} N·m, PF {simulation.baseline.power_factor!r} | '
              f'Penalty: {simulation.config.torque_penalty:g}', flush=True)
        optimize(checkpoint, simulation, output, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domains-only', action='store_true', help='Export domain PNGs without starting FEMM.')
    parser.add_argument('--workers', help='Parallel FEMM workers. Default for empty or invalid input: 5.')
    parser.add_argument('--generations', type=int, help='Total generation target, including saved generations.')
    options = parser.parse_args()
    if options.generations is not None and options.generations < 1:
        parser.error('--generations must be at least 1')
    try:
        simulation = FemmV3()
        if options.domains_only:
            export_domains(simulation, GEOMETRY_OUTPUT)
            print(f'OP1 V3 domain images: {GEOMETRY_OUTPUT}', flush=True)
            return 0
        workers = min(worker_count(options.workers), simulation.config.population_size)
        run(simulation, OUTPUT, workers, options.generations)
        return 0
    except KeyboardInterrupt:
        print('Stopped. Open the same runner to resume the OP1 V3 checkpoint.', flush=True)
        return 130
    except (*EVALUATION_ERRORS, sqlite3.Error, KeyError) as error:
        parser.exit(1, f'OP1 V3 GA could not complete: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
