"""Run or extend the full Vernier V2 genetic optimization in FEMM 5."""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3

import numpy as np

import shared_pipeline  # Load the shared FEMM modules from code/V1.
from femm_ga_model import SMART_MESH, load_baseline
from femm_model import ROOT
from femm_v2_model import EVALUATION_ERRORS, FemmV2, V2NativeGeometry
from ga_checkpoint import Checkpoint, HISTORY_FIELDS, RESULT_FIELDS, WAVEFORM_FIELDS
from ga_checkpoint import atomic_output, write_csv, write_json
from ga_optimizer import selection_score
from run_femm_ga import evaluate_generation, lock_output, summarize, worker_count
from run_femm_dxf_check import import_model
from run_femm_to_test import POSITIONS, SOURCE
from run_femm_v2_screening import compare, fem_region_counts, load_v1_comparison, render_candidate
from run_femm_v2_screening import specification as femm_specification


OUTPUT = ROOT / 'data' / 'femm5_ga_v2'
MIN_ANGLE = 25
PM_FIELDS = ('installed_stator_pm_count', 'rotor_pm_volume_cm3', 'stator_pm_volume_inner_cm3',
             'stator_pm_volume_outer_cm3', 'total_pm_volume_cm3', 'torque_per_total_pm_nm_cm3')


class CampaignFemm(FemmV2):
    def prepare_geometry(self):
        with self.scratch_directory('femm5_ga_v2_template_') as directory:
            template = import_model(directory, SOURCE, self.labels, self.materials, self.variables,
                                    self.conditions, smart_mesh=SMART_MESH, min_angle=MIN_ANGLE)
        self.native = V2NativeGeometry(template, self.motor)


def next_population(ranked, config, rng):
    """Use the V1 GA operators with the full V2 chromosome width."""
    parents = np.asarray([row['weights'] for row in ranked])
    gene_count = parents.shape[1]
    scores = [selection_score(row) for row in ranked]
    children = parents[:config.elitism].tolist()

    def select():
        entrants = rng.choice(len(parents), config.tournament_size, replace=False)
        return parents[max(entrants, key=scores.__getitem__)]

    while len(children) < config.population_size:
        first, second = select(), select()
        if rng.random() <= config.crossover_rate:
            spread = 0.5 * np.abs(first - second)
            low = np.minimum(first, second) - spread
            high = np.maximum(first, second) + spread
            pair = np.clip(rng.uniform(low, high, size=(2, gene_count)), -1, 1)
        else:
            pair = np.array([first, second])
        for child in pair:
            mutated = rng.random(gene_count) < config.mutation_rate
            child[mutated] += rng.normal(0, config.mutation_sigma, mutated.sum())
            children.append(np.clip(child, -1, 1).tolist())
    return children[:config.population_size]


def specification(simulation):
    spec = femm_specification(simulation)
    with Path(__file__).open('rb') as source:
        spec['input_sha256'][Path(__file__).name] = file_digest(source, 'sha256').hexdigest()
    return dict(spec, kind='vernier_v2_ga', ga=asdict(simulation.config), min_angle=MIN_ANGLE)


def export_history(checkpoint, output, waveforms=False):
    rows = list(checkpoint.rows())
    write_csv(output / 'results.csv', (*RESULT_FIELDS, 'worker', 'runtime_s', 'failure_stage',
                                       'mesh_elements_min', 'mesh_elements_max', *PM_FIELDS), rows)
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


def native_model(simulation, row):
    topology = simulation.motor.decode(row['weights'])
    model, _ = simulation.native.build(topology)
    counts = fem_region_counts(simulation, model, row['region_counts'])
    return model, dict(row, region_counts=counts, region_counts_source='femm_faces')


def export_progress(simulation, rows, generation, output):
    best = max((row for row in rows if row['status'] == 'ok'), key=selection_score, default=None)
    if best is None:
        render_candidate(simulation, rows[0], output / 'progress.png',
                         f'Vernier V2 | Generation {generation} | No successful FEMM result')
        return
    _, best = native_model(simulation, best)
    status = 'Meets OPT torque' if best['meets_torque_baseline'] else 'Below OPT torque'
    render_candidate(simulation, best, output / 'progress.png',
                     f'Vernier V2 | Generation {generation} | {status}')


def export_final(checkpoint, simulation, output):
    selected = max((row for row in checkpoint.rows()
                    if row['status'] == 'ok' and row['meets_torque_baseline']),
                   key=selection_score, default=None)
    baseline = simulation.baseline
    rotor_volume = simulation.motor.rotor_pm_volume_cm3
    summary = dict(completed_generations=checkpoint.latest_generation()[0],
                   population_size=simulation.config.population_size, variables=simulation.motor.gene_count,
                   opt=dict(average_torque_nm=baseline.torque, power_factor=baseline.power_factor,
                            rotor_pm_volume_cm3=rotor_volume,
                            torque_per_total_pm_nm_cm3=baseline.torque / rotor_volume),
                   v1=load_v1_comparison(baseline, rotor_volume))
    if selected is None:
        message = 'No successful candidate reached the OPT average torque.'
        write_json(output / 'summary.json', dict(summary, status='no_eligible_candidate', message=message))
        print(message, flush=True)
        return

    if not hasattr(simulation, 'native'):
        simulation.prepare_geometry()
    model, selected = native_model(simulation, selected)
    with simulation.scratch_directory('femm5_ga_v2_final_') as scratch:
        initial, = model.position_models(scratch, simulation.variables, simulation.conditions, simulation.times[:1])
        with atomic_output(output / 'best_candidate.fem', binary=True) as stream:
            stream.write(initial.read_bytes())
    render_candidate(simulation, selected, output / 'best_candidate.png',
                     f'Vernier V2 | Final selection · Generation {selected["generation"]}, '
                     f'candidate {selected["candidate"]:03}')
    comparison = compare(selected, baseline, rotor_volume)
    comparison['total_pm_volume_delta_pct'] = 100 * (comparison['total_pm_volume_cm3'] / rotor_volume - 1)
    comparison['torque_per_total_pm_delta_pct'] = 100 * (
        comparison['torque_per_total_pm_nm_cm3'] / summary['opt']['torque_per_total_pm_nm_cm3'] - 1)
    if summary['v1'] is not None:
        v1 = summary['v1']
        summary['selected_delta_vs_v1_pct'] = {
            key: (100 * (comparison[key] / v1[key] - 1) if v1[key] else None)
            for key in ('average_torque_nm', 'power_factor', 'total_pm_volume_cm3', 'torque_per_total_pm_nm_cm3')
        }
    write_json(output / 'summary.json', dict(summary, status='selected', selected=selected,
                                            selected_vs_opt=comparison))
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
                    if not hasattr(simulation, 'native') and summary['solved']:
                        simulation.prepare_geometry()
                    export_progress(simulation, rows, generation, output)
                except EVALUATION_ERRORS as error:
                    print(f'Progress PNG could not be updated for generation {generation}. {error}', flush=True)
                print(f"  {summary['solved']}/{len(rows)} solved · Best fitness {summary['best_fitness']} · "
                      f"{summary['meets_torque_baseline']} meet OPT torque.", flush=True)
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
        saved = checkpoint.specification['ga']['generations']
        if requested is not None:
            if requested > saved:
                latest = checkpoint.latest_generation()
                if latest is None or latest[0] != saved or latest[2] is None:
                    raise ValueError(f'Finish the saved target of {saved} generations before extending.')
            checkpoint.set_generation_target(requested)
        target = checkpoint.specification['ga']['generations']
        simulation.config = replace(simulation.config, generations=target)
        print(f'Vernier V2: {simulation.config.population_size} candidates × {target} generations, '
              f'{simulation.motor.gene_count} variables, {POSITIONS} rotor positions, '
              f'Min Angle {MIN_ANGLE}°, {workers} workers (1 visible). Output: {output}', flush=True)
        optimize(checkpoint, simulation, output, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', help='Parallel workers. Default for empty or invalid input: 5.')
    parser.add_argument('--generations', type=int, help='Extend a completed checkpoint to this total.')
    options = parser.parse_args()
    if options.generations is not None and options.generations < 1:
        parser.error('--generations must be at least 1')
    try:
        simulation = CampaignFemm(load_baseline())
        workers = min(worker_count(options.workers), simulation.config.population_size)
        run(simulation, OUTPUT, workers, options.generations)
        return 0
    except KeyboardInterrupt:
        print('Stopped. Open the same runner to resume from the checkpoint.', flush=True)
        return 130
    except (*EVALUATION_ERRORS, sqlite3.Error) as error:
        parser.exit(1, f'Vernier V2 GA could not complete: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
