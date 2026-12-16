"""Run the conventional GA + NGNet V1 optimization with FEMM 5."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager
import json
import math
import os
from pathlib import Path
from queue import SimpleQueue
import shutil
import sqlite3
import tempfile

import numpy as np
from shapely.errors import GEOSException

from femm_ga_model import FemmGA, load_baseline
from femm_model import ROOT
from ga_checkpoint import Checkpoint, atomic_output, write_json
from ga_optimizer import DESIGN_VARIABLES, GAConfig, initial_population, next_population, selection_score
from run_femm_to_test import apply_topology, plot_topology


DEFAULT_WORKERS = 5
OUTPUT = ROOT / 'data' / 'femm5_ga_v1'


def worker_count(value=None):
    try:
        if value is None:
            value = input(f'Parallel FEMM workers [{DEFAULT_WORKERS}]: ')
        count = int(value)
        return count if count > 0 else DEFAULT_WORKERS
    except (ValueError, EOFError):
        return DEFAULT_WORKERS


@contextmanager
def lock_output(output):
    """Prevent two runners from writing or solving against the same checkpoint."""
    with (output / '.run.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f'Another GA runner is using {output}') from error
        yield


def evaluate_generation(checkpoint, generation, simulation, workers):
    pending = {weights: candidates for weights, candidates in checkpoint.pending(generation).items()
               if not checkpoint.reuse(generation, candidates, weights)}
    if not pending:
        return

    worker_slots = SimpleQueue()
    for slot in range(workers):
        worker_slots.put(slot)

    def evaluate(weights):
        slot = worker_slots.get()
        try:
            return simulation.evaluate(np.asarray(json.loads(weights)), visible=(slot == 0))
        finally:
            worker_slots.put(slot)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(evaluate, weights): weights for weights in pending}
        try:
            for job in as_completed(jobs):
                weights = jobs[job]
                candidates = pending[weights]
                metrics, waveform = job.result()
                checkpoint.record(generation, candidates, weights, metrics, waveform)
                detail = (f"T={metrics['average_torque_nm']:.4f} N·m, PF={metrics['power_factor']:.5f}, "
                          f"F={metrics['fitness']:.5f}" if metrics['status'] == 'ok' else metrics['error'])
                print(f'  Candidate {candidates[0]:02}: {detail}', flush=True)
        finally:
            for job in jobs:
                job.cancel()


def summarize(generation, rows, evaluations):
    scores = [row['fitness'] for row in rows if row['status'] == 'ok']
    eligible = [row['fitness'] for row in rows if row['meets_torque_baseline']]
    return dict(generation=generation, solved=len(scores), failed=len(rows) - len(scores),
                new_evaluations=evaluations, best_fitness=max(scores, default=None),
                average_fitness=sum(scores) / len(scores) if scores else None,
                worst_fitness=min(scores, default=None), meets_torque_baseline=len(eligible),
                best_eligible_fitness=max(eligible, default=None))


def export_progress(simulation, rows, path):
    best = max((row for row in rows if row['status'] == 'ok'), key=selection_score, default=None)
    if best is None:
        return

    air = simulation.air_domains(np.asarray(best['weights']))
    _, rendered = apply_topology(simulation.template, simulation.regions, *air, simulation.original_steel)
    torque_status = 'Meets OPT torque' if best['meets_torque_baseline'] else 'Below OPT torque'
    details = [f"Generation {best['generation']}  |  Fitness {best['fitness']:.6f}", torque_status]
    if best['torque_ripple_pct'] is None:
        best = dict(best, torque_ripple_pct=math.nan)
    with atomic_output(path, binary=True) as stream:
        plot_topology(simulation.template, rendered, best, stream, details)


def optimize(checkpoint, simulation, output, workers):
    config = simulation.config
    rng = np.random.default_rng(config.seed)
    latest = checkpoint.latest_generation()
    if latest is None:
        checkpoint.add_generation(1, initial_population(config, rng), rng.bit_generator.state)
        latest = checkpoint.latest_generation()
    else:
        print(f'Resuming checkpoint at generation {latest[0]}.', flush=True)
    generation, state, summary = latest
    rng.bit_generator.state = json.loads(state)
    geometry_ready = False
    progress_path = output / 'progress.png'
    try:
        while True:
            if summary is None:
                print(f'Generation {generation}/{config.generations}', flush=True)
                if not geometry_ready:
                    simulation.prepare_geometry()
                    simulation.open_visible_worker()
                    geometry_ready = True
                evaluate_generation(checkpoint, generation, simulation, workers)
                rows = list(checkpoint.rows(generation))
                summary = summarize(generation, rows, checkpoint.evaluation_count(generation))
                checkpoint.finish_generation(generation, summary)
                checkpoint.export(output)
                try:
                    export_progress(simulation, rows, progress_path)
                except (OSError, ValueError, RuntimeError, GEOSException) as error:
                    print(f'Progress PNG could not be updated for generation {generation}. {error}', flush=True)
                print(f"  {summary['solved']}/{len(rows)} solved | Best F={summary['best_fitness']} | "
                      f"{summary['meets_torque_baseline']} meet OPT torque.", flush=True)
            if generation == config.generations:
                break
            ranked = sorted(checkpoint.rows(generation), key=selection_score, reverse=True)
            generation += 1
            checkpoint.add_generation(generation, next_population(ranked, config, rng), rng.bit_generator.state)
            summary = None
    finally:
        simulation.close_visible_worker()
        checkpoint.export(output, waveforms=True)

    selected = max((row for row in checkpoint.rows() if row['meets_torque_baseline']),
                   key=selection_score, default=None)
    try:
        progress_path.unlink(missing_ok=True)
    except OSError as error:
        print(f'Progress PNG could not be removed. {error}', flush=True)
    if selected is None:
        message = 'No evaluated candidate reached the OPT average torque.'
        write_json(output / 'summary.json', dict(status='no_eligible_candidate', message=message,
                                                baseline_torque_nm=simulation.baseline.torque))
        print(f'{message} Output: {output}', flush=True)
        return 0

    if not geometry_ready:
        simulation.prepare_geometry()
    with tempfile.TemporaryDirectory(prefix='femm5_ga_final_') as scratch:
        directory = Path(scratch)
        counts = simulation.export_selected(selected, directory)
        for name in ('best_candidate.png', 'best_candidate.fem'):
            with (directory / name).open('rb') as source, atomic_output(output / name, binary=True) as destination:
                shutil.copyfileobj(source, destination)
    write_json(output / 'summary.json', dict(status='selected', selected=selected, regions_per_tooth_head=counts,
                                            baseline_torque_nm=simulation.baseline.torque))
    print(f"Selected generation {selected['generation']}, candidate {selected['candidate']:02}, "
          f"fitness {selected['fitness']:.6f}. Output: {output}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', help='Use this many parallel FEMM workers without prompting')
    parser.add_argument('--penalty', type=float, default=GAConfig.torque_penalty,
                        help='Torque shortfall penalty coefficient (default 2.0)')
    parser.add_argument('--output', type=Path, default=OUTPUT, help='Run directory with automatic resume')
    options = parser.parse_args()
    if not math.isfinite(options.penalty) or options.penalty < 0:
        parser.error('--penalty must be finite and nonnegative')
    config = GAConfig(torque_penalty=options.penalty)
    workers = min(worker_count(options.workers), config.population_size)
    try:
        output = options.output.resolve()
        baseline = load_baseline()
        simulation = FemmGA(config, baseline)
        specification = simulation.specification()
        output.mkdir(parents=True, exist_ok=True)
        print(f'{config.population_size} candidates × {config.generations} generations, {DESIGN_VARIABLES} weights, '
              f'{workers} FEMM workers (1 visible).', flush=True)
        print(f'OPT: {baseline.torque!r} N·m, PF {baseline.power_factor!r} | Penalty: {config.torque_penalty:g}',
              flush=True)
        with lock_output(output), closing(sqlite3.connect(output / 'checkpoint.sqlite3')) as db:
            try:
                return optimize(Checkpoint(db, specification), simulation, output, workers)
            finally:
                simulation.retry_deferred_cleanup()
    except KeyboardInterrupt:
        print('Stopped. Run the same entry point to resume from the checkpoint.', flush=True)
        return 130
    except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyError) as error:
        parser.exit(1, f'GA V1 could not complete: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
