"""Transactional GA checkpoint and exports for the FEMM 5 V1 run."""

import csv
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


RESULT_FIELDS = ('generation', 'candidate', 'status', 'average_torque_nm', 'power_factor',
                 'torque_ripple_pct', 'fitness', 'meets_torque_baseline', 'evaluation', 'error')
HISTORY_FIELDS = ('generation', 'solved', 'failed', 'new_evaluations', 'best_fitness',
                  'average_fitness', 'worst_fitness', 'meets_torque_baseline',
                  'best_eligible_fitness')
WAVEFORM_FIELDS = ('evaluation', 'index', 'time_s', 'torque_nm', 'ia', 'ib', 'ic',
                   'lambda_a', 'lambda_b', 'lambda_c', 'mesh_elements')


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(',', ':'))


@contextmanager
def atomic_output(path, binary=False):
    options = {} if binary else {'encoding': 'utf-8', 'newline': ''}
    with NamedTemporaryFile(dir=path.parent, delete=False, mode='wb' if binary else 'w',
                            **options) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_output(path) as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write('\n')


def write_csv(path, fields, rows):
    with atomic_output(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


class Checkpoint:
    def __init__(self, db, specification, *, equivalent_inputs=()):
        self.db = db
        db.execute('PRAGMA foreign_keys = ON')
        db.executescript("""
            CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK(id = 1), specification TEXT);
            CREATE TABLE IF NOT EXISTS generations (
                number INTEGER PRIMARY KEY, rng_state TEXT NOT NULL, summary TEXT
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY, generation INTEGER REFERENCES generations(number),
                weights TEXT NOT NULL, ok INTEGER NOT NULL,
                metrics TEXT NOT NULL, waveform TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS successful_weights ON evaluations(weights) WHERE ok = 1;
            CREATE TABLE IF NOT EXISTS candidates (
                generation INTEGER REFERENCES generations(number), candidate INTEGER,
                weights TEXT NOT NULL, evaluation INTEGER REFERENCES evaluations(id),
                PRIMARY KEY (generation, candidate)
            );
        """)
        with db:
            db.execute('INSERT OR IGNORE INTO run VALUES (1, ?)', (encode(specification),))
            saved, = db.execute('SELECT specification FROM run WHERE id = 1').fetchone()
            saved = json.loads(saved)
            # Generations sets the run budget. It does not change the GA operators or scores.
            ga = dict(specification['ga'], generations=saved['ga']['generations'])
            self.specification = dict(specification, ga=ga)
            if saved != self.specification and not any(
                    saved == dict(self.specification, input_sha256=inputs) for inputs in equivalent_inputs):
                raise ValueError('Checkpoint settings or FEMM inputs have changed. Use a new --output directory.')

    def set_generation_target(self, target):
        ga = self.specification['ga']
        if target < ga['generations']:
            raise ValueError(f"Generation target must be at least the saved target of {ga['generations']}.")
        self.specification = dict(self.specification, ga=dict(ga, generations=target))
        with self.db:
            self.db.execute('UPDATE run SET specification = ? WHERE id = 1', (encode(self.specification),))

    def latest_generation(self):
        return self.db.execute(
            'SELECT number, rng_state, summary FROM generations ORDER BY number DESC LIMIT 1'
        ).fetchone()

    def add_generation(self, generation, population, rng_state):
        with self.db:
            self.db.execute('INSERT INTO generations VALUES (?, ?, NULL)', (generation, encode(rng_state)))
            self.db.executemany('INSERT INTO candidates VALUES (?, ?, ?, NULL)',
                                ((generation, i, encode(weights)) for i, weights in enumerate(population, 1)))

    def pending(self, generation):
        rows = self.db.execute(
            'SELECT candidate, weights FROM candidates WHERE generation = ? AND evaluation IS NULL ORDER BY candidate',
            (generation,),
        )
        groups = {}
        for candidate, weights in rows:
            groups.setdefault(weights, []).append(candidate)
        return groups

    def reuse(self, generation, candidates, weights):
        # Recover failed evaluations only for duplicates already evaluated in this generation.
        row = self.db.execute(
            """SELECT id FROM evaluations WHERE weights = ? AND ok = 1
               UNION ALL
               SELECT evaluation FROM candidates
               WHERE generation = ? AND weights = ? AND evaluation IS NOT NULL LIMIT 1""",
            (weights, generation, weights),
        ).fetchone()
        if row is None:
            return False
        with self.db:
            self.link(generation, candidates, row[0])
        return True

    def link(self, generation, candidates, evaluation):
        self.db.executemany('UPDATE candidates SET evaluation = ? WHERE generation = ? AND candidate = ?',
                            ((evaluation, generation, candidate) for candidate in candidates))

    def record(self, generation, candidates, weights, metrics, waveform):
        with self.db:
            evaluation = self.db.execute(
                'INSERT INTO evaluations(generation, weights, ok, metrics, waveform) VALUES (?, ?, ?, ?, ?)',
                (generation, weights, metrics['status'] == 'ok', encode(metrics), encode(waveform)),
            ).lastrowid
            self.link(generation, candidates, evaluation)

    def rows(self, generation=None):
        records = self.db.execute(
            """SELECT c.generation, c.candidate, c.weights, c.evaluation, e.metrics
               FROM candidates c LEFT JOIN evaluations e ON c.evaluation = e.id
               WHERE (? IS NULL OR c.generation = ?) ORDER BY c.generation, c.candidate""",
            (generation, generation),
        )
        for number, candidate, weights, evaluation, metrics in records:
            yield dict(generation=number, candidate=candidate, weights=json.loads(weights),
                       evaluation=evaluation, **(json.loads(metrics) if metrics else {'status': 'pending'}))

    def finish_generation(self, generation, summary):
        with self.db:
            self.db.execute('UPDATE generations SET summary = ? WHERE number = ?', (encode(summary), generation))

    def evaluation_count(self, generation):
        count, = self.db.execute('SELECT COUNT(*) FROM evaluations WHERE generation = ?', (generation,)).fetchone()
        return count

    def export(self, output, waveforms=False):
        rows = list(self.rows())
        write_csv(output / 'results.csv', RESULT_FIELDS, rows)
        write_json(output / 'weights.json', {
            'configuration': self.specification,
            'candidates': [{key: row[key] for key in ('generation', 'candidate', 'weights')} for row in rows],
        })
        history = (json.loads(summary) for summary, in self.db.execute(
            'SELECT summary FROM generations WHERE summary IS NOT NULL ORDER BY number'))
        write_csv(output / 'convergence.csv', HISTORY_FIELDS, history)
        if waveforms:
            samples = (dict(evaluation=evaluation, **sample) for evaluation, waveform in self.db.execute(
                'SELECT id, waveform FROM evaluations WHERE ok = 1 ORDER BY id') for sample in json.loads(waveform))
            write_csv(output / 'waveforms.csv', WAVEFORM_FIELDS, samples)
