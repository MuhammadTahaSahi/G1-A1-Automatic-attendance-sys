"""Reproduce the preserved SG5 snapshot; synthetic evidence, never camera FPS.

AI-assisted addition: OpenAI Codex, 2026-11-22. Original engine is unchanged.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import statistics
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / 'code'
sys.path.insert(0, str(SNAPSHOT))
from sg5_attendance.engine import AttendanceEngine, Policy, csv_text
from sg5_attendance.mock import ROSTER, frame, scenarios, track
import sg5_attendance.engine as engine_module

if not Path(engine_module.__file__).resolve().is_relative_to(SNAPSHOT):
    raise RuntimeError('Refusing to measure an installed or different SG5 engine')


def policy(name):
    return Policy(**json.loads((HERE / 'policies' / (name + '.json')).read_text()))


def evaluate(messages, selected):
    with tempfile.TemporaryDirectory() as folder:
        engine = AttendanceEngine(Path(folder) / 'test.sqlite', {'A': 'Synthetic A'}, policy=selected)
        try:
            for message in messages:
                engine.ingest(message)
            return engine.students['A']['present']
        finally:
            engine.close()


def sequence(count, step=100, confidence=.95, identity='A', omitted=()):
    for i in range(count):
        if i not in omitted:
            yield frame(i, [track(1, identity, i+1, i*step, confidence=confidence)], timestamp=i*step)


class PolicyControls(unittest.TestCase):
    def test_primary_matches_production_defaults(self):
        self.assertEqual(policy('primary'), Policy())

    def test_duration_and_count_boundaries(self):
        for name in ('primary', 'backup'):
            p = policy(name)
            with self.subTest(policy=name):
                self.assertFalse(evaluate(sequence(p.min_frames-1, step=250), p))
                self.assertFalse(evaluate(sequence(p.min_frames, step=1), p))
                self.assertTrue(evaluate(sequence(p.min_frames, step=250), p))

    def test_backup_low_rate_tradeoff(self):
        # Fifteen observations at 4 Hz span 3.5 s. Strict default still needs 60.
        self.assertFalse(evaluate(sequence(15, step=250), policy('primary')))
        self.assertTrue(evaluate(sequence(15, step=250), policy('backup')))

    def test_backup_does_not_bridge_missing_frames(self):
        self.assertFalse(evaluate(sequence(20, step=250, omitted=(10,)), policy('backup')))

    def test_confidence_unknown_and_unlisted_controls(self):
        for name in ('primary', 'backup'):
            for identity, confidence in (('A', .79), (None, .95), ('OUTSIDE', .95)):
                with self.subTest(policy=name, identity=identity, confidence=confidence):
                    self.assertFalse(evaluate(sequence(80, identity=identity, confidence=confidence), policy(name)))

    def test_time_gap_resets_both_policies(self):
        for name in ('primary', 'backup'):
            self.assertFalse(evaluate(sequence(80, step=2100), policy(name)))

    def test_primary_and_backup_mock_decisions(self):
        for name in ('primary', 'backup'):
            with tempfile.TemporaryDirectory() as folder:
                engine = AttendanceEngine(Path(folder) / 'mock.sqlite', ROSTER, policy=policy(name))
                try:
                    for message in scenarios():
                        engine.ingest(message)
                    engine.finalize()
                    self.assertEqual({k for k, v in engine.students.items() if v['present']}, {'SOLID', 'WANDERER'})
                finally:
                    engine.close()


def summary(values):
    ordered = sorted(values)
    return dict(samples=len(values), mean_ms=statistics.mean(values),
                median_ms=statistics.median(values),
                p95_ms=ordered[math.ceil(.95*len(ordered))-1],
                min_ms=min(values), max_ms=max(values))


def benchmark(output, repeats):
    # Materialize outside timed region. Warmup uses a separate, discarded database.
    messages = list(scenarios())
    results = []
    with tempfile.TemporaryDirectory(prefix='sg5-advisory-') as folder:
        for name in ('primary', 'backup'):
            measurements, runs = [], []
            for repeat in range(-1, repeats):
                engine = AttendanceEngine(Path(folder) / f'{name}-{repeat}.sqlite', ROSTER, policy=policy(name))
                try:
                    durations = []
                    for message in messages:
                        start = time.perf_counter_ns()
                        engine.ingest(message)
                        durations.append((time.perf_counter_ns()-start)/1e6)
                    engine.finalize()
                    snapshot = engine.snapshot()
                    present = sorted(row['student_id'] for row in snapshot['attendance'] if row['present'])
                    if present != ['SOLID', 'WANDERER']:
                        raise AssertionError(f'Unexpected mock decisions: {present}')
                    if repeat >= 0:
                        measurements.extend(durations)
                        runs.append(dict(repeat=repeat+1, frames=len(messages),
                                         ingest_total_ms=sum(durations), present=present))
                        (output / f'{name}-run-{repeat+1}.csv').write_text(csv_text(snapshot), encoding='utf-8-sig', newline='')
                finally:
                    engine.close()
            results.append(dict(policy=name, configuration=asdict(policy(name)),
                                latency=summary(measurements), runs=runs,
                                ingest_calls_per_second=1000/statistics.mean(measurements),
                                raw_ingest_ms=measurements))
    sources = list((SNAPSHOT/'sg5_attendance').rglob('*.py')) + list((SNAPSHOT/'sg5_attendance').rglob('*.json'))
    sources += list((HERE/'policies').glob('*.json')) + [Path(__file__), SNAPSHOT/'requirements_sg5.txt']
    report = dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
                  scope='Synthetic SG5 ingest including validation, decision and SQLite WAL/FULL commit; NOT camera FPS or biometric accuracy',
                  exclusions=['Python startup', 'imports', 'fixture generation', 'database initialization',
                              'finalization', 'CSV export', 'SG1-SG4 processing', 'network transport'],
                  python=sys.version, platform=platform.platform(), processor=platform.processor(),
                  logical_cpu_count=os.cpu_count(), sqlite=sqlite3.sqlite_version,
                  dependencies={p: importlib.metadata.version(p) for p in ('pyzmq', 'jsonschema', 'attrs', 'jsonschema-specifications', 'referencing', 'rpds-py', 'typing_extensions')},
                  frames_per_run=len(messages), warmup_runs_per_policy=1, measured_runs_per_policy=repeats,
                  timer='perf_counter_ns; nearest-rank p95',
                  hashes={str(p.relative_to(HERE)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  results=results)
    (output/'benchmark.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps([{k:v for k,v in row.items() if k != 'raw_ingest_ms'} for row in results], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('test', 'benchmark'))
    parser.add_argument('--output', type=Path, default=HERE/'output'/'reproduction')
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    if args.command == 'test':
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PolicyControls))
        return 0 if result.wasSuccessful() else 1
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output directory must be new or empty; existing evidence is never overwritten')
    args.output.mkdir(parents=True, exist_ok=True)
    benchmark(args.output, args.repeats)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
