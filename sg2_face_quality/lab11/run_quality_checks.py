"""Run SG2 quality/geometry/recovery/storage/mock-IPC checks; no browser."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'lab11'))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('evaluation/results/quality-checks'))
    args = parser.parse_args()
    suite = unittest.TestSuite()
    suite.addTests(unittest.TestLoader().discover(str(ROOT / 'tests')))
    suite.addTests(unittest.TestLoader().discover(str(ROOT / 'lab11'), pattern='test_recovery.py'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'Quality_Checks.txt').open('w', encoding='utf-8') as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    report = {'date': datetime.now().astimezone().isoformat(), 'tests_run':result.testsRun,
        'failures':len(result.failures), 'errors':len(result.errors), 'skipped':len(result.skipped),
        'status':'passed' if result.wasSuccessful() else 'failed',
        'scope':'SG2 quality, geometry, recovery, storage and mock transport. No identification or Jetson execution.'}
    (args.output_dir / 'Quality_Checks.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print((args.output_dir / 'Quality_Checks.txt').read_text(encoding='utf-8'))
    print(json.dumps(report, indent=2))
    return 0 if result.wasSuccessful() else 1

if __name__ == '__main__':
    raise SystemExit(main())
