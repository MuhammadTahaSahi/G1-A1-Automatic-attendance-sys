#!/usr/bin/env python3
"""Run the safe synthetic SG4 C++/Python IPC integration demo.

This wrapper intentionally avoids SG1's retired portrait-based demo. It checks
the freshly built native tracker, JSON schemas, pyzmq transport, and Python/C++
integration using synthetic geometry only.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracker", type=Path, default=ROOT / "build" / "attendance_tracker")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "integration" / "output" / "jetson_sg4_demo")
    args = parser.parse_args()
    command = [
        sys.executable,
        str(ROOT / "sg4_tracking" / "tools" / "run_demo.py"),
        "--tracker", str(args.tracker.resolve()),
        "--output-dir", str(args.output_dir.resolve()),
    ]
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
