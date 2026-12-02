"""Bounded rolling latency statistics, with all-run means and throughput."""
from collections import deque
import time
import numpy as np


class Profiler:
    def __init__(self, window=10000):
        self.started = time.perf_counter()
        self.count = 0
        self.totals = {}
        self.samples = {}
        self.window = window

    def add(self, **timings):
        self.count += 1
        for key, value in timings.items():
            self.totals[key] = self.totals.get(key, 0) + value
            self.samples.setdefault(key, deque(maxlen=self.window)).append(value)

    def report(self):
        elapsed = time.perf_counter() - self.started
        return {"frames": self.count, "elapsed_seconds": elapsed, "sustained_fps": self.count / max(elapsed, 1e-9),
                "percentile_window_frames": self.window,
                "latency_ms": {key: {"mean": total / self.count, "p50": float(np.percentile(self.samples[key], 50)),
                                     "p95": float(np.percentile(self.samples[key], 95)), "p99": float(np.percentile(self.samples[key], 99))}
                               for key, total in self.totals.items()},
                "scope": "Capture/read through local ZeroMQ send return, or JSONL output in offline mode; delivery/SG-2 excluded."}
