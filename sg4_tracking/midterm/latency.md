# SG-4 Latency / FPS

**Hardware:** Intel Core i5-8400H laptop CPU, Windows 11, CPU only. **Not Jetson:**
Jetson Orin Nano numbers are still to be measured in Stage 2.

**How it was measured (28 Nov 2026):** `attendance_tracker benchmark` warms up on
100 frames, then times the given number of frames of synthetic face boxes. It
times the **tracker core only** (Kalman prediction, matching, identity voting).
It does not include detection, recognition, JSON parsing or ZeroMQ transport.
Raw outputs are in [latency_results/](latency_results/).

## 1. Tracker core latency

| Tracker | Faces per frame | Frames | Mean ms | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|---|
| Observation (primary) | 30 | 1000 | 0.195 | 0.184 | 0.268 | 0.335 |
| Observation + re-entry memory | 30 | 1000 | 0.197 | 0.185 | 0.273 | 0.361 |
| Legacy (backup) | 30 | 1000 | 0.142 | 0.139 | 0.154 | 0.224 |
| Observation (primary) | 60 | 1000 | 0.643 | 0.610 | 0.799 | 0.980 |
| Observation, crowded, 512-value embeddings | 60 | 200 | 2.390 | 2.267 | 2.865 | 3.628 |

At 30 faces the primary tracker adds about **0.2 ms per frame**, which is about
5,000 frames per second for the tracker alone. Even the crowded 60-face case
stays under 4 ms at p99.

## 2. End-to-end demo with ZeroMQ

`tools/run_demo.py`, 180 frames, separate Python and C++ processes over ZeroMQ:

| Measure | Value |
|---|---|
| Mean tracker core time | 0.024 ms per frame (few faces) |
| Mean round trip (Python → tracker → Python) | 3.40 ms, including connection startup |

Raw output: [latency_results/demo_ipc_summary.json](latency_results/demo_ipc_summary.json).

## 3. In the full five-stage app (live webcam, 28 Oct 2026)

On the same CPU, the full SG-1 → SG-5 pipeline ran at about 1.5–2.1 FPS. SG-4
took about 0.1 ms of each frame. Detection and recognition take almost all of the
frame time, not tracking. (Source: the 28 Oct entry in the project record.)

## 4. For the other subgroups

- SG-4 will not limit the pipeline FPS: its cost is under 1 ms per frame up to 60 faces.
- The tracker can run with recognition only on some frames, for example every third
  frame. The re-entry experiment measured this:
  [docs/reentry_experiment.md](code/docs/reentry_experiment.md).
- Jetson timing must be measured on the device while SG-1 and SG-3 are running.
