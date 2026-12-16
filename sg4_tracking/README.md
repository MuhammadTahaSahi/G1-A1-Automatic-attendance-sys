# Attendance system: tracking and identity (SG-4)

## Real-recording replay and classroom continuity (11 December 2026)

SG-5 asked for tracker output from a real recording, not mocks. SG-4 now ships
two tools: `integration/sg4_real_replay.py` captures real SG1→SG2→SG3 output from
a video into the exact SG-4 v1 input stream, and `integration/sg4_handoff.py`
replays SG-4 over it and writes the SG-5 handoff (tracks JSONL, track→student map,
gaps/occlusions, SG-5 replay, a blank ground-truth sheet, a manifest and an
annotated review video). `tools/replay_report.py` summarizes any SG-4 output.

Measured on the busy CR28 classroom excerpt (11,250 real frames), three opt-in
observation-mode settings, all off by default, are collected in
`config/classroom.json`:

* `unknown_vote_weight` (0.1): UNKNOWN recognitions count less than rival names
  (classroom calibration of 22 Oct 2026; 1.0 keeps the original behaviour).
* `appearance_veto_overlap` (0.5): same-place waiver. Low-resolution embeddings of
  the same seated face often exceed the 0.65 cosine veto between adjacent frames;
  the veto is waived where the box overlaps the track's last real box within the
  identity-freshness window, unless a reliable recognition names a different student.
* `max_lost_stationary_ms` (8000): seated, motionless tracks stay `lost` (never
  `observed`) longer and resume only next to their last real box. Identity still
  expires after 1.5 s, so this keeps track IDs, never attendance evidence.

Assignment is now solved per connected component (same optimum, checked against
exhaustive search), cheap gates run before the Mahalanobis solve, and observation
gating measures elapsed time at the current frame. Re-entry memory works unchanged
alongside these settings. See [design](docs/design.md) and [verification](docs/verification.md).
Rebuild with `scripts\build_windows.ps1` (64 C++ cases).

## Lab 11 summary (2 December 2026)

**Members:** Hamza Al Zuhair (456299), Hamza Yaqoob (465444).

**Purpose.** SG-4 sits between recognition (SG-3) and attendance (SG-5). It keeps
one stable track ID per face across frames and confirms a student ID only after
several consistent recognitions, so one wrong or missing recognition cannot mark
the wrong student present.

**Input / output (V1).** Input per frame from SG-3: face boxes, quality, student
ID or `UNKNOWN`/null, similarity and appearance embedding
([schema](schemas/input.schema.json)). Output per frame to SG-5: track ID,
lifecycle `state`, `observed` flag, `student_id` (null while pending),
`identity_state`, vote `confidence`, `frames_seen` and deleted track IDs
([schema](schemas/output.schema.json)).

**Bad input.** In live IPC mode a malformed frame (invalid JSON or schema,
negative timestamp, message over 4 MiB, multipart message) is logged to stderr
and skipped; tracker state is unchanged. In replay mode the run stops with an
error naming the line. A frame with an empty detection list is valid: existing
tracks are published as `observed=false` predictions and are deleted after the
retention limit.

**Methods compared** (same data, same scorer, settings frozen before the runs;
[full comparison](../integration/sg4_stability_2026-10-06.md)):

| Method | MOT held-out ID switches (4 windows) | Mean IDF1 (4 windows) | Recorded webcam, largest-box ID changes (283 frames) | Core latency, 30 faces, mean / p99 |
|---|---:|---:|---:|---:|
| **Observation tracker (primary)**, `config/observation.json` | 66 | 88.7% | 8 | 0.195 / 0.335 ms |
| Legacy SORT/Deep SORT-style tracker (backup), `config/default.json` | 171 | 89.1% | 10 | 0.142 / 0.224 ms |

MOT windows: MOT16-05 (1–837), MOT16-11 (301–600), MOT20-03 (501–800) and
MOT20-05 (1501–1680), ground-truth boxes with injected noise and gaps. These are
pedestrians, not classroom faces. The webcam figure is a proxy (changes of the
largest box's track ID), not a ground-truth switch count. Latency is the tracker
core only on an Intel Core i5-8400H CPU (28 Nov 2026,
[raw results](midterm/latency_results/)), not Jetson.
Peak memory (working set of the benchmark process, 30 faces, 20,000 frames,
same CPU, 2 Dec 2026): Observation 6.1 MiB, Legacy 6.0 MiB; with 512-value
embeddings 6.5 and 6.4 MiB.

Observation was chosen because it removes ID churn on near-stationary, jittering
faces, which is the classroom case. Legacy has slightly higher IDF1 on three of
the four pedestrian windows and fewer switches on crowded MOT20-05, so it stays
available as the backup.

**Test data.** MOT16 and MOT20 public sequences (motchallenge.net, used locally,
not in this repository); two recorded webcam sessions (283 and 522 frames,
6 Oct 2026); live USB webcam in the full app (28 Oct 2026, one person).

**Build and run.** From the repository root (Windows, MSYS2 UCRT64 GCC + Ninja):

```powershell
.venv\Scripts\cmake.exe -S . -B build
.venv\Scripts\cmake.exe --build build --parallel 4
.venv\Scripts\ctest.exe --test-dir build --output-on-failure
.venv\Scripts\python.exe sg4_tracking\tools\run_demo.py
build\attendance_tracker.exe replay --config sg4_tracking\config\observation.json --input frames.jsonl --output tracks.jsonl
```

On 2 Dec 2026, after moving to the root layout: 51/51 C++ tests passed, the SG4
Python integration tests passed, and the 180-frame ZeroMQ demo passed all 8 checks.

**Limitations.** No labeled classroom video with many students has been scored
for tracking accuracy; MOT is pedestrian motion. The constant-velocity model can
lose fast, sudden movement. Re-entry memory can prolong a wrong look-alike match,
so it is off by default. Jetson latency is still to be measured.

**AI tools and open-source code.** Claude Code (Anthropic) and OpenAI Codex were
used as typists for code and documentation to the members' specifications; the
members chose the algorithms and thresholds and reviewed and tested all code.
Libraries: Eigen 3.4.0 (MPL-2.0), nlohmann/json 3.12.0 (MIT), libzmq 4.3.5
(MPL-2.0), cppzmq 4.11.0 (MIT); Python: pyzmq, jsonschema, OpenCV, NumPy. Method
ideas (no code copied): [SORT](https://arxiv.org/abs/1602.00763),
[Deep SORT](https://arxiv.org/abs/1703.07402),
[OC-SORT](https://github.com/noahcao/OC_SORT).

Midterm submission: [midterm/README_mid_evaluation.md](midterm/README_mid_evaluation.md).

## History


**6 October 2026:** the app now offers **Observation tracker** (default for new
sessions) and **Legacy tracker** (preserved comparison). The alternative tolerates
face-box size jitter, recovers using bounded last-observation geometry, repairs
the filter after gaps, draws actual current boxes and expires stale identity
evidence. Standalone defaults and old saved sessions remain legacy. See the
[comparison, regressions and limits](../integration/sg4_stability_2026-10-06.md).

Run the alternative independently with `--config config/observation.json` in
replay, IPC or benchmark mode; use `--config config/default.json` for legacy.
Neither mode changes SG3/SG5's version-1 contract. Previous source/configuration
and binary hashes are preserved in
[the snapshot](comparison/legacy_2026_10_06/manifest.json).

Latest [dataset validation](../benchmarks/RESULTS.md) adds box-height-aware covariance (`noise_reference_height: 64`). Initial, process and measurement noise scale together, preserving appearance safeguards and the version-1 wire contract. Set the reference height to 0 for legacy fixed pixel noise. The selected held-out noisy MOT windows improve from 4,258 to 171 ID switches; this is a pedestrian geometry test, not measured classroom face accuracy. The fast falling-ball proxy still fragments under the constant-velocity model.

This project implements the tracking and identity association module from `H:\AttendanceSystemInstructions.txt`. It accepts face boxes, quality scores, and recognition matches from SG-3, then emits track IDs, confirmed student IDs, confidence, and observation counts for SG-5.

Implemented: CPU-only C++17/Eigen Kalman tracking, gated Hungarian assignment, optional appearance matching, track lifecycle and occlusion recovery, bounded quality weighted identity voting, unknown rejection, unique identity ownership, strict versioned JSON contracts, ZeroMQ streaming, JSONL replay, synthetic inputs, and profiling tools.

## Run the working demo on this Windows workstation

The Windows build is in the workspace root `build\attendance_tracker.exe`, and shared development tools are in the workspace root `.venv` and `.tools`. Activate the shared environment and enter this module first:

```powershell
. .\.venv\Scripts\Activate.ps1
Set-Location sg4_tracking
```

Then run:

```powershell
python tools\run_demo.py --video
```

This verifies 180 synthetic frames through Python â†’ ZeroMQ â†’ C++ â†’ ZeroMQ. Outputs are in `output\demo`: input/output JSONL, a verification summary, sample annotated frames, and `demo.mp4`. The scenario includes two crossing students, a short occlusion, a long absence and reentry, an unknown person, skipped recognition, and isolated wrong recognition IDs.

To rebuild and run the C++ tests:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
```

The script creates a local Python environment and downloads a checksum verified portable GCC toolchain when missing. CMake fetches pinned Eigen 3.4.0, nlohmann/json 3.12.0, libzmq 4.3.5, and cppzmq 4.11.0. The first build needs internet access. Existing system dependencies can be used instead. The portable toolchain license files remain in `.tools\w64devkit`; preserve the MinGW runtime notices when distributing Windows binaries.

## Replay and profiling

```powershell
python tools\mock_upstream.py --output output\mock.jsonl
..\build\attendance_tracker.exe replay --input output\mock.jsonl --output output\tracks.jsonl --config config\default.json
..\build\attendance_tracker.exe benchmark --faces 30 --benchmark-frames 1000
ctest --test-dir ..\..\build --output-on-failure
python -m unittest discover -s tests -p "test_*.py" -v
```

Replay can also read standard input and write standard output using `--input - --output -`. Diagnostic messages go to standard error. `benchmark` reports CPU core mean/p50/p95/p99 latency after warmup; it does not measure detector/recognizer performance or Jetson performance when run here.

## Separate team processes

Run these in separate terminals, consumer first:

```powershell
# SG-5 example consumer
python tools\consume_tracks.py --output output\live_tracks.jsonl

# SG-4 tracker
..\build\attendance_tracker.exe ipc --config config\default.json

# SG-3 mock publisher
python tools\mock_upstream.py
```

The default input SUB connects to `tcp://127.0.0.1:5555`; output PUB binds `tcp://127.0.0.1:5556`. All messages are single JSON objects. Replacing the mock with the real SG-3 publisher requires the same [input contract](docs/interface.md). PUB/SUB requires subscription warmup and can drop messages; the one-command demo uses PUSH/PULL for deterministic verification. The consumer prints observations and does not implement attendance decisions.

## Camera or recorded video testing

These commands explicitly open the selected source:

```powershell
python tools\camera_demo.py --source 0
python tools\camera_demo.py --source 0 --detector motion
python tools\camera_demo.py --source path\to\classroom.mp4
```

Press Q or Escape to exit. Use `--headless --max-frames 300` for bounded runs without a window, and `--record output\camera.mp4` to save annotations. The face cascade and background subtractor are tuning aids. This camera demo supplies `student_id: null`; identities remain pending until your recognition team supplies enrolled matches. No camera is opened automatically by the build or synthetic demo.

## Jetson Orin Nano / Linux

With a C++ compiler, CMake >=3.24, and Python 3.10+ installed:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
python tools/run_demo.py
./build/attendance_tracker benchmark --faces 30 --benchmark-frames 3000
```

Use a Linux build directory; Windows build files/binaries cannot be moved to Jetson and run directly. To use only installed libraries without downloads, pass `-DTRACKING_FETCH_DEPS=OFF`. Replay/core tests can be built without ZeroMQ using `-DTRACKING_ENABLE_ZMQ=OFF`. Actual Jetson profiling and real classroom stress tests remain to be performed on that hardware.

## Integration handoff

Read [the interface contract](docs/interface.md), [algorithm design and tuning](docs/design.md), and the [input](schemas/input.schema.json) / [output](schemas/output.schema.json) schemas. `config/default.json` exposes all tuning values. The reusable C++ API is `tracking::Tracker::update(const tracking::Frame&)` in `include/tracking/tracker.hpp`.

The first build passed 26 C++ tests, five process/IPC integration tests, and the 180-frame demo. See [verification results](docs/verification.md) for measured workstation timing and remaining live/Jetson checks.

For live identity testing, the next needed inputs are a webcam or classroom recording, the SG-3 message format/sample output, and its enrollment IDs and similarity score calibration. The tracker itself does not implement enrollment, face recognition, or Present/Absent decisions.

## SG-3 recognition integration — 4 October 2026

[SG-3](../sg3_face_recognition/README.md) now publishes the exact existing version-1 input fields. The C++ tracker required no implementation changes. Separate-process tests cover known-demo confirmation, unknown rejections, rejected-quality boxes with null identities, street/classroom recordings, and exact box/quality forwarding. See the [four-module verification report](../sg3_face_recognition/docs/verification.md).

For a real classroom deployment, enrollment data, quality/pose calibration, recognition/vote thresholds and Jetson profiling remain pending. SG-3 holds a frozen enrollment/model snapshot for a session; restart recognition and tracking after enrollment changes to clear previous votes. Use one camera stream per tracker process and align runtime detection limits. Current defaults permit 256 detections per frame and votes at quality ≥0.5 / similarity ≥0.65.

## Rigorous four-module audit

The workspace [audit](../integration/deployment_readiness.md) exercises the independent modules and their real process handoffs. Regression fixes now recover strongly matching, motion-compatible disjoint boxes after an occlusion, initialize disjoint motion at low capture FPS and let unobserved tracks yield full capacity to fresh detections. Identity voting and the version-1 output contract are preserved. Eight additional C++ cases cover recovery gating, low-FPS initialization and capacity eviction.

Embeddings are normalized once per frame; incompatible appearance is rejected before the motion solve. Queue high-water marks are now 16 messages per peer for bounded deployment pressure. Use `benchmark --faces 60 --benchmark-frames 200 --appearance-dim 512 --crowded 1` for a denser workload. See [design and tuning](docs/design.md) for these changes and capacity limits.

## Optional re-entry memory — 25 October 2026

A student who is absent longer than the maximum track age normally returns on a fresh track and must collect five new recognition votes. Re-entry memory keeps a bounded record of each expired track's confirmed identity evidence and appearance template. A returning face that matches strongly by appearance gets that evidence back once one fresh reliable recognition agrees. The track ID still changes, and the wire contract is unchanged. It is off by default; enable it with:

```powershell
..\build\attendance_tracker.exe replay --input output\mock.jsonl --output output\tracks.jsonl --config config\observation_reentry.json
python tools\reentry_experiment.py
```

In the [controlled experiment](docs/reentry_experiment.md), median return latency fell from 1,600 to 300 ms when recognition ran on every third frame. In the look-alike case, where recognition itself was wrong, memory lengthened the wrong confirmation from 6 to 30 frames. See [the mechanism and safeguards](docs/design.md#re-entry-memory-optional-added-25-october-2026) and the [verification](docs/verification.md#re-entry-memory--25-october-2026). This is synthetic evidence; real-video validation is pending.
