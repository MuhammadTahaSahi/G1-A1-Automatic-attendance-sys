# Attendance system: tracking and identity (SG-4)

**6 October 2026:** the app now offers **Observation tracker** (default for new
sessions) and **Legacy tracker** (preserved comparison). The alternative tolerates
face-box size jitter, recovers using bounded last-observation geometry, repairs
the filter after gaps, draws actual current boxes and expires stale identity
evidence. Standalone defaults and old saved sessions remain legacy. See the
[comparison, regressions and limits](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/integration/sg4_stability_2026-10-06.md).

Run the alternative independently with `--config config/observation.json` in
replay, IPC or benchmark mode; use `--config config/default.json` for legacy.
Neither mode changes SG3/SG5's version-1 contract. Previous source/configuration
and binary hashes are preserved in
[the snapshot](comparison/legacy_2026_10_06/manifest.json).

Latest [dataset validation](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/benchmarks/RESULTS.md) adds box-height-aware covariance (`noise_reference_height: 64`). Initial, process and measurement noise scale together, preserving appearance safeguards and the version-1 wire contract. Set the reference height to 0 for legacy fixed pixel noise. The selected held-out noisy MOT windows improve from 4,258 to 171 ID switches; this is a pedestrian geometry test, not measured classroom face accuracy. The fast falling-ball proxy still fragments under the constant-velocity model.

This project implements the tracking and identity association module from `H:\AttendanceSystemInstructions.txt`. It accepts face boxes, quality scores, and recognition matches from SG-3, then emits track IDs, confirmed student IDs, confidence, and observation counts for SG-5.

Implemented: CPU-only C++17/Eigen Kalman tracking, gated Hungarian assignment, optional appearance matching, track lifecycle and occlusion recovery, bounded quality weighted identity voting, unknown rejection, unique identity ownership, strict versioned JSON contracts, ZeroMQ streaming, JSONL replay, synthetic inputs, and profiling tools.

## Run the working demo on this Windows workstation

The Windows build is in the workspace root `build\attendance_tracker.exe`, and shared development tools are in the workspace root `.venv` and `.tools`. Activate the shared environment and enter this module first:

```powershell
. .\.venv\Scripts\Activate.ps1
Set-Location modules\sg4_tracking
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
..\..\build\attendance_tracker.exe replay --input output\mock.jsonl --output output\tracks.jsonl --config config\default.json
..\..\build\attendance_tracker.exe benchmark --faces 30 --benchmark-frames 1000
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
..\..\build\attendance_tracker.exe ipc --config config\default.json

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

[SG-3](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/modules/sg3_face_recognition/README.md) now publishes the exact existing version-1 input fields. The C++ tracker required no implementation changes. Separate-process tests cover known-demo confirmation, unknown rejections, rejected-quality boxes with null identities, street/classroom recordings, and exact box/quality forwarding. See the [four-module verification report](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/modules/sg3_face_recognition/docs/verification.md).

For a real classroom deployment, enrollment data, quality/pose calibration, recognition/vote thresholds and Jetson profiling remain pending. SG-3 holds a frozen enrollment/model snapshot for a session; restart recognition and tracking after enrollment changes to clear previous votes. Use one camera stream per tracker process and align runtime detection limits. Current defaults permit 256 detections per frame and votes at quality ≥0.5 / similarity ≥0.65.

## Rigorous four-module audit

The workspace [audit](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/integration/deployment_readiness.md) exercises the independent modules and their real process handoffs. Regression fixes now recover strongly matching, motion-compatible disjoint boxes after an occlusion, initialize disjoint motion at low capture FPS and let unobserved tracks yield full capacity to fresh detections. Identity voting and the version-1 output contract are preserved. Eight additional C++ cases cover recovery gating, low-FPS initialization and capacity eviction.

Embeddings are normalized once per frame; incompatible appearance is rejected before the motion solve. Queue high-water marks are now 16 messages per peer for bounded deployment pressure. Use `benchmark --faces 60 --benchmark-frames 200 --appearance-dim 512 --crowded 1` for a denser workload. See [design and tuning](docs/design.md) for these changes and capacity limits.

## Optional re-entry memory — 25 October 2026

A student who is absent longer than the maximum track age normally returns on a fresh track and must collect five new recognition votes. Re-entry memory keeps a bounded record of each expired track's confirmed identity evidence and appearance template. A returning face that matches strongly by appearance gets that evidence back once one fresh reliable recognition agrees. The track ID still changes, and the wire contract is unchanged. It is off by default; enable it with:

```powershell
..\..\build\attendance_tracker.exe replay --input output\mock.jsonl --output output\tracks.jsonl --config config\observation_reentry.json
python tools\reentry_experiment.py
```

In the [controlled experiment](docs/reentry_experiment.md), median return latency fell from 1,600 to 300 ms when recognition ran on every third frame. In the look-alike case, where recognition itself was wrong, memory lengthened the wrong confirmation from 6 to 30 frames. See [the mechanism and safeguards](docs/design.md#re-entry-memory-optional-added-25-october-2026) and the [verification](docs/verification.md#re-entry-memory--25-october-2026). This is synthetic evidence; real-video validation is pending.
