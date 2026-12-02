# Initial verification — 3 October 2026

The module was built and tested in `H:\CV_Project` on Windows with GCC 15.2.0, CMake 3.31.6, and Release optimization (`-O3 -DNDEBUG`). The machine reported 12 logical CPUs and an AMD64 Family 25 Model 80 processor. This is a local workstation result; Jetson and real student recognition have not been validated.

## Results

| Check | Result |
|---|---|
| C++ core test cases | 26 passed |
| Real executable integration tests | 5 passed |
| Synthetic ZeroMQ pipeline | 180 frames passed |
| JSON input/output schemas | Valid Draft 2020-12; every demo frame validated |
| Default PUB/SUB mode | Passed with actual upstream subscription readiness and downstream warmup |
| PUSH/PULL mode | Passed; ordered inputs/outputs, malformed inputs skipped |
| JSONL replay | Exactly matches IPC track results, excluding processing time |
| Recorded-video adapter | 30 frames processed in headless motion mode |
| Physical webcam / classroom feed | Pending |
| Jetson Orin Nano | Pending |

The 180-frame scene keeps S001 on track 3 across its crossing and seven-frame occlusion. S002 remains on track 1 before leaving, expires during its 41-frame absence, and reconfirms on fresh track 4 after reentry. The unknown person never receives an enrolled identity, and isolated `WRONG_ID` recognitions never confirm. This validates synthetic logic; it does not establish real classroom recognition accuracy.

The saved synthetic IPC run averaged approximately 0.034 ms for the tracker core and 0.951 ms for request/output round trip with three people. The latter includes connection startup and Python/JSON/IPC overhead, and excludes real detection and recognition.

## Synthetic CPU benchmark

Each size uses 100 warmup frames plus 1,000 measured frames. Faces follow separated, mildly jittering boxes, with known recognition results and no appearance embeddings. Crowded occlusions and neural model load can change these numbers.

| Faces | Mean core ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| 1 | 0.005 | 0.006 | 0.009 |
| 10 | 0.058 | 0.064 | 0.092 |
| 30 | 0.296 | 0.428 | 0.463 |
| 60 | 0.974 | 1.260 | 1.390 |

Raw results are saved in `output/profile.json`; demo recordings, video, sample images, and results are in `output/demo/`. These generated files are ignored by Git.

## Next validation inputs

For live geometric tracking, use the local webcam index or an existing classroom video path with `tools/camera_demo.py`. For identity integration, SG-3 must supply the agreed fields, enrollment IDs, recognition similarity calibration, and preferably appearance embeddings. Once Jetson hardware is available, repeat the benchmark and camera stress scenarios while the actual detector and recognizer are running.

## Re-entry memory — 25 October 2026

Built on a second Windows 11 workstation with MSYS2 UCRT64 GCC 13.2.0, CMake 3.31.6 and Ninja, Release, static link. This is not the w64devkit build timed above, so the timings are not comparable.

| Check | Result |
|---|---|
| C++ core cases (CTest) | 51 passed, 0 failed: the 44 existing cases plus 7 re-entry cases, each covering the legacy and observation profiles where relevant |
| Process/IPC tests | 4 passed, 2 skipped (need `tools/run_demo.py` recordings) |
| Memory off versus the unchanged branch build | Same 74 inputs (mock scene, 32 crossing, 32 jitter, 9 re-entry scenes) × legacy/observation profiles: all 63,480 output frames identical except `processing_ms` |
| Memory off, integrated checkout | Seeded audit: 41 of 41 groups passed, including 32 crossing/occlusion seeds, malformed-wire fuzzing and the 3,000-frame 512-dimension soak. Stability comparison: 32 jitter + 32 crossing seeds passed for both profiles |
| Memory on, same 32 crossing seeds | 0 track-ID changes, 0 wrong and 0 missing confirmations for both profiles; every output schema-valid |
| Controlled re-entry experiment | See [the experiment](reentry_experiment.md). Median return latency 500→200 ms (stride 1), 1,600→300 ms (stride 3), 3,200→700 ms (stride 6); look-alike failure case 6→30 wrong frames at stride 6 |

The audits are from the integrated `main` checkout and are not part of this module branch. No camera, classroom video, real recognition model or Jetson was used for these checks.
