# SG-4 Tracking and Identity Association — Midterm Evaluation

**Course:** CS-477 Computer Vision · **Group:** 1 (G1-A1) · **Subgroup:** SG-4

| Name | Registration No. |
|---|---|
| Hamza Al Zuhair | 456299 |
| Hamza Yaqoob | 465444 |

---

## 1. What SG-4 does

SG-4 sits between recognition (SG-3) and attendance (SG-5).

- **Input (from SG-3), each frame:** face boxes, quality scores and recognition matches (student ID + similarity, or unknown).
- **Output (to SG-5), each frame:** a stable track ID for each face, the confirmed student ID (or pending/unknown), confidence and observation counts.

Recognition on one frame can be wrong or missing. SG-4 follows each face over
time and only confirms an identity after several consistent recognitions. This
stops one bad frame from marking the wrong student present.

---

## 2. Algorithms

| | Tracker | Why |
|---|---|---|
| **Primary** | **Observation tracker** (`config/observation.json`): Kalman filter with face-size-aware noise, gated Hungarian matching (IoU + appearance + identity), recovery from the last real observation, quality-weighted identity voting | On our live webcam test, the legacy tracker kept changing a still person's track ID when their head moved slightly. The observation tracker allows box-size jitter and recovers tracks after short misses. It is the default in the app. |
| **Backup** | **Legacy tracker** (`config/default.json`): SORT/Deep SORT-style Kalman + gated Hungarian matching, with the same identity voting but without last-observation recovery | Simpler and slightly faster (0.14 vs 0.19 ms per frame at 30 faces). Kept for comparison and as a fallback. |
| Optional | **Re-entry memory** (`config/observation_reentry.json`) | A student who leaves and comes back gets their identity back faster. Off by default because it can also make a wrong look-alike match last longer. |

**Identity rule (both trackers):** a student is confirmed only after at least five
votes with quality ≥ 0.5 and similarity ≥ 0.65, with at least 80% agreement. One
student ID can belong to only one live track at a time.

The observation tracker uses ideas from the
[OC-SORT paper](https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html)
(recovery from the last observation). It is our own C++ code, not a copy or full
reproduction of OC-SORT.

---

## 3. Test results

| Test | Result |
|---|---|
| C++ unit tests | 51/51 passed (clean build of [code/](code/), 28 Nov 2026) |
| End-to-end demo, 180 frames over ZeroMQ | Passed all 8 checks: crossing students, short occlusion, long absence and return, unknown person rejected, isolated wrong recognitions ignored, unique IDs, schemas, ordered IPC |
| Pedestrian tracking benchmark (MOT16/MOT20, noisy boxes, selected held-out windows) | ID switches 4,258 → 171 after face-size-aware noise. Pedestrian boxes, not classroom faces. |
| Re-entry memory experiment (synthetic, 10 seeds × 180 s) | Median return time 1,600 → 300 ms with recognition on every third frame. Look-alike case got worse: 6 → 30 wrong frames. |
| Live webcam in the full app (one person, 28 Oct 2026) | All five stages ran together. After leaving the camera for 6 s, the student's name came back in 1.2 s with memory, versus 2.5 s without. This checks that it works; it does not measure accuracy. |

**Limitations:** no Jetson measurements yet; no labeled classroom video with many
students has been tested for tracking accuracy; the constant-velocity model can
fail on fast, sudden movement.

Latency details: [latency.md](latency.md) · Final demo video: [SG4_Demo_Video_FINAL.mp4](SG4_Demo_Video_FINAL.mp4) · Midterm video: [demo_link.md](demo_link.md)

---

## 4. How to run

See [code/README.md](code/README.md). Short version, from `code/`:

```powershell
pip install -r requirements.txt -r requirements-build.txt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
python tools\run_demo.py
```

---

## 5. Latency / FPS (summary)

Tracker core only, Intel i5-8400H CPU, not Jetson:

| Faces | Primary mean | Primary p99 | Backup mean |
|---|---|---|---|
| 30 | 0.195 ms | 0.335 ms | 0.142 ms |
| 60 | 0.643 ms | 0.980 ms | — |

---

## 6. AI tools and open-source disclosure

**AI tools:** Claude Code (Anthropic) and OpenAI Codex.

Claude Code and OpenAI Codex were used as typists: they wrote code and
documentation to our specifications. Hamza Al Zuhair and Hamza Yaqoob designed
the tracker, chose the algorithms and thresholds, set up the experiments, and
reviewed and tested all code.

**Open-source libraries** (downloaded at build time, versions pinned with SHA-256):
- [Eigen 3.4.0](https://gitlab.com/libeigen/eigen): matrix maths for the Kalman filter (MPL-2.0)
- [nlohmann/json 3.12.0](https://github.com/nlohmann/json): JSON messages (MIT)
- [libzmq 4.3.5](https://github.com/zeromq/libzmq) and [cppzmq 4.11.0](https://github.com/zeromq/cppzmq): messaging between subgroups (MPL-2.0 / MIT)
- Python: [pyzmq](https://github.com/zeromq/pyzmq), [jsonschema](https://github.com/python-jsonschema/jsonschema); for the camera demo only: [OpenCV](https://github.com/opencv/opencv) (including its Haar face cascade) and [NumPy](https://github.com/numpy/numpy)

**Method references (ideas, no code copied):** [SORT](https://arxiv.org/abs/1602.00763),
[Deep SORT](https://arxiv.org/abs/1703.07402), [OC-SORT](https://github.com/noahcao/OC_SORT).

**Benchmark data:** [MOT16](https://motchallenge.net/data/MOT16/), [MOT20](https://motchallenge.net/data/MOT20/) and
[KITTI MOTS](https://www.vision.rwth-aachen.de/page/mots), used locally for testing only.
None of the dataset files are in this repository.
