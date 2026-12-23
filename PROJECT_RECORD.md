# Attendance System — Implementation and Testing Record

### SG4 PR 61 review and replay-tool corrections — 16 December 2026

Reviewed the SG4 continuity/replay change at PR head `7519afa` against main
`22e592a` in an isolated Windows checkout, with user authorization to review and
merge. Corrected capture-resume provenance checks (effective quality/recognition
settings, gallery hash and video identity/geometry/timing), nonzero-start review
frame alignment, two-digit video geometry parsing and encoder-failure reporting.
The first 26-case Python run had one geometry-fixture failure; after correction,
the 23 app cases plus four replay regressions passed. The FFmpeg regression uses
12 plain-color frames and verifies rendered source frames 5/7/9; no face fixture,
camera, gallery, inference or Jetson test was executed. A fresh Release native
build uses w64devkit GCC 15.2, CMake/Ninja and cached pinned Eigen/JSON/ZeroMQ
sources; CTest passes 1/1 with 64 internal cases. These overlapping checks are
not an additional classroom accuracy measurement. Source hashing remains
optional under the existing explicit `--skip-hash` flag. GitHub reported no CI
check runs or status contexts; desktop diagnostics were unavailable, so REST
was used. [Review and saved logs](docs/pr61-review/README.md).

The freshly built tracker also passed the 180-frame synthetic IPC demo's eight
checks and five IPC tests; one optional video-camera adapter case skipped because
its synthetic video was not generated. The controls test geometry/contracts and
synthetic identities, not measured biometrics.

Update-history entry: 2026-12-16 — reviewed SG4 PR 61, corrected replay provenance
and source-frame alignment, and verified native/app/focused controls on Windows.

**Last updated: 16 December 2026.** Current Jetson workspace:
`/home/jetson/Desktop/G1-A1-Automatic-attendance-sys`; earlier Windows evidence
retains its original `H:\CV_Project` paths.

This is the living record of what we built, which tools and resources we used,
what we tested, what each test showed, and what changed because of it. Future
implementation and testing work must update this file; the maintenance rule is
in [AGENTS.md](AGENTS.md).

**Current position:** SG1–SG5 work independently and together as a research
prototype. The testing app is operational. Dependable classroom recognition and
Jetson deployment remain unverified. Successful interface tests do not establish
recognition accuracy; the strongest recent recognition test still identified
only 52% of intended known-person probes end to end.

## 1. Project inputs and architecture

The user requested isolated modules that also operate together, demo identities
until a real student database is available, live/video testing, an easy UI,
retention of SCRFD while using faster YuNet, and eventual Jetson Orin Nano 8 GB
deployment. The likely classroom camera limit is 1080p.

Project plans were supplied as `AttendanceSystemInstructions.txt`,
`Phase 1 Interface Definition & Mock.txt`, `SG2.txt`, `SG3.txt`, and `SG5.txt`,
originally referenced on `H:\`. They were design inputs, not evidence that an
algorithm, accuracy claim or hardware-speed claim was correct. The current
implementation and verification reports are the evidence; original plan files
are not currently present at those root paths. SG3's fact-check decisions are
preserved in [its decision record](sg3_face_recognition/docs/decisions.md).

| Stage | Job | Main input → output | Current implementation |
|---|---|---|---|
| SG1 | Face detection | Original frame → face boxes, detector scores, immutable frame descriptor | YuNet or SCRFD |
| SG2 | Face quality and alignment | SG1 boxes/original pixels → accept/reject, quality, aligned RGB/tensor descriptors | OpenCV/NumPy, five-point landmarks and approximate pose |
| SG3 | Face recognition | Accepted tensors + enrolled gallery → known ID / UNKNOWN, similarity and appearance vector | MobileFaceNet ONNX, cosine matching, SQLite gallery |
| SG4 | Tracking and identity association | All recognition observations → persistent tracks and confirmed identities | Selectable legacy or observation-based C++ tracker; temporal identity votes |
| SG5 | Attendance | Confirmed, currently observed tracks → attendance rows and evidence | CPU Python policy engine, SQLite and CSV |

Production source is isolated under `sg1_face_detection` through
`sg5_attendance`. `app/` composes the modules; `integration/` tests their
handoffs; `benchmarks/` holds independent research data, evaluators and reports.
SG4 does not detect/recognize faces; SG5 does not run neural models.

Standalone streaming uses versioned JSON and ZeroMQ: SG1→SG2 port **5501**,
SG2→SG3 **5502**, SG3→SG4 **5555**, SG4→SG5 **5556**. PUB/SUB supports live
consumers but can drop messages; PUSH/PULL is used for deterministic process
tests. The app uses validated Python-stage contracts and JSONL stdin/stdout for
native SG4. Frame/tensor files are immutable, leased and bounded; a port alone
does not make files accessible on another machine.

Detector score, SG2 quality, SG3 cosine similarity, SG4 vote confidence and SG5
attendance evidence are different signals. None is interchangeable with a
probability that a student is correctly identified.

## 2. Tools, libraries and resource sources

These are the major tools actually used. Versions below describe the current
Windows development environment, not an installed Jetson environment.

| Tool/resource | Used for | Source/version or evidence |
|---|---|---|
| Python / pip / `.venv` | SG1, SG2, SG3, SG5, server, downloads and tests | Existing Python **3.11.9** install; packages from [PyPI](https://pypi.org/); module requirements remain separate |
| OpenCV | Video/webcam capture, YuNet DNN, ROI statistics, pose, affine alignment, visual test recordings | **4.12.0.88** Python package; [official documentation](https://docs.opencv.org/4.12.0/) |
| NumPy | Native pixel arrays, normalization and vector matching | **2.2.6**; arrays load with `allow_pickle=False` |
| ONNX / ONNX Runtime CPU | Graph inspection/preparation and SCRFD/MobileFaceNet inference | **1.19.0 / 1.30.0**; [ONNX](https://onnx.ai/), [ONNX Runtime](https://onnxruntime.ai/) |
| pyzmq / JSON Schema | Independent process communication and contract validation | **27.1.0 / jsonschema 4.25.1**; [ZeroMQ](https://zeromq.org/) and [JSON Schema](https://json-schema.org/) |
| C++17 / Eigen | SG4 Kalman matrices and tracking core | Eigen **3.4.0** from its official GitLab release |
| nlohmann/json / libzmq / cppzmq | Native SG4 JSON and transport | **3.12.0 / 4.3.5 / 4.11.0**, official release archives with pinned SHA-256 |
| CMake / Ninja / w64devkit GCC | Windows native builds and C++ checks | **CMake 3.31.6**, **Ninja 1.11.1.4**, portable w64devkit **2.4.0**; source URLs/hashes in [CMake configuration](sg4_tracking/CMakeLists.txt) and [Windows build script](sg4_tracking/scripts/build_windows.ps1) |
| SQLite / Python standard library | Galleries, atomic attendance persistence, CSV, HTTP server and helper scripts | [SQLite](https://www.sqlite.org/); SG5 uses WAL/transactions and one writer lease |
| React / React DOM / Vite | Attendance Studio UI | **19.1.1 / 19.1.1 / 6.4.3**; [package lock](app/frontend/package-lock.json); current Node **24.18.0**, npm **11.16.0** |
| Python unittest / CTest / custom harnesses | Unit, real-model, native, IPC, replay, fault and load tests | `tests/` in each module, plus `integration/` and `benchmarks/tests/` |
| TrackEval | HOTA, MOTA, IDF1, switches and fragmentation | [Official implementation](https://github.com/JonathonLuiten/TrackEval), commit `12c8791b303e0a0b50f753af204249e622d0281a`; MIT notice retained |
| SciPy / pycocotools / tabulate | Benchmark helpers, pedestrian-mask decoding and report formatting | **1.15.3 / 2.0.11 / 0.9.0**; benchmark-only requirements |
| SHA-256 / bounded archive handling | Source fingerprints, reproducibility and dataset integrity | Model/source manifests; [validated ZIP extractor](benchmarks/extract_dataset_zip.py) rejects traversal, links, Windows devices/streams and excessive size |
| Codex, PowerShell and in-app browser automation | Building/editing, official-source checks, downloads and rendered UI verification | Local commands and browser interaction; screenshots kept outside source tree |
| Built-in ImageGen | Initial app visual concept | [Design brief](app/design/design.md), `app/design/concept.png`; working controls are React/CSS |
| TensorRT / NVIDIA `trtexec` | Prepared deployment build plans | [NVIDIA documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html); **dry-run preparation only, no target engine/inference verified** |

We used pretrained ONNX models. We did **not** train a new face detector or
recognizer from scratch, or claim that PyTorch/TensorRT conversion improved
accuracy. The InsightFace Python library itself is not required by our adapters.

## 3. What implements each stage

### SG1 — Detection

**Implementation:** Python/OpenCV YuNet and a separate ONNX Runtime SCRFD adapter.
Both map detections back to original pixels, apply thresholding/NMS and preserve
the original frame for downstream processing. Empty frames are emitted too.
Mock boxes, offline replay, tiling, evaluation and profiling tools are separate
from real model inference.

**Model sources:** pinned OpenCV Zoo
[YuNet March 2023 ONNX](https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)
and InsightFace [v0.7 `buffalo_m`](https://github.com/deepinsight/insightface/releases/tag/v0.7),
member `buffalo_m/det_2.5g.onnx`. SCRFD output-shape annotations were repaired for
dynamic sizes; neural weights were unchanged. Hashes and download logic:
[SG1 model source](sg1_face_detection/sg1_face_detection/model.py).

**Current choices:** standalone SG1 defaults to SCRFD; the app defaults to
**YuNet 640** and offers **YuNet classroom 960** and **SCRFD-2.5G**. The width
setting is a limit, not a promise that every source is resized to that width.
SCRFD retains its 1920-pixel long-side cap. Optional tiling/refinement is available
but is not enabled by default.

**Changes caused by tests:** replaced the initial standalone YuNet default with
SCRFD after specific false-positive/missed-face probes; retained YuNet for CPU
speed; added one 640-pixel SCRFD fallback when the main pass finds no faces;
added the selectable 960 YuNet profile using WIDER development results.

**Limits:** tiny/occluded faces, false detections and printed faces remain possible.
Detection alone cannot establish identity or physical attendance. Real TensorRT
conversion/runtime and target throughput are pending in the
[SG1 Jetson checklist](sg1_face_detection/docs/JETSON_DEPLOYMENT_TODO.md).

### SG2 — Quality, alignment and preprocessing

**Implementation:** original-pixel ROI extraction; minimum size; Laplacian blur;
gray intensity/extreme exposure fractions; five YuNet landmarks; OpenCV SQPnP
with generic 3D face geometry; quality score and five-point similarity alignment.
It owns a separately pinned copy of the same OpenCV YuNet asset, so it does not
import SG1. Accepted output is **112×112 RGB** plus **float32 RGB CHW**, normalized
as `(pixel − 127.5) / 127.5`; rejected observations retain reasons and boxes.

**Current baseline:** width AND height ≥32 original pixels; Laplacian variance
≥80; mean gray 45–210; yaw/pitch/roll limits 45°/35°/30°; minimum combined quality
0.45. Defaults/configuration: [SG2 guide](sg2_face_quality/README.md).
These are provisional gates, not universally validated suitability thresholds.

**6 October camera-gating fix:** the app now offers Standard (blur cutoff 80)
and Camera tolerant (30), with frozen/reported per-session SG2 configuration.
Standalone SG2, photo import and old saved sessions retain Standard. Only the
hard blur gate changes; scoring, other quality gates and recognition thresholds
remain. The lower cutoff is a provisional camera option, not classroom calibration.
Numeric blur/match diagnostics and an explicit all-rejected warning were added.
R14 records the failure, paired JPEG diagnostic and later user-operated live run.

**Changes caused by tests:** blur measurement now downsamples only ROIs larger
than 256px on their long side, fixing rejection of high-resolution reference
portraits while retaining native size/exposure/alignment evidence. The earlier
heavy validation consumer required explicit archived artifacts; later real SG3
integration passed actual two-second live leases.

**Limits:** generic pose and assumed intrinsics require real camera calibration.
No dedicated mask/occlusion classifier is implemented. Accepted faces can still
fail recognition. [Quality verification](sg2_face_quality/docs/verification.md).

### SG3 — Recognition and enrollment

**Implementation:** InsightFace **MobileFaceNet `w600k_mbf.onnx`** from the
[v0.7 `buffalo_sc` pack](https://github.com/deepinsight/insightface/releases/tag/v0.7),
run on ONNX Runtime CPU. It consumes SG2's 112×112 normalized RGB input, batches
eligible faces and produces unit **512-value embeddings**. Model/preprocessing
fingerprints prevent incompatible gallery use.

SQLite stores explicitly labeled references. Normalized per-person centroids
are matched by exact vectorized cosine similarity. Default similarity ≥**0.65**
and best-versus-second-person margin ≥**0.08** are unchanged. Completed nonmatches
are `UNKNOWN`; rejected, unavailable or skipped inputs have null identity.
Their boxes still reach SG4. Unknown people are never enrolled automatically.

The ONNX model already existed; only batch annotations were corrected, with graph
nodes/weights and numerical batch equivalence checked. No PyTorch re-export was
needed. [Model/source hashes](sg3_face_recognition/sg3_recognition/model.py).

**Changes caused by tests:** corrected PUSH/PULL binding roles; replaced expensive
dense-vector schema validation with bounded numeric/vector checks, eliminating
six observed tensor expiries in the final street run. The app now recommends
3–5 distinct enrollment views and rejects exact copied files within each student.

**Not adopted:** an enrollment-view-plus-centroid matching experiment improved
calibration recall by only two probes; production matching was retained.
Stronger models and threshold changes await representative calibration/test data.
[Recognition verification](sg3_face_recognition/docs/verification.md).

**6 October recognition investigation:** two supplied files successfully enrolled
one identity but decoded to the same photo. A failing camera session skipped all
166 detections because SG2 rejected blur; SG3 had never attempted matching.
Permitting the saved JPEG through the camera quality profile yielded cosine
0.7426 against the unchanged 0.65 threshold. Later live operation produced 292
known observations and one SG5 Present row. This resolves the demonstrated gating
blockage, not the broader held-out recognition accuracy limitation. See R14.

### SG4 — Tracking and identity association

**6 October update:** new app sessions default to the **Observation tracker**;
the previous **Legacy tracker** remains selectable and independently runnable.
Standalone default configuration and saved sessions without a tracker field keep
legacy behavior. Original sources/config/binary fingerprints are preserved in
[the snapshot](sg4_tracking/comparison/legacy_2026_10_06/manifest.json).

The new mode adds face-size-aware localization/size noise independent of SG2
recognition quality; fresh/lost matching passes; bounded last-observation recovery
and direction costs; filter restoration plus at most eight virtual corrections
after gaps; actual detected boxes for live overlays. Virtual corrections add no
hits/votes/attendance. Its profile permits 60 missing frames / 3 seconds and
three tentative misses; positive identity evidence expires after 1.5 seconds.
Wire schemas, recognition thresholds and SG5 policy remain unchanged. See
[the dated comparison](integration/sg4_stability_2026-10-06.md) and
[alternative source](sg4_tracking/src/observation.cpp).

**Implementation:** our CPU-only C++17/Eigen tracker, using an eight-state
constant-velocity Kalman filter for box center/size/velocities, capture-time
updates, Joseph-form covariance correction, Mahalanobis gating, Hungarian
assignment, IoU, optional appearance and recognition disagreement costs.
The [Deep SORT paper](https://arxiv.org/abs/1703.07402) supports combining motion
and appearance; we do not claim to reproduce the full Deep SORT implementation.

Tentative/confirmed/lost/expired lifecycles, bounded quality-weighted identity
votes and unique student ownership are implemented. Default identity voting
requires quality ≥0.5, similarity ≥0.65, five supporting votes, sufficient weight
and 80% support. Geometry needs three observations. Predicted/lost tracks have
`observed=false`; they are not new attendance evidence.

**Changes caused by tests:** strong motion-compatible appearance can recover
disjoint boxes after occlusion and during low-FPS initialization; unobserved
tracks yield full-capacity slots to new detections; appearance is normalized once
per frame; queues are bounded to 16 messages per peer. MOT/KITTI testing led to
box-height-aware initial/process/measurement covariance above a 64px reference.

**25 October update — optional re-entry memory:** an expired track's confirmed
identity evidence and appearance template can be restored to a returning face's
new track. This requires a strong appearance match and one fresh reliable
recognition that agrees, and it supplies at most four votes. It is off by default
and output with it off is identical to before. Track IDs are still never reused.
Controlled synthetic results and the look-alike failure case are in
[the experiment](sg4_tracking/docs/reentry_experiment.md); see the
25 October history entry below.

**Limits:** no general persistent reidentification after an expired track (the
optional memory is bounded, opt-in and synthetic-tested only); strong
acceleration can fragment this constant-velocity model; body-box benchmarks do
not establish classroom face-tracking accuracy. Cached identity confidence is
vote agreement. [Algorithm/configuration](sg4_tracking/docs/design.md),
[four-stage audit](integration/deployment_readiness.md).

### SG5 — Attendance

**Implementation:** independent CPU Python engine consuming the exact SG4 v1
contract; no OpenCV, NumPy, ONNX or upstream module imports. SQLite transactions
persist session/checkpoint/attendance/track evidence; WAL supports UI readers;
writer leases, explicit resume and idempotent duplicate handling protect records.
CSV export escapes formula-like names/IDs.

Default Present policy: **60 consecutive eligible observations AND ≥3 seconds**,
with current observation, established track, confirmed roster identity and SG4
confidence ≥**0.80**. Gaps/lost/pending/weak observations reset the current streak.
Track fragments merge into one student row; each frame counts at most once per
student; upstream cumulative `frames_seen` is not added as new evidence.

**Changes caused by tests:** transaction/restart/bounds checks and Windows atomic
status-file retry handling; bounded unknown history; explicit distinction between
Not yet confirmed during a run and Absent after finalization.

**Limits:** Absent means insufficient camera evidence, not proof of physical
absence. SG4 v1 does not expose fresh recognition on every frame, so SG5 counts
confirmed track observations, including cached identity. The new Observation
tracker bounds positive-identity staleness to 1.5 seconds; preserved legacy
behavior lacks this timeout. Neither proves every cached observation is correct.
[SG5 guide](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/sg5_attendance/README.md),
[verification](integration/sg5_verification.md).

## 4. App and camera work

Attendance Studio is a separate local Python server and React UI. It supports
demo/video/webcam sources, a student-photo root (`student-ID/*.jpg`), optional
CSV names, explicit Import photos, named boxes, Present/waiting/quality views,
stage totals, attendance filters/evidence, expected-face counts, saved snapshots,
CSV and bounded diagnostic reports. Session roster, gallery, policy and detector
settings are frozen. Failed imports leave the previous active gallery intact.

The external webcam worked in Windows Camera but its Media Foundation path
stalled in the app. DirectShow delivered 1920×1080. Resolution changes reverted
the device to slow YUY2, so MJPG is reapplied after setting dimensions. Auto now
uses DirectShow on Windows; users can select another driver/index and Check camera.
Start timeouts, brief empty-read retries and Stop/release handling are bounded.

**Actual physical-camera result:** 716 frames through all five stages, 1920×1080,
camera index 1/DSHOW/MJPG, no processing error, about 9.16 processing FPS and 697
capture skips. No faces were visible, so this verified camera acquisition and
negative attendance, not positive recognition. Evidence:
[before](H:/CV_Project/integration/output/camera_backend_probe/before.json),
[format negotiation](H:/CV_Project/integration/output/camera_backend_probe/format_order.json),
[after](H:/CV_Project/integration/output/camera_backend_probe/after.json).

The app binds to localhost. It is a classroom testing prototype, not a public
hosted service. [App instructions](app/README.md),
[launcher](<H:/CV_Project/Start Attendance App.cmd>).

## 5. Testing resources: what we obtained, did and learned

### R01 — OpenCV portrait, synthetic fixtures and crowded-image sample

**Source:** OpenCV [sample portrait](https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/lena.jpg)
and OpenCV's `largest_selfie.jpg` example. The portrait was explicitly assigned
demo IDs (`DEMO-001` in early module tests; `DEMO001` in the app), never treated
as a real student. Source hashes are in
[sample provenance](H:/CV_Project/modules/sg1_face_detection/output/samples/sources.json).

**Tests/results:** 45-frame repeated two-face detection/quality/recognition demo;
23-face multi-scale proxy plus empty frame; crowded-image smoke check. Initial
proxy AP50=1.0 and local mAP50:.95≈0.727 at a low 0.05 threshold with 80 false
positives; crowded smoke produced 156 boxes. These are artificial/proxy results,
not classroom accuracy. Repeated same-person boxes also verified SG4's unique
identity ownership. Synthetic boxes/signatures isolate tracking/policy behavior.

**Retired for future testing — 6 October 2026:** the user rejected the
Amina/prepared single-portrait demo, including the equivalent Lena fixture.
Historical results above and in R13 remain recorded, but this fixture must not
be rerun as a test. Future real-model tests should use user camera/video data or
representative labeled datasets; synthetic geometry controls remain separate.

### R02 — Room webcam and Pexels classroom clip

**Obtained:** user-connected room webcam; cottonbro studio's
[People Studying Together](https://www.pexels.com/video/people-studying-together-6209575/)
under the [Pexels license](https://www.pexels.com/license/). Download: 457 frames,
18.28 seconds, 4096×2160; a 640px-wide copy was prepared with transformation hashes.

**Tests/results:** SG1 plus separate validating consumer passed 300 webcam
frames and both 457-frame video runs. Processing throughput: room webcam 26.72
FPS, original 4K clip 3.55 FPS, smaller copy 39.87 FPS offline. Original pixels,
ordered messages, boxes, leases and cleanup passed. The room webcam produced one
box per frame. Video counts differed by resolution; there were no independent
box labels. This established capture/handoff and resolution cost, not identity
accuracy. [Report](sg1_face_detection/docs/live_testing.md).

### R03 — User-provided classroom and street recordings

**Source:** local `C:\Users\hamza\Downloads\ClassTestVideo`; originals were not
modified. First pair: `15861388_2160_3840_30fps.mp4` (257 classroom frames; prepared
aspect-preserving 1080×1920 copy) and `18672144-hd_1080_1920_30fps.mp4` (573 street
frames). New pair: `17418628-hd_1920_1080_60fps - Trim.mp4` (640 frames) and
`17422380-hd_1920_1080_60fps.mp4` (924 frames). The new pair are street scenes.

**Tests/results:** all initial 830 and new 1,564 SG1 frame handoffs passed.
Initial YuNet review found a back-of-head false positive and a small visible-face
miss; 640px tiling retained both defects and cost about 2.6–2.7× inference on the
sampled frames. SCRFD passed 18/20 selected review regions versus YuNet 13/20,
repairing those two earlier probes; remaining masked/tiny misses and one local
regression were recorded. New full-video CPU throughput was about 4.3–4.5 FPS
with recording/IPC, below source playback. These clips had no full box/track
annotations, so counts and spot checks were not global accuracy scores.

**Effect:** introduced SCRFD while keeping YuNet, and exposed SG2 camera-detail
limits. On 257 classroom frames only **10/5,283** observations passed SG2;
**5,176** triggered the native 32px size gate. Reports:
[initial videos](sg1_face_detection/docs/user_video_testing_2026-10-04.md),
[upgrade](sg1_face_detection/docs/detector_upgrade_2026-10-04.md),
[SG2](sg2_face_quality/docs/verification.md).

### R04 — SCface public examples

**Obtained:** **32 original images of ONE person**, comprising one frontal
enrollment reference and 31 distinct probes. This is one subject's public sample,
not a full multi-person dataset. The full database is free for qualifying
research requests but requires institutional letterhead and a release agreement
signed by a full-time staff member. We did not send that request/sign an
agreement or obtain the full database. [Author's access procedure](https://www.scface.org/).

**Tests/results:** native images plus 21 synthetic 1080p canvases; the evaluated
probe/scale cases total 52. SCRFD image-hit coverage improved **43/52→52/52** after
the large-face fallback; YuNet found faces in 44/52. The revised blur calculation
accepted the high-resolution reference and increased YuNet quality acceptance
**20→24**. These are image-hit counts, not box precision/recall.

**Recognition finding:** all 15 visible-light surveillance probes remained
unrecognized at the current threshold. Six accepted held-out camera 3–5 probes
all failed SG3 matching. Close-up pose probes performed better. There were no
unknown subjects to estimate false identification. One-person threshold tuning
would not establish a dependable classroom operating point.

**Effect:** directly prompted the SG1 fallback and SG2 blur-scale improvement;
demonstrated the remaining surveillance recognition weakness. A full-data
adapter now separates enrollment/calibration/held-out cameras and retains quality
failures. [Results](benchmarks/RESULTS.md),
[source hashes](H:/CV_Project/benchmarks/data/sources.json),
[adapter workflow](benchmarks/README.md).

### R05 — Kaggle FER2013

**Obtained:** [Msambare's FER2013 archive](https://www.kaggle.com/datasets/msambare/fer2013).
Used 490 unique native 48×48 test images: seeded 70 per expression class. Its
metadata records database/content licenses; it was not assumed to be CC0.

**Tests/results:** both detectors and real SG2/SG3; YuNet image hits 390, quality
accepts 339; SCRFD image hits 434, accepts 312. Every accepted crop reached SG3
and was UNKNOWN against the one-subject gallery. Expression labels are not
identity labels. This exercised expression/quality/unknown paths, not student
recognition accuracy or a verified human false-acceptance rate.
[Results](benchmarks/RESULTS.md),
[metadata](H:/CV_Project/benchmarks/data/fer_metadata.json).

### R06 — MOT16/MOT20 and TrackEval

**Obtained:** official [MOT16](https://motchallenge.net/data/MOT16/) and
[MOT20](https://motchallenge.net/data/MOT20/) label archives, metadata and supplied
public detections, plus pinned official TrackEval. These runs replayed pedestrian
boxes; raw video face detection and SG3 recognition were not measured.

**Tests:** six selected training-sequence windows, divided into development and
held-out windows. Oracle annotated boxes, seeded jitter/size noise with staggered
eight-frame gaps, and supplied public detections were compared. Ground-truth IDs
score outputs/select reproducible faults; they never enter SG4 identity/appearance
inputs. Lost predictions are excluded from observed-detection scores. Metrics:
HOTA/MOTA/IDF1, switches/fragmentation, prediction availability and center error.

| Noisy tracking window | Role | IDF1 before → after | ID switches before → after |
|---|---|---:|---:|
| MOT16-09, 1–525 | Development | 20.7%→89.7% | 1,855→20 |
| MOT20-01, 1–429 | Development | 51.3%→91.4% | 2,576→25 |
| MOT16-05, 1–837 | Held out | 33.0%→75.7% | 1,523→143 |
| MOT16-11, 301–600 | Held out | 11.2%→89.7% | 1,052→9 |
| MOT20-03, 501–800 | Held out | 92.1%→95.1% | 123→5 |
| MOT20-05, 1501–1680 | Held out/crowded | 82.6%→95.9% | 1,560→14 |

**Effect/result:** box-height-aware covariance reduced selected held-out noisy
switches **4,258→171**. Public-detection MOT16 IDF1 also improved; crowded MOT20
public-detection recall remained weak. Prediction availability improved, but one
window's conditional center error worsened. These are local body-geometry subset
results, not leaderboard scores or face-tracking accuracy.
[Full result/limits](benchmarks/RESULTS.md),
[before](H:/CV_Project/benchmarks/output/baseline/tracking/report.json),
[after](H:/CV_Project/benchmarks/output/improved/tracking/report.json).

### R07 — KITTI MOTS

**Obtained:** [author's annotations](https://www.vision.rwth-aachen.de/page/mots)
for complete sequences 0002, 0013, 0016 and 0019. Pedestrian masks were decoded
with pycocotools and converted to tight boxes at 10Hz. CC BY-NC-SA 3.0 retained.

**Tests/results:** oracle and perturbed/gapped geometry, before/after SG4;
sequence 0016 noisy switches **422→211**, IDF1 **55.4%→76.3%**. Null-identity
controls reached SG5 without attendance marks. This supported the scale-aware
tracking change across another source; it is not an official segmentation/MOTS
score or face-recognition test.
[Report](H:/CV_Project/benchmarks/output/external_motion/report.json).

### R08 — MathWorks ball example

**Obtained:** Bassam Jalgha's
[Kalman Filter demo for Ball Tracking](https://www.mathworks.com/matlabcentral/fileexchange/42257-kalman-filter-demo-for-ball-tracking),
with the archive's BSD-style notice. It is a **falling paper ball**, different
from the suggested rolling green ball behind a box.

**Tests/results:** actual 46-frame clip; eight automatically detected visible
foreground-centroid proxies; baseline/improved SG4 and null-identity SG5 control.
Both tracker versions produced six proxy ID switches and proxy IDF1 25%; SG5
marked nobody. **Continuity failed on this accelerating target.** No manual
ground truth existed, so hidden-position accuracy was not established. This
documented a remaining constant-velocity limitation rather than an improvement.
[Report](H:/CV_Project/benchmarks/output/external_motion/report.json).

### R09 — WIDER FACE

**Obtained:** full validation images ZIP and split annotations from the
[CUHK-CSE release](https://huggingface.co/datasets/CUHK-CSE/wider_face).
The release card records CC BY-NC-ND 4.0; images remain in the original archive.

**Tests:** seed 20261004, event-stratified 244 development images/2,389 valid faces
and 488 held-out images/3,719 valid faces. Source pixels capped to 1920×1080
without source upscaling; confidence-ranked one-to-one IoU≥0.5 matching, invalid
box ignores, missed-face denominators, small/large/pose/occlusion buckets and
2,000 paired image-cluster bootstrap resamples. Development compared YuNet
640/960/1280 and SCRFD; the 960 profile was chosen before held-out scoring.

| Held-out detector | Precision | All-face recall | Small-face recall, square-root area <32px |
|---|---:|---:|---:|
| YuNet 640 | 86.3% | 50.0% | 28.8% |
| YuNet 960 | 87.4% | 60.1% | 43.4% |
| SCRFD | 96.0% | 63.8% | 47.8% |

**Effect/limits:** added YuNet 960 to the app; small-face gain interval was
+11.3 to +18.6 percentage points, but heavy-occlusion recall was only 22.1% for
960. These are local subset metrics, not official WIDER easy/medium/hard AP.
[Protocol/results](benchmarks/FACE_DATASET_RESULTS.md),
[held-out JSON](H:/CV_Project/benchmarks/output/wider_heldout/report.json).

### R10 — LFW

**Obtained:** raw `lfw.tgz` via the Figshare mirror specified by the
[official scikit-learn loader](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py),
verified against its published SHA-256. Open access does not make photos public
domain. Used **1,100 photographs**, not the entire archive for scoring.

**Tests:** real SG1/SG2/MobileFaceNet/SG3; 100 known people with three enrollment
candidates and five separate probes each, plus 300 independent unknown people.
Calibration and held-out subjects/galleries are disjoint. Each half has 50
intended known people, 250 known probes and 150 unknown-person probes. Detection,
quality and enrollment failures stay in end-to-end denominators; central-face
ambiguity and exact duplicate bytes are checked.

**Held-out result:** one requested reference enrolled 41/50 people and recognized
55/250 known probes (**22%**); three references enrolled 49/50 and recognized
130/250 (**52%**). Both had zero observed wrong known matches and zero false
accepts among 150 unknown-person probes. Zero in this sample has a one-sided
95% upper bound of about 1.98%; it is not a production false-match guarantee.
Pretraining identity overlap was not audited.

**Effect:** app recommends distinct multiple views and reports students with fewer
than three accepted photos. A calibration-only view-plus-centroid experiment
improved 55.6%→56.4% (two probes) and was **not adopted**. Thresholds were retained.
This local open-set protocol is not official 6,000-pair LFW verification.
[Results](H:/CV_Project/benchmarks/output/lfw/report.json),
[experiment](H:/CV_Project/benchmarks/output/lfw/template_calibration.json).

### R11 — Kaggle attendance datasets

**Downloaded/used:**
[msriram10/face-recognition-attendance](https://www.kaggle.com/datasets/msriram10/face-recognition-attendance),
450 procedurally drawn avatars across 30 synthetic labels with simulated logs.
The catalog states Apache 2.0 while archive/description state CC0; the conflict
is recorded. These are not real student portraits.

**Tests/results:** all 450 images through all five real stages with YuNet 640 and
960, using a separate LFW human gallery: **900 pipeline frame invocations**;
320 detections and 261 quality accepts per run; zero real-person matches and
zero Present marks. Simulated confidence/attendance logs were not input evidence.
This verifies negative/interface behavior, not human recognition accuracy.
[Report](H:/CV_Project/benchmarks/output/kaggle_avatars/report.json).

**Downloaded but excluded from inference:**
[huzaifa10/face-recognition-attendance-system-using-svm](https://www.kaggle.com/datasets/huzaifa10/face-recognition-attendance-system-using-svm).
It contained Python/model/pickle files rather than auditable JPEGs/box labels;
code and pickles were not executed/deserialized. VGG dataset metadata were also
inspected; model files were not adopted. A real-student Smart Attendance listing
with unclear licensing was not used. This avoided representing a promising
description as an actual usable accuracy benchmark.
[Downloaded metadata](H:/CV_Project/benchmarks/data/kaggle_svm_metadata.json),
[VGG metadata](H:/CV_Project/benchmarks/data/kaggle_vgg_metadata.json).

### R12 — Roboflow classroom COCO export

**Obtained:** Dataset Siswa SMK,
[Face recognition in classroom v10](https://universe.roboflow.com/dataset-siswa-smk/face-recognition-in-classroom/dataset/10),
CC BY 4.0. User completed sign-in and authorized terms; stalled browser export
was completed via the official dataset API using existing account access.
Temporary credentials were deleted; none are in the project record/reports.
Verified ZIP: 34,671,251 bytes, with source/hash/author notices preserved.

**Scope:** 207 exported images: 162 augmented training, 30 validation and 15 test;
40 annotated subject classes plus an unused parent category. Labels were
spot-checked visually as face boxes. Test had 563 labeled faces; validation had
1,074. One exact/source image overlapped test/validation, and six validation
sources occurred in training. A separate test excluded cross-split source-name
or exact-byte overlap, leaving **14 images/527 faces**. No settings were tuned
on these classroom results; subject class names did not become app identities.

| Detector, test excluding shared sources | Precision | Detection recall | Local AP@0.5 |
|---|---:|---:|---:|
| YuNet 640 | 77.2% | 78.6% | 72.0% |
| YuNet 960 | 80.3% | 84.3% | 81.9% |
| SCRFD | 91.8% | 95.8% | 91.8% |

**Other runs:** declared test recalls 79.0%/84.9%/96.1%; validation
82.7%/88.9%/96.5% respectively. CPU medians on the separate test were about
19/44/66ms per detector pass. These native source frames are 1280×720; only
185/527 labeled test boxes were ≥32px on both axes. Shared camera/subjects and
nearby captured frames limit independence/generalization. Detection scores do
not establish classroom recognition or tracking accuracy.

**Effect:** confirms SCRFD's stronger coverage and the useful YuNet 960 option;
records split leakage and back-row pixel limits. No frame hit the 256-face cap.
[Source/hash](H:/CV_Project/benchmarks/data/roboflow_classroom_source.json),
[separate test](H:/CV_Project/benchmarks/output/classroom_v10_test_clean/report.json),
[declared test](H:/CV_Project/benchmarks/output/classroom_v10_test/report.json),
[validation](H:/CV_Project/benchmarks/output/classroom_v10_valid/report.json).

### R13 — OC-SORT algorithm reference and 6 October tracking controls

**Source inspected:** [CVPR 2023 OC-SORT paper](https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html)
and [official repository](https://github.com/noahcao/OC_SORT). Last-observation
recovery/re-update ideas informed our own alternative C++ mode. No OC-SORT model,
Python library or upstream implementation was installed/copied; this is not a
full reproduction. Existing Eigen/JSON/ZeroMQ dependencies remain.

**Tests/results:** two saved camera logs (805 frames) replayed as geometry proxies;
the all-skipped 283-frame session had 77 IDs with its historical binary, 8 with
current legacy and 7 with Observation. Current largest-box ID changes 10→8;
522-frame proxy unchanged at one change. These lack labeled identity ground truth.
The display follows detector boxes exactly in the alternative.

32×240 stationary-jitter controls covering four quality levels: legacy 1,732
ID changes versus Observation zero, one track per seed. Both pass separate
32×240 crossing controls: 44,916 scored observations, zero switches/wrong or
missing confirmations; 556 ambiguous observations excluded. Ideal signatures
are not real biometrics. The earlier all-zero-quality jitter run passed both
profiles; adding quality variation exposed the legacy coupling defect.

Reused four frozen noisy MOT held-out windows: switches **171→66** overall, but
MOT20-05 **14→21**, and IDF1 decreased on three windows. This mixed result is
retained; settings were not retuned on these held-out results. A 70-frame
recognition-dropout control marks Present with legacy cached identity and stays
unmarked with the alternative's timeout, under identical SG5 defaults. This is
a conservative policy difference, not proof that someone physically left.

Seven real five-stage video cases pass **580 frames**, using a separate public
Lena gallery and the first 60 frames of each available user street video. New
mode soak: 3,000 frames /30 faces /512-value embeddings, stable IDs and 128KiB
RSS growth after warmup. Final suites: **44 C++ cases, 6 SG4 IPC, 35 SG5 and
39 app tests**, all passed. The production UI passes desktop/mobile profile
switching, named Present demo and console checks; startup preview 404s fixed.

**Failed fresh webcam attempt:** index 1 /DirectShow /1080p did not open;
**zero frames**, no live tracking pass. Source feeds with blur/exposure problems
or distant false boxes still require camera/detector attention. Initial portable
compiler PATH and two new test-fixture API errors were corrected before final
checks. [Complete results, commands and evidence](integration/sg4_stability_2026-10-06.md).

### R14 — User-supplied enrollment and room-camera recognition blockage

**Source/access:** two locally supplied enrollment files, one saved camera JPEG
from the user's failed session, 20 newly captured diagnostic frames, and a later
user-operated live run. No download, new license/access condition, recognizer
weights or external library change. Files in the former demo source folder now
contain the user's enrollment; no retired Amina/Lena fixture was run or recreated.
Two enrollment files decode to identical pixels: **one distinct view**.

**Failure/fix:** original 166 frames /166 detections were all blur-rejected by
SG2 at cutoff 80, so SG3 skipped everything. The first raw-frame sample measured
50.4. A paired saved-JPEG test measured 38.01: Standard rejected, Camera tolerant
(30) accepted with quality 0.669 and known cosine 0.7426. Model/matching thresholds
stay 0.65/0.08; lowering recognition thresholds was unnecessary. Heavy Gaussian
blur (variance 2.11) remains rejected; empty input produces no detections.

**Test scope/results:** five fixed inputs plus 20 fresh camera frames, evaluated
under two profiles (**50 input/profile evaluations**, not people). Fresh frames
had zero detected faces and provide acquisition evidence only. Later user-operated
live session: **377 frames /439 detections /365 quality accepts /74 rejects**;
SG3 **292 known /73 unknown /74 skipped**, SG5 **one Present**. One enrolled identity;
other face observations have no independent labels. This is a new capture, not a
controlled replay of the failing 166 frames. Actual camera index 0/DirectShow
supplied 1280×720/YUY2 despite requested 1080p. Reason counts overlap.

**Tools/verification:** existing Python/OpenCV/ONNX Runtime CPU, native SG4 and
SG5; new app quality-profile adapter, frozen settings and numeric diagnostics.
Selected app suites passed **42 checks** (four new); Vite build passed. Existing
Playwright/installed Chrome verified real stopped-session readings and profile
selection at desktop/mobile sizes with zero console errors/warnings. Initial QA
attempts failed from concurrent user capture, initialization timing and a hidden
option locator; corrected harness passed. No retired portrait-based module test
or enrollment-duplicate fixture was rerun.

[Complete investigation/code/QA evidence](integration/recognition_quality_2026-10-06.md),
[numeric gate report](H:/CV_Project/integration/output/recognition_quality_2026_10_06/report.json),
[anonymous live summary](H:/CV_Project/integration/output/recognition_quality_2026_10_06/user_live_session.json).
Enrollment self-checks and repeated live observations do not measure independent
classroom accuracy. Cutoff 30 needs representative known/unknown classroom
validation; clearer focus/light and distinct enrollment views remain useful.
No Jetson run occurred. The server was restarted with Camera tolerant selected
and remains available for the user's testing.

## 6. Other test families and concise outcomes

Dataset tests above and the checks below cover different claims. Historical
counts are snapshots, overlap with later suites, and must **not be added** as
independent successful tests. This document was compiled from existing evidence;
creating it did not rerun model, hardware or performance tests.

| Test family / milestone | What was checked | Recorded result and practical meaning | Evidence |
|---|---|---|---|
| Initial SG1 suite and packaging | Real localization, empty/dim/blurred inputs, coordinates, NMS/tiling, schemas, storage/leases/quotas, metrics, IPC, wheel assets | 30 tests passed; real 45-frame demo passed; later suites expanded it | [Initial SG1 verification](sg1_face_detection/docs/verification.md) |
| SG1 detector upgrade | Both real detectors, dynamic head shapes, normalization/stride, refinement budgets and shutdown cleanup | 42 tests passed at upgrade; later 45 included TensorRT-plan tests and broad audit had 48 | [Upgrade](sg1_face_detection/docs/detector_upgrade_2026-10-04.md) |
| SG2 unit/process/math tests | Original crop math, projected pose/alignment, RGB/CHW normalization, score independence, expiry and ownership | 23 tests passed at build; later 25 after blur change; 50/50 controlled decisions correct: ten good accepted, ten each blurred/dark/bright/pixelated rejected | [SG2 verification](sg2_face_quality/docs/verification.md) |
| SG3 unit/model/gallery tests | SQLite lifecycle, centroids, ambiguity/thresholds, profile mismatch, batching/equivalence, metadata, leases, mock blocking, independent wheel/replay and real SG4 handoff | 28 tests passed; actual two-known/four-unknown demo probes behaved correctly, but were too small/correlated to estimate real accuracy | [SG3 verification](sg3_face_recognition/docs/verification.md) |
| SG1→SG2→SG3→SG4 live-lease runs | Ordered boxes/quality, real models, two-second tensor leases, unique student ownership | Known demo 45 frames/90 known observations; street 100 frames/344 inferred unknown; classroom 257 frames/10 unknown; final tensor expiries zero after optimization | [Four-process verification](sg3_face_recognition/docs/verification.md) |
| Native SG4/core/IPC suites | Kalman/assignment, lifecycle, identity revocation/ownership, parsing, malformed messages and IPC | Initial 26 C++ + five process checks; 34 C++ at recovery audit; 36 after covariance change; 44 at the 6 October stability change; 51 with re-entry memory (25 October, separate GCC 13.2 build); Hungarian checked against exhaustive solutions in 100 trials | [Initial SG4](sg4_tracking/docs/verification.md), [audit](integration/deployment_readiness.md) |
| Seeded SG4 crossings/occlusions | 32 seeds, shuffled boxes, jitter/acceleration/timestamps, gaps, unknown/weak/wrong recognition | 7,680 frames; 44,916 scored observations had zero switches/wrong or missed confirmations after warmup; 556 ambiguous observations excluded; ideal signatures, not measured biometrics | [Audit](integration/deployment_readiness.md) |
| SG4 recovery/capacity/fault/load groups | Low-FPS startup, disjoint recovery, reentry, empty input, capacity eviction, 16 malformed-wire mutations, 3,000 frames/30 faces/512-value soak | All 41 groups passed after three original regressions were fixed; soak RSS ≈6.6MiB, no sustained growth beyond allowance | [Final groups](H:/CV_Project/integration/output/audit_2026-10-04/tracking_after/summary.json) |
| Real-model boundary faults | 19 expired/missing/invalid source/tensor/profile/mock/gallery cases | All passed; skipped input remained null, malformed input errored; outputs safely consumed by native SG4 | [Boundary report](H:/CV_Project/integration/output/audit_2026-10-04/boundaries/summary.json) |
| Transport pressure | Brief versus permanently stalled downstream consumer | 180 outputs recovered after brief pause; permanent stall produced explicit bounded timeout, peak SG4 RSS <17MiB | [Transport report](H:/CV_Project/integration/output/audit_2026-10-04/transport/summary.json) |
| Full four-stage audit and final-binary recheck | Six real process runs; all messages replayed through final binary; further live-lease runs | 1,946 frames/25,863 observations acquired and replayed; 345 additional final-process frames passed; unknown scenes did not inherit demo identity | [Final verification](H:/CV_Project/integration/output/audit_2026-10-04/final_verification.json) |
| SG4 dense CPU profiling | 100 warmup +200 measured frames, crowded candidate sets/512-value signatures | Final core mean: 30 faces 0.473ms, 60 faces 1.703ms, 256 faces 26.743ms; excludes models/JSON/IPC and is not Jetson FPS | [Audit](integration/deployment_readiness.md) |
| SG5 policy/persistence/independence | Temporal AND thresholds, inflated upstream counts, lost/pending/weak/unlisted IDs, gaps, fragments, duplicates, restart/rollback/writer races, CSV safety and schema/import isolation | 35 tests passed; SG5 imports no model libraries; 80-frame real SG4 PUSH→SG5 PULL gave 76 eligible observations and Present | [SG5 verification](integration/sg5_verification.md) |
| Independent SG5 mock | 530 frames with solid evidence, fragmented/reentered person, ghost and unseen roster member | Two expected people Present; ghost/unseen Absent; reentry merged into one row with two segments | [SG5 verification](integration/sg5_verification.md) |
| First real five-stage attendance cases | Sustained 180-frame demo, brief 40-frame demo, empty 30-frame source, 60-frame unknown street | All 310 video frames passed; sustained Present with 176 qualifying observations; brief/empty/street Absent | [Five-stage report](H:/CV_Project/integration/output/sg5_validation/report.json) |
| SG5 unknown-track soak | 10,000 frames, bounded in-memory histories, no unknown persistence | 51 cached histories at end; zero persisted unknown segments; ≈361KiB traced heap growth; instrumented mean/p95 5.10/8.92ms | [SG5 verification](integration/sg5_verification.md) |
| Enrollment robustness | Group photo, missing folder, empty/corrupt photos, failed import, model fingerprints | Ambiguous group rejected without changing source; bad files reported; valid reference retained; failed imports preserved active gallery | [SG5/UI verification](integration/sg5_verification.md) |
| Duplicate enrollment photos | Three byte-identical copies imported with real YuNet 960/SG2/MobileFaceNet | One gallery sample, two `duplicate_photo` rejections, reference count one | [Regression test](app/tests/test_enrollment_duplicates.py) |
| UI/HTTP/browser checks | Import/start/stop/error/CSV, named boxes, stage totals, detector choice, diagnostic views, origin/path restrictions and responsive layout | Initial 12 app tests; later 35, currently 36. JSX setup and Windows atomic-file race fixed; final production build/browser console passed | [UI verification](integration/sg5_verification.md), [app guide](app/README.md) |
| Simulated live capture | Newest-frame/drop handling and release through real SG1–SG5 | 30 frames passed; source was simulated, not a physical camera accuracy test | [Live fixture](H:/CV_Project/integration/output/classroom_live_validation/report.json) |
| Detector selection, all five stages | YuNet/SCRFD/960, positive demo, new gallery, brief/empty/unknown scenes | Latest eight cases/820 video frames passed. Same warmed 1080p street frames: detector medians 13.0/27.3/150.5ms for 640/960/SCRFD | [Latest fixed run](H:/CV_Project/integration/output/detector_selection/793d757b69234b79917fcb1d9bd10aa6/report.json) |
| Repeated SCface five-stage controls | Accepted/rejected pose/scale probes replayed to check temporal evidence | 720 frame invocations; expected positive probes marked, rejected probe unmarked; repeated stills are not independent video accuracy data | [Dataset audit](benchmarks/RESULTS.md) |
| Broad public-data regression snapshot | SG1 48 +SG2 25 +SG3 28 +SG4 IPC 5 +SG4 C++ 36 +SG5 35 +app 35 +benchmark 8 | **220** checks passed at that milestone, plus 41 tracking groups; retained as historical evidence | [Snapshot JSON](H:/CV_Project/benchmarks/output/summary.json) |
| Latest focused regression/UI snapshot | App 36 +benchmark 18; scorer/split/path/extraction checks; rendered 960 demo | **54** checks passed; UI 180 frames, named green box, one Present mark, zero console warnings/errors; these overlap earlier suites | [Face audit summary](H:/CV_Project/benchmarks/output/face_audit_summary.json) |
| TensorRT build-plan/model checks | YuNet fixed graph, SCRFD model and dynamic shapes, MobileFaceNet batch-1..8 preparation | Dry runs/model parity checks passed; **no actual TensorRT engine, Jetson inference or thermal/throughput result** | [SG1 TODO](sg1_face_detection/docs/JETSON_DEPLOYMENT_TODO.md), [SG3 TODO](sg3_face_recognition/docs/JETSON_DEPLOYMENT_TODO.md) |

## 7. Resource rights, reproducibility and remaining work

Model-weight rights and code licenses are separate. OpenCV YuNet's packaged
notice is MIT; InsightFace's supplied SCRFD/MobileFaceNet pretrained packs carry
non-commercial research restrictions. Model conversion does not change rights.
See the [upstream notice](https://github.com/deepinsight/insightface/blob/master/python-package/README.md#license)
and local [SCRFD](sg1_face_detection/sg1_face_detection/scrfd.NOTICE)
/ [MobileFaceNet](sg3_face_recognition/sg3_recognition/mobilefacenet.NOTICE)
notices. Eventual use needs suitable rights or permitted replacement weights.

Research photo galleries/embeddings remain separate from the user's student
gallery. Source URLs, archive sizes, SHA-256, model transformations and licenses
are preserved in [earlier sources](H:/CV_Project/benchmarks/data/sources.json),
[face sources](H:/CV_Project/benchmarks/data/face_sources.json),
[Roboflow source](H:/CV_Project/benchmarks/data/roboflow_classroom_source.json)
and [dataset notices](H:/CV_Project/benchmarks/data/NOTICE.md). Reports preserve
settings, raw counts and scope. Benchmark/integration commands are in
[benchmark instructions](benchmarks/README.md) and
[integration instructions](integration/README.md).

Remaining work is recorded here rather than treated as completed:

1. Real labeled enrollment and independent known/unknown classroom captures;
   improve recognition and calibrate thresholds without tuning on test data.
2. Intended 1080p camera position/field of view, all seating regions, face size,
   exposure, motion, occlusion and camera intrinsics; validate SG2 pose/quality.
3. Labeled real face tracks for SG4 switches/fragmentation and classroom identity
   ownership. Pedestrian benchmark gains are supporting evidence only.
4. Target-built SG1/SG3 TensorRT engines and runtime adapters; rebuild SG4 for
   ARM/Linux; verify numerical decisions, full-pipeline FPS/p95, queues, 8GB
   memory, power mode and sustained thermals on Jetson Orin Nano.
5. Service supervision/restart/session rules, bounded storage and operational
   attendance review. Printed/displayed faces and recognition freshness remain
   limitations of the current pipeline.
6. Confirm model/data rights for the intended deployment and replacements.

### Recommended next collection and improvement — 4 October 2026

**Status: proposed; these resources/tests have not yet been obtained or run.**
Start with a practical pilot of 10–15 consenting volunteers, then expand to the
intended class. Collect 5–10 distinct enrollment photos per person (one person
per image, frontal/slight left/right, usual glasses and varied lighting), stored
under student-ID folders with an optional `students.csv`. Reserve separately
captured photos/videos, preferably from another session, for evaluation.

Collect three original 1080p recordings of about 3–5 minutes each: seated
front/middle/back rows; crossings/occlusion/exit/reentry; and changed lighting
with several people absent from the gallery. Keep a manual attendance list and
visible-person/entry/exit notes. Annotate face boxes and persistent person IDs
on a short crossing/occlusion excerpt for SG4. This pilot is an initial diagnostic
sample, not statistical deployment certification. The current app does not save
full source video, so record it separately and retain original files.

Record camera model, actual mode, classroom dimensions, mount position and
distance to the farthest seat. Measure native face sizes before choosing a
different lens, camera position or additional camera: 32px on both axes is only
SG2's rejection boundary, not a recognition-quality guarantee.

The next proposed SG3 experiment is an optional ResNet50 recognizer from the
[official InsightFace model packs](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md),
alongside MobileFaceNet. Verify preprocessing, rebuild the experimental gallery,
compare on fixed development/held-out splits, and measure full-pipeline cost.
Its supplied weights retain non-commercial research restrictions; no accuracy
or Jetson performance improvement has yet been measured. Validate fresh
recognition evidence and identity ownership through SG4/SG5 in the same pilot.
Access to the intended Orin Nano 8GB, camera, power supply and cooling is needed
for eventual target-built engines and sustained runtime tests using compatible
JetPack/TensorRT versions, rather than estimating deployment FPS from Windows.

## 8. Update history and rule for future entries

### SG1–SG5 root-directory relocation — 28 October 2026

**Implementation/layout:** at the user's request, the complete
`sg1_face_detection/`, `sg2_face_quality/`, `sg3_face_recognition/`,
`sg4_tracking/` and `sg5_attendance/` trees were moved from `modules/` directly
into the repository root on `main`; internal source/test/docs/assets structure
was preserved and the now-empty `modules/` directory was removed. Root CMake,
app/integration/benchmark paths, tests, dependency commands, module guides and
current relative documentation links were updated. Historical absolute
`H:/CV_Project/modules/...` evidence, the immutable 7 October upload audit and
the five point-in-time module-only branch layouts remain unchanged.

Moving project folders to the import root initially caused Python to resolve
the outer SG1/SG2/SG5 directories as namespace packages instead of their inner
installed packages. The first relocated SG5 run therefore had two IPC tests
pass and one test-module import error. Root import/entry-point bridges now route
those project directories to their implementation packages; all four editable
installs resolve to the new root paths and `python -m` entry points for SG1, SG2
and SG5 load successfully. SG3's project and import names already differ and did
not need a bridge.

**Executed validation:** CMake 3.31.6 `--fresh` regenerated the standard build
from root `sg4_tracking/`; the ARM64 Release build and CTest **1/1** passed.
Four SG4 Python process checks passed and two optional recorded-artifact cases
were skipped because their generated recordings were not requested. The safe
synthetic SG4 ZeroMQ demo passed **180/180 frames** from the new root wrapper;
mean core and round-trip times were 0.0221 ms and 1.4760 ms on this run, excluding
camera/detection/recognition. After the import bridge fix, all **35 SG5 tests**
passed including native SG4-to-SG5 IPC. App Observation/Legacy config paths,
all requested package imports, editable source URLs, CLI entry points, `pip
check`, Python syntax, non-output relative Markdown links and live old-path scans
passed. The no-camera diagnostic still correctly returned `camera_unavailable`
with zero frames; no new camera, GPU, model-accuracy or biometric test passed.

**Documentation/publication:** current setup is in
[Dependencies.txt](Dependencies.txt), root layout/commands are in
[README.md](README.md), branch differences are in
[the branch guide](docs/GIT_BRANCHES.md), and the privacy-preserving hardware
check remains in [Hardware_testing](Hardware_testing/README.md). The retired
portrait demo is no longer promoted in current SG1 instructions. The complete
source update was published to GitHub `main` in layout commit
`84b76dd00034769b655e693223768f7ee32a9a33`; the push completed successfully and
the remote branch was then hash-verified. Ignored venvs, builds, downloaded
models, generated outputs and private media remain local.

### Jetson ARM64 environment, native build and camera diagnostic — 28 October 2026

**SG1/SG4/SG5 implementation and configuration:** the actual host identifies as
an **NVIDIA Jetson Orin Nano Developer Kit**, ARM64, 15 W mode, Ubuntu 24.04.4,
L4T R39.2 / JetPack 7.2 and kernel `6.8.12-1021-tegra`. CUDA 13.2 and TensorRT
10.16.2.10 packages are installed. The OS Python 3.12.3 did not meet the requested
3.10/3.11 constraint, so uv 0.13.6 installed project-local CPython 3.11.18 and a
fresh `.venv`; CMake 3.31.6 was installed in that venv. All direct pins in the
new [root requirements](requirements.txt) installed as ARM64 wheels, SG1 and SG5
were installed editable, and `pip check` passed. Exact reproduction commands,
resolved tools and limitations are in [Dependencies.txt](Dependencies.txt).

The fresh `build/` was configured from Linux source with GCC/G++ 13.3.0 and two
parallel Release jobs. CMake downloaded the pinned Eigen 3.4.0, nlohmann/json
3.12.0, libzmq 4.3.5 and cppzmq 4.11.0 sources. No Windows build directory or
venv was reused. The platform-safe [root demo](tools/run_demo.py) deliberately
uses synthetic SG4 geometry and avoids SG1's retired portrait fixture. The SG4
demo now reports the actual platform instead of a hardcoded Windows label. The
SG5 native IPC test now selects `attendance_tracker` on Linux rather than always
looking for `attendance_tracker.exe`.

**Models/resources and access:** the pinned MIT-noticed YuNet model and the
non-commercial-research InsightFace SCRFD detector were downloaded from the
public sources already recorded in SG1. SHA-256 values are respectively
`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` and
`bf228ee587ee4ef9aa183801878d9aa72b6549dfaf740372c209afed2ae0db81`.
SCRFD provenance generation now retains source/archive/member, transformation,
size and license fields without rewriting tracked metadata on repeat downloads.

**Executed tests/results on the Jetson:** CTest passed its one native test
executable. The synthetic SG4 ZeroMQ demo passed all **180 frames** with mean
core time 0.0322 ms and mean Python/C++ round trip 1.5559 ms; these synthetic
geometry timings exclude detection, camera and recognition. After the Linux
binary-name fix, all **35 SG5 tests** passed, including real native SG4-to-SG5
IPC; the first run had 34 passes and one skipped native test. One all-black
synthetic frame per real detector executed on CPU: YuNet 31.841 ms and SCRFD
89.065 ms, both with zero faces. These are single cold operational probes, not
throughput or accuracy measurements. Evidence:
[SG4 demo summary](integration/output/jetson_sg4_demo/summary.json),
[saved camera report](Hardware_testing/output/camera_face_detection_report.json),
[camera diagnostic source](Hardware_testing/camera_face_detection.py), and
[hardware instructions](Hardware_testing/README.md).

**Camera/GPU failure and limits:** the bounded camera diagnostic requested 20
frames at 1280×720/30 with YuNet but captured **zero frames**. No `/dev/video*`
node exists. `/dev/media0`, the Argus socket/service and `nvarguscamerasrc` are
present, but the five-buffer no-storage probe reported `NvRmGpuLibOpen failed`,
CUDA status 100, then crashed inside the NVIDIA stack and timed out. `nvidia-smi`
found no device and `trtexec` reported no CUDA-capable device. The pip OpenCV
wheel has V4L2 but no GStreamer support. Three idle `tegrastats` samples showed
about 48°C and 4.8–4.9 W, but this was not a sustained model/camera workload.
No camera frames, TensorRT engine, GPU inference, biometric accuracy, enrollment
or attendance claim passed. Fix GPU device/driver exposure and connect/configure
the intended camera before repeating the privacy-preserving diagnostic.

**Failed attempts and fixes:** sudo package installation was unavailable because
an interactive password is required; missing Python 3.11/venv and CMake were
therefore installed locally. The first bootstrap pip attempt encountered an
unreadable global Cython metadata directory; isolated `python -S` bootstrap fixed
it. The user-specified root demo path was absent; a safe synthetic wrapper was
added rather than running the prohibited SG1 portrait demo. The camera failures
remain unresolved hardware/driver blockers, not silently converted to a pass.

### Class-dataset video GitHub release preparation — 28 October 2026

**SG1–SG5 / resource publication:** at the user's request, the existing local
`resources/Class_dataset/video_CR#28.mp4` is prepared for publication as the
asset of repository release `class-dataset-video-2026-10-28`. The MP4 is
1,681,396,461 bytes and has SHA-256
`f5c1cfca95e1cc6d9f26f05be7a15bc4c7539685c58df0155d4ae0a59464cc97`.
The source, capture conditions, labels, consent status and reuse license were not
supplied in this task, so the upload does not establish permission for reuse or
fitness as a representative labeled dataset. No identities or other biometric
details are recorded here.

**Tools/configuration:** Git **2.43.0**, Git LFS **3.4.1** and GitHub CLI
**2.45.0** for Linux arm64. The initial exact-path LFS pointer passed local
integrity checks, but GitHub rejected its push because the repository owner's
LFS budget was exhausted. The unpublished pointer and tracking exception were
removed while retaining the local MP4 under the repository's general `*.mp4`
ignore rule. A GitHub release asset is used instead. System-wide package
installation was unavailable because `sudo` required an interactive password,
so the Ubuntu tools were extracted under temporary storage.

**Verification/result:** the local file type, size and SHA-256 were checked.
GitHub device authentication succeeded as the repository owner; the release
asset upload and remote size/hash verification are pending. This preparation
ran **zero video frames, models, accuracy tests, camera tests or Jetson tests**.
The video remains a single source file, not a count of unique people or an
accuracy sample.

**Limitations:** the media is a release asset, not a file in Git history or a
fresh checkout. Media duration, codecs, annotations, representativeness,
consent and licensing remain unverified; these must be resolved before the file
is used or redistributed beyond the requested repository upload.

### SG4 optional re-entry memory — 25 October 2026

**SG4 / purpose:** a student absent longer than the maximum track age returned
with no identity evidence. They needed five new supporting votes, which takes
seconds when recognition is sparse. The user requested SG4 work for the mid
evaluation on the `sg4-tracking` branch.

**Implementation/configuration:** expired or evicted established tracks with an
appearance template keep their confirmed identity evidence: the current identity,
or evidence the observation profile released only for staleness. Memory holds one
record per student, bounded by `max_reentry_records` (64) and `reentry_window_ms`.
An unidentified track is compared on its first three frames with a fresh
embedding. It must start after the record's last observation and have cosine
distance ≤ `reentry_appearance_distance` (0.25); records are assigned one-to-one
by Hungarian solve. The record then waits for the track's own reliable
recognition to agree, and any reliable disagreement discards it. On agreement, at
most `min_identity_votes − 1` (4) supporting votes are prepended. The normal
establishment, 80% ratio and unique-ownership rules still apply, track IDs are
not reused, and the v1 wire contract is unchanged. Default
`reentry_window_ms: 0` keeps it off; the new profile
`config/observation_reentry.json` enables it. Source:
[tracker](sg4_tracking/src/tracker.cpp),
[design](sg4_tracking/docs/design.md#re-entry-memory-optional-added-25-october-2026).

**Tools/resources:** Windows 11 second workstation; MSYS2 UCRT64 GCC 13.2.0,
CMake 3.31.6, Ninja, Release static link; Python 3.12.4 venv with NumPy 2.2.6 and
jsonschema 4.25.1. Pinned Eigen/nlohmann/libzmq/cppzmq sources were reused from
the existing local build; nothing new was downloaded. No camera, video, model,
gallery or Jetson was used.

**Tests/results (operational and synthetic, not classroom accuracy):**
- Native suite: 51 passed, 0 failed (44 existing + 7 new).
- SG4 process tests: 4 passed, 2 skipped.
- With memory off: output is identical to the unchanged branch build on 74
  inputs × 2 profiles (63,480 frames, `processing_ms` excluded). On the
  integrated checkout, the seeded audit passed 41/41 groups, including the
  3,000-frame soak, and the stability comparison passed 32 jitter + 32 crossing
  seeds per profile.
- With memory on, the same 32 crossing seeds: zero track-ID changes, wrong or
  missing confirmations.
- [Controlled experiment](sg4_tracking/docs/reentry_experiment.md),
  10 seeds × 180 s at 10 FPS, 120 returns per row, executable `095c21ab…5bf3`.
  Median return latency fell from 500 to 200 ms, 1,600 to 300 ms and 3,200 to
  700 ms at recognition strides 1, 3 and 6, with first-visit latency unchanged.

These counts overlap earlier suites and must not be added to them.

**Failed attempts/fixes:** (1) Matching during a track's first three
*detections* missed late embeddings: a one-seed stride-3 smoke run had a
1,470 ms p90. It now uses the first three fresh-embedding frames. (2) Inheriting
the whole 30-vote buffer kept the S01 look-alike wrongly confirmed for 45
consecutive frames at stride 6, versus 6 frames with memory off. Inheritance was
capped at four votes, giving 30 frames. The remaining increase is a real
limitation: memory speeds up a confident SG3 misrecognition (seed 8,
similarity 0.66–0.72). In this test the 30-frame run stays below SG5's 60-frame
Present rule.

**Limitations:** synthetic random embeddings and a nearest-template recognizer
stand in for MobileFaceNet scores. Seats were stationary, with one look-alike
construction. Not validated on the instructor-provided classroom videos or real
galleries; not measured on Jetson. This GCC 13.2 build is not the benchmarked
w64devkit build. The app does not yet offer the profile. Integration into `main`
is pending a reviewed merge.

### GitHub module upload — 7 October 2026

**SG1–SG5 / source publication:** the user requested upload to
[G1-A1-Automatic-attendance-sys](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys)
and selected module-only branches, with the complete integrated source on `main`.
The existing repository has two commits and an interface-instructions README;
its history is retained and that README is preserved byte-for-byte in
[the original interface document](docs/ORIGINAL_INTERFACE.md).

**Tools/configuration:** Git for Windows **2.53.0.windows.2**, PowerShell and
Python **3.11.9** prepare the upload from the existing Windows workspace. Five
branches are assigned to SG1 detection, SG2 quality, SG3 recognition, SG4 tracking
and SG5 attendance. Each retains only its module code, shared documentation and
Git housekeeping; SG4 also retains the root CMake entry point. The app,
integration and benchmark source remain on `main`. SG6 has no implementation and
no uploaded module branch. See the [branch/checkout guide](docs/GIT_BRANCHES.md).

**Access/resources:** the repository is read through Git HTTPS with the existing
credential manager. No new model, dataset or camera resource is downloaded or
executed. `.gitignore` excludes credentials, private enrollment/attendance data,
embeddings, photos/videos, generated output, downloaded models/datasets,
evaluators, development runtimes and built binaries. Public model-source JSON,
licenses/notices, Markdown reports and the historical SG4 source ZIP remain in
the source upload. Saved raw output/data evidence remains local; its historical
links and point-in-time findings are preserved. Source-document links are made
portable where the target is included.

**Verification/result:** source publication completed. The initial
234-file candidate set is 2,225,771 bytes; the credential-pattern scan found no
matches and no model/database/photo/video/embedding/executable files were
selected. The retained SG4 ZIP was inspected and contains 14 source/config/schema/
test members. A documentation-link check resolved 197 relative document targets
and all 88 absolute local evidence links, with zero missing relative links; the original README is
byte-identical. The first whitespace check reported existing blank lines at EOF
and the original README's trailing spaces. Source whitespace and the verbatim
snapshot are retained; the publication check excludes those historical formatting
conditions. The first module-branch document rewrite did not recognize an
angle-bracket Windows path containing spaces; its link parser was corrected.
Final local branch checks passed for all five branches: 43/27/30/31/14 module
files respectively, zero files from other modules, and identical non-Markdown
module source/test blobs to the integrated snapshot. After adding the audit
links, the classification is 159 included-source targets plus 128 existing local
evidence targets, with zero missing targets. The integrated source contains 235
files including the audit report. An atomic push published `main` and all five
module branches; a subsequent `git ls-remote --heads` check matched all six remote
hashes to their local commits. The initial integrated upload commit is
`5b4e79a`; the existing two-commit remote history remains its ancestor. Exact
initial verified references, file/path/equivalence checks and limitations are in the
[upload audit](docs/GITHUB_UPLOAD_AUDIT_2026-10-07.json). **Zero model/camera/Jetson frames or
accuracy tests were run** for this source publication task.

**Limitations:** a fresh checkout still needs dependency installation, permitted
model downloads, SG4/frontend builds and its own enrollment. Module-only branches
require the `main` checkout for cross-stage tools; they do not update `main`
automatically. Historical accuracy, retired-portrait-fixture restrictions and
pending actual Jetson/classroom validation remain unchanged.

### Live testing handoff — 6 October 2026

**SG1–SG5 app configuration:** saved Webcam input, YuNet and Observation tracker;
cleared the stale demo-video source field and set the label to `Live webcam test`.
Camera index 1, DirectShow and requested 1920×1080 are retained for user testing.
The active gallery is still the existing demo gallery; recognizing actual student
names requires importing the user's labeled photo folder. No demo was enrolled
or executed in this task.

**Tools/result:** the existing PowerShell launcher started the Python HTTP server
in the background at `http://127.0.0.1:8765` and opened the browser. One HTTP
readiness check confirmed health `ready=true`, homepage HTTP 200, and an idle
controller with the saved webcam/YuNet/Observation settings. **Zero camera/model
frames were tested**; this is server readiness, not a new live-camera or accuracy
pass. No additional dataset/download/access change occurred. The earlier camera
open failure remains unresolved pending the user's camera check/live test.
[Saved launch evidence](H:/CV_Project/integration/output/server_launch_2026_10_06/report.json).
The rejected portrait-test preference is persisted in
[AGENTS.md](AGENTS.md); historical reports are retained.

| Date | Entry | Evidence/change |
|---|---|---|
| 2026-10-04 | Initial consolidated record | Compiled SG1–SG5 implementation, tool/model provenance, R01–R12 resources, test families, fixes, unsuccessful experiments and pending deployment work from existing reports. Source/access facts for SCface and InsightFace notices rechecked. No new algorithm/performance run claimed for this documentation task. |
| 2026-10-04 | Next-step advice recorded | Added a proposed volunteer/enrollment/video/ground-truth collection plan, camera-detail measurements and an optional SG3 ResNet50 comparison. These are recommendations, not new downloads, implementation or measured results. |
| 2026-10-06 | SG4 stability alternative and app comparison | Preserved legacy/source/binary snapshot; added Observation tracker, jitter/gap recovery, current-box overlays and identity freshness guard. R13 records final suites, 805-frame recorded proxies, 32 jitter/crossing seeds each, mixed MOT outcomes, 580 real five-stage video frames, 3,000-frame soak and UI verification. Fresh external webcam could not open and remains unverified. |
| 2026-10-06 | Retired portrait demo and started user testing server | Persisted no-future-Amina/Lena-demo-test preference; saved webcam/YuNet/Observation selection, launched localhost app and verified HTTP readiness. Zero camera/model frames tested; real camera and enrollment validation remain pending. [Evidence](H:/CV_Project/integration/output/server_launch_2026_10_06/report.json). |
| 2026-10-06 | Fixed room-camera recognition gating | R14: enrollment valid but all 166 faces blocked by SG2 blur. Added optional camera-tolerant quality (30), kept Standard (80), froze session settings and exposed scores. Paired JPEG matched 0.7426; later user live run yielded 292 known observations and one Present student, without classroom accuracy ground truth. 42 selected app checks/build/desktop-mobile UI passed; fresh 20-frame diagnostic had zero detections. Two supplied files are one distinct photo. Server remains running. |
| 2026-10-07 | Publish GitHub source and five module-only branches | Uploaded 235 integrated source/documentation files on main and five isolated module trees, retaining the original history/interface README. Atomic push succeeded; all six remote hashes matched local refs. Module source/test equivalence and path checks passed; credential-pattern/excluded-artifact scans had zero matches. Corrected angle-bracket link parsing; retained historical whitespace. [Upload audit](docs/GITHUB_UPLOAD_AUDIT_2026-10-07.json); zero new model/camera/Jetson tests. |
| 2026-10-25 | SG4 optional re-entry memory | Opt-in identity evidence for returning faces after a strong appearance match plus one fresh agreeing recognition, capped at four votes; IDs and wire contract unchanged. 51 native + 4 process tests passed (2 skipped); memory-off output identical to the previous build on 63,480 frames; integrated audits passed. Synthetic experiment: median return 1,600→300 ms at stride 3, but S01 look-alike wrong run 6→30 frames at stride 6 (first uncapped attempt 45). No camera/video/model/Jetson frames. [Experiment](sg4_tracking/docs/reentry_experiment.md). |
| 2026-10-28 | App tracker option for SG4 re-entry memory | Merged main into `sg4-tracking` (it was module-only) and added **Observation + re-entry memory** to the app's Face tracker menu (`app/trackers.py` profile `reentry`; the worker checks the profile's algorithm, not its name). 51 native SG4 tests passed; `app.tests.test_app` 22 passed; full app discovery 43 run, 1 known error (retired portrait fixture). Live localhost webcam check: the user's face was recognized only after adding 2 same-camera enrollment photos (3 accepted of 7). Processing ≈1.5 FPS on an i5-8400H CPU, with SG4 ≈0.1 ms per frame. Live leave-and-return (memory on, webcam, one user, ≈2.1 FPS): two returns after >3 s absences. Return 1 (6.0 s away): name back in 1.2 s / 4 frames, versus 2.5 s / 8 frames when the same logged detections and recognitions were replayed with memory off. Return 2 (7.6 s away): 2.7 s / 7 frames in both, so memory did not engage (the logs hold no embeddings, so the appearance distance was not observed). Replays omit embeddings; two returns are a functional check, not accuracy. |
| 2026-10-28 | Prepare class-dataset video release asset | The exact-path LFS object passed local checks but GitHub rejected it because the repository owner's LFS budget was exhausted. Removed the unpublished pointer while retaining the ignored local MP4, then prepared the 1,681,396,461-byte file for release `class-dataset-video-2026-10-28`; SHA-256 `f5c1cfca95e1cc6d9f26f05be7a15bc4c7539685c58df0155d4ae0a59464cc97`. Release upload/verification pending. Source/license/consent and media/test characteristics were not supplied or validated. Zero frames or models were executed. |
| 2026-10-28 | Fresh Jetson ARM64 environment/build/hardware check | On the Orin Nano Developer Kit, created local Python 3.11.18 `.venv`, installed all requested ARM64 pins and CMake 3.31.6, downloaded/verified YuNet and SCRFD, built native Release SG4, passed CTest 1/1, a 180-frame synthetic SG4 IPC demo and all 35 SG5 tests after fixing the Linux tracker name. Real-model CPU blank-frame probes ran once per detector. Camera test captured 0/20 frames; V4L2 had no device and Argus/GPU failed with CUDA status 100. No TensorRT/camera/accuracy pass claimed. [Dependencies](Dependencies.txt); [diagnostic](Hardware_testing/camera_face_detection.py). |
| 2026-10-28 | Move SG1–SG5 from `modules/` to repository root | Preserved all five complete trees, updated live paths/CMake/docs, retained historical absolute evidence and module-only branch snapshots, and added SG1/SG2/SG5 root import bridges after the first SG5 run exposed namespace shadowing. Fresh ARM64 build/CTest 1/1, four SG4 process checks plus two expected artifact skips, 180-frame synthetic demo and final SG5 35/35 passed. Non-output links and stale live-path scan passed; camera remained unavailable with zero frames. Published to GitHub `main` as layout commit `84b76dd00034769b655e693223768f7ee32a9a33`; remote hash verification passed. |
| 2026-11-28 | SG4 post-midterm submission folder | Added `modules/sg4_tracking/midterm/` per the CS-477 post-midterm advisory: `README_mid_evaluation.md` (primary Observation tracker, backup Legacy, optional re-entry memory), `code/` source snapshot, `latency.md`, `demo_link.md` (user's Google Drive video). Snapshot built clean from `code/` (MSYS2 UCRT64 GCC, Ninja, pinned deps fetched): 51/51 C++ tests, Python integration 5 passed/1 skipped (needs `--video` demo), 180-frame ZeroMQ demo passed 8 checks, mean IPC round trip 3.40 ms incl. startup. Fresh i5-8400H CPU core benchmarks (100 warmup): Observation 30 faces mean 0.195/p99 0.335 ms, 60 faces 0.643/0.980 ms, crowded 60/512-dim 200 frames 2.390/3.628 ms; re-entry 30 faces 0.197/0.361 ms; Legacy 30 faces 0.142/0.224 ms. Core only; not Jetson. Raw JSON in `midterm/latency_results/`. Registration numbers and AI-use statement (team wording: AI tools used as typists) filled in 2026-11-28; push and email left to the user. |
| 2026-12-02 | SG4 Lab 11: merge main, root layout, README | Merged `origin/main` into `sg4-tracking` (PR #4 was conflicting after the 28 Oct move to the root layout). Resolved `app/trackers.py` (root config paths, kept the `reentry` profile) and this record (kept both sides); moved `modules/sg4_tracking/midterm/` to `sg4_tracking/midterm/`; re-entry config/docs/tool now under `sg4_tracking/`. Rebuilt on Windows (MSYS2 UCRT64 GCC, Ninja): 51/51 C++ tests, SG4 Python tests passed (1 skipped: needs `run_demo.py --video`), `app.tests.test_app` 22 passed, 180-frame ZeroMQ demo passed 8 checks (default config). Added a Lab 11 summary to `sg4_tracking/README.md` (purpose, V1 I/O, bad-input behaviour, comparison table, test data, run commands, limitations, AI/open-source declaration) and fixed its build paths. Comparison figures are the existing 6 Oct MOT held-out and recorded-webcam results ([report](integration/sg4_stability_2026-10-06.md)) and the 28 Nov i5-8400H core latencies; no new benchmark was run. No classroom-video, labeled-classroom or Jetson SG4 measurement yet. |
| 2026-12-02 | SG4 Lab 11: memory measurement and report section | Measured peak working set of `build/attendance_tracker.exe benchmark` (30 faces, 20,000 frames, polled with PowerShell `PeakWorkingSet64`, i5-8400H, Windows 11 Pro, MSYS2 GCC 13.2): Observation 6.06 MiB (mean 0.194 / p99 0.343 ms), Legacy 6.04 MiB (0.149 / 0.279 ms); with `--appearance-dim 512` 6.49 and 6.45 MiB (0.639 / 0.878 and 0.624 / 0.839 ms). Core benchmark only, not JSON/IPC/models, not Jetson; a single run each. Filled the SG-4 parts of the shared Lab 11 IEEE report (SharePoint) from these figures, the 6 Oct MOT/webcam comparison and the 28 Nov latencies; the V1 example record is from the 180-frame demo with mock SG-3 input and is labeled as such. |

For each future meaningful build or test, update the affected stage/resource/test
row and append an entry below this history. Preserve old results with their
scope; correct mistaken records explicitly. Use this entry format:

```text
Date / stage / purpose:
Implementation or tool/model/config change:
Resource source, version, access/license and local provenance:
Test setup, sample size, split/labels, machine and key settings:
Result, failures and concise before → after comparison:
What we changed/adopted/rejected because of it:
Evidence/report/source-file links:
Remaining limitation or next validation:
```

Do not put passwords, API keys, signed download URLs, student embeddings or
private student records into this document. Record a resource as proposed,
inspected, downloaded, executed, measured, failed, adopted or pending according
to what actually happened. Keep test counts, repeated observations and unique
people distinct; keep CPU/model-only timings separate from full-system/Jetson
timings. Claims based on a tiny or correlated sample must retain that limitation.

### SG5 advisory reproduction — 22 November 2026

Fetched all origin branches and based an isolated review branch on `774709c`.
Preserved Bahram's November 17 midterm files (`e535bca`, `3ef6a1a`, `f99baf4`)
and the original checkout's uncommitted experiments. No production policy or
other subgroup source was changed. Added concrete primary/backup JSON, an
SG5-only pinned dependency file, seven synthetic policy controls, a snapshot
benchmark runner, disclosure, and an advisory/manual-evidence checklist.

Fresh Python 3.12.10 venv with jsonschema 4.26.0 and pyzmq 27.2.0 installed;
`pip check` clean. Production and preserved-snapshot SG5 suites each passed
35/35 (same cases, not 70 independent tests), including native SG4 socket IPC;
new controls passed 7/7. Fresh GNU 14.2.0 Release SG4 build using existing cached
CMake dependency sources passed CTest 1/1 (44 internal cases). Initial sandbox
runs had two ZeroMQ permission failures each; preserved logs and successful
socket-enabled reruns are linked in the report. Both documented CLI mock runs
processed 530 synthetic frames and marked the expected two identities Present.

Five measured 530-frame runs per policy after a discarded warmup measured
primary mean/p95 1.3535/2.0013 ms and backup 1.5385/2.2733 ms per ingest including
SQLite WAL/FULL commit on Windows x64 CPU. These are synthetic per-call timings,
not camera FPS, recognition accuracy, or Jetson results. Raw samples, hashes,
versions, exclusions and desktop-contention limitations are retained.

[Reproduction and attribution](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/sg5_attendance/midterm/README_reproduction.md),
[verification](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/sg5_attendance/midterm/verification_2026-11-22.md), and
[advisory audit](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/sg5_attendance/midterm/advisory_audit.md).
OpenAI Codex generated the follow-up artifacts; the historical Claude disclosure
remains unchanged. Existing SG5 issues #33–#35 were assigned to verified submitter
`bahr4mm`, with current status/blockers documented and issues kept open. Project
V2 access is blocked by missing project scopes; no board field update is claimed.
Demo access/content, full member names, actual evaluation evidence, classroom
calibration/manual comparison/teacher review, and approved email remain pending.
No retired portrait test, real camera/Jetson test, or email submission was run.

Update-history entry: 2026-11-22 — SG5 additive post-midterm advisory audit and
reproduction; preserved submitted work, measured synthetic CPU evidence, recorded
socket sandbox failure/recovery and unresolved human evidence/board blockers.

Follow-up export check caught Windows newline translation in the new benchmark
CSV writer. Fixed with `newline=""`, reran timing, and verified all ten CSVs.
The final values above supersede the preliminary run; original submission files
remain untouched.

## 2 December 2026 - SG2 Lab 11 integration and Orin handoff

Owners: Muhammad Taha and Abdul Rehman. Target clarified as Jetson Orin Nano
8GB, with no SSH or physical board access during this work. SG2 remains CPU.
Prepared root-layout SG2 against inspected main
847d728677a39f207c8a2f44e9d67b8bd53a3f03. Read current SG1 output, SG2 input/output
and SG3 input schemas: adjacent V1 contracts are identical as JSON. Standard
core/defaults remain unchanged; CLI adds opt-in recovery and its profile label.
Recovery retains V1 and applies wider provisional pose limits and bounded
exposure correction. It is a separately evaluated alternative, not calibrated
accuracy or an automatic fallback.

Moved saved-input demo/adapter/check tools under sg2_face_quality/lab11.
Added real-recording profiler with SG3 output validation, scoped latency, Linux
peak process RSS and optional independent human-label scoring. It refuses mock
detector messages. Real-input preparation preserves original pixels and supplied
boxes; it does not constitute SG1 detector execution. Source model: existing
pinned OpenCV YuNet, SHA256
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4.

Windows 11 AMD64, Python 3.12.14, OpenCV 4.12.0, NumPy 2.2.6, two OpenCV threads:
33 checks passed (includes synthetic/mock fault controls, no identification).
Real saved-input comparison: 11 images/43 repeated observations, six photos,
one classroom frame and four correlated controls. Standard accepted 10/43,
mean 54.068ms/p95 148.765ms; Recovery accepted 19/43, mean 55.612ms/p95
232.977ms. Both produced SG3-schema-valid output for all 11 frames, no missing
frames. Latency includes first inference and SG2 load/validate/process/write;
excludes SG1/SG3 and camera waits. Acceptance is not accuracy. No independent
truth or Windows RSS was available. Do not pool these checks with historical
counts or treat repeated observations as unique people.

Git CLI access returned Repository not found; authenticated browser main ZIP
downloads timed out. Used current visible GitHub source/schema contents to
compare baseline and created a feature from main rather than merge historical
modules/ changes. No private images, tensors, face-level predictions or model
weights are uploaded. Aggregate evidence lives in sg2_face_quality/lab11/evidence.
Runbook preserves JetPack OpenCV, explicitly checks Python>=3.10, and records
stack compatibility as pending instead of guessing JetPack/CUDA versions.

Pending: live shared-path/lease validation with SG1 and SG3; Orin latency/RSS;
human-labeled accuracy and three confirmed wrong outputs; each member's own
genuine commits; SG6 integration review/merge. No target GPU/temperature/FPS
or accuracy result is claimed. AI use: ChatGPT/Codex assisted implementation,
migration, documentation and checks. No board verification was performed.

Update history: 2 December 2026 - SG2 root integration, V1 compatibility,
Windows comparison, profiler/runbook and explicit hardware limitations.

### 2 December 2026 - private SG2 enrollment export

At the user's request prepared a Desktop-only SG2-to-SG3/SG6 transfer folder:
60 existing named JPEGs / 20 filename labels, 60 repository HEICs, 31 saved named
human development observations, and 36 combined label identities. No official
student IDs were available; the roster leaves them blank and clearly labels
SG2-Pxxx as internal keys. Whole-photo pixel comparison conservatively matched
59 HEICs to named originals; one remains unresolved. No face identity inference
or name assignment by elimination was used.

Preserved 16 Standard-accepted samples / 15 labels with byte-identical RGB NPY;
44 rejected originals remain explicit. Exported 57 original-photo and 31 named
development diagnostic alignments, using the existing pinned YuNet contextual
landmark retries where necessary. Three original alignments remain unavailable.
Diagnostic alignment is not quality acceptance. Verified all 104 RGB NPY/PNG
pairs and loaded both the 16-sample default and 88-sample review manifests with
the inspected current SG3 manifest loader/normalizer, without recognition model
inference. The enrollment helper keeps review opt-in, replaces duplicate views
of one source, requires official IDs or explicit internal-label mode, and makes
video enrollment overlap explicit.

Copied and SHA256-verified the full original classroom MP4 and exact 15-minute
development clip (2,040,951,281 bytes combined). Frame 754 labels refer to the
clip, not the full recording. The supplied SharePoint URL opened the IEEE report
template rather than another photo collection; no shared document was edited.
No private names/photos/video/manifests were uploaded to GitHub or sent to SG3.
SG3 must approve enrollment samples, use its chosen model/profile to build its
database, and credit reused SG2 experiments. SG6 must copy/run on the physical
Jetson; no board connection, upload, GPU result or database creation is claimed.

Update history: 2 December 2026 - private enrollment/recording export, real file
checks, unresolved ID/photo alignment limits and separate SG3/SG6 responsibilities.


### SG5 navigation correction — 2 December 2026

Documentation-only follow-up: confirmed `main` is the repository default, with
SG5 at `sg5_attendance/`; preserved `sg5-attendance` has
`modules/sg5_attendance/`. Normalized comparison found all 14 original files on
main (11 identical blobs; README/test-path/platform updates account for the
remaining three). PR #49 remains incorporated. No implementation port is needed.
Current SG5 entry links now explicitly target main; the branch guide distinguishes
the valid historical URL and explains GitHub's path-preserving branch-selector
404. Corrected only the two broken app/integration hyperlinks in Bahram's
midterm evaluation README; evaluation text and code snapshot remain intact.
OpenAI Codex assisted this documentation fix. No algorithm/dependency changes,
new performance claims, tests or hardware runs; link targets and Git diffs are
checked for this documentation-only task. Historical branch/history are untouched.

Update-history entry: 2026-12-02 — SG5 canonical main navigation and two midterm
relative-link corrections; preserved PR #49 and the original branch.

Verification result: all 10 distinct added/updated GitHub URL targets resolved
through the authenticated GitHub Contents API (files/directories on the stated
branches). Git diff whitespace check passed; changed files are Markdown only.


### SG5 navigation completion and regression - 2 December 2026

Merged reviewed PR #50 (12d0a1c), fetched main, and verified the actual module
and nested implementation directories in the authenticated Chrome session.
Found the obsolete URL in an existing browser tab and replaced it; no occurrence
was found across fetched branch contents, 51 issue/PR bodies or four comments.
The Projects UI showed no linked projects. Root README navigation now opens the
main module directory directly; the live SG5 verification report labels its
unpublished JSON as local-only. No implementation or historical branch changes.
Current SG5 regression passed 35/35 with native sockets and 7/7 policy controls.
[Audit and logs](sg5_attendance/docs/navigation-2026-12-02/README.md) distinguish
observed browser state from inferred cause. OpenAI Codex-assisted documentation.

Update-history entry: 2026-12-02 - completed SG5 navigation merge, authenticated
browser verification, stale-tab correction, link audit and regression rerun.


### SG5 empty-enrollment startup and launcher recovery - 2 December 2026

Started Attendance Studio on the Linux ARM64 workspace without restoring or
executing the retired Amina/Lena-equivalent portrait fixture. The original
PowerShell launcher could not execute because `pwsh` is unavailable on this
host. Its documented Python entry point then exposed two fresh-checkout issues:
the frontend bundle was absent, and controller startup still unconditionally
called the retired portrait preparation when no active gallery existed.

Downloaded the official Node **24.18.0** Linux ARM64 archive into the local
`.tools` runtime and verified SHA-256
`58c9520501f6ae2b52d5b210444e24b9d0c029a58c5011b797bc1fe7105886f6`
against Node's public `SHASUMS256.txt`. Restored the React 19.1.1 / React DOM
19.1.1 / Vite 6.4.3 lockfile dependencies. The first `npm ci` failed because
the esbuild lifecycle shell could not find the project-local `node`; the fixed
path used `npm ci --ignore-scripts` and invoked Vite directly with the verified
binary. The production build passed with 38 transformed modules. npm reported
one high-severity dependency advisory; no forced dependency rewrite was made.

SG5 now starts idle with zero enrolled students, does not create or offer the
portrait demo, defaults to Webcam, disables Start until enrollment, and rejects
API session starts until a labeled student-photo folder has been imported.
Focused `app.tests.test_app` passed **23/23**, including the new empty-install
case. Local readiness returned `ready=true`; the homepage returned HTTP 200 and
the controller reported idle, zero enrolled students. The server remains at
`http://127.0.0.1:8765`. **No camera, video, detector, recognition, tracker or
attendance frames ran; this is an operational startup pass, not accuracy or
Jetson camera/GPU validation.** No biometric data was created or recorded.
[Saved report](integration/output/server_launch_2026_12_02/report.json).

Update-history entry: 2026-12-02 - SG5 fresh-checkout frontend restore, retired
portrait startup dependency removed, 23 focused checks and localhost readiness.


### ZED Mini detection, dependencies and calibration blocker — 2 December 2026

**SG1 camera input / SG2 calibration prerequisite, actual Jetson:** Orin Nano,
Ubuntu 24.04.4 ARM64, JetPack 7.2/L4T 39.2, CUDA 13.2. Existing ZED SDK
5.4.1 and ZED Calibration/Explorer tools inspected; no SDK replacement performed.
USB detected `2b03:f681` ZED-M HID only at 12M, with no video interface or
`/dev/video*`; `uvcvideo` is loaded. Final USB tree places HID behind the Realtek
hub. `nvidia-smi` now enumerates Orin, unlike the October snapshot; this is not
a CUDA inference or performance test.

**Dependencies/source/access:** installed official public ARM64 CPython 3.11
[pyzed 5.4 wheel](https://download.stereolabs.com/zedsdk/5.4/whl/linux_aarch64/pyzed-5.4-cp311-cp311-linux_aarch64.whl)
and PyPI Cython 3.3.2 in the project `.venv`, preserving NumPy 2.2.6. Vendor
SDK/API remain subject to Stereolabs terms; no dataset or biometric data used.
Import reports runtime 5.4.1; `pip check` passed. System packages were not
installed: `sudo -n true` requires an interactive password.

**Executed scope/results/failures:** one SDK HD720/30 open attempt, depth NONE,
self-calibration enabled, five-second open timeout. Enumeration returned one
device but open returned `CAMERA STREAM FAILED TO START`; **zero captured frames**
and zero accuracy tests. Calibration settings directory remains empty. One
25-second bounded vendor CLI diagnostic timed out and left an empty report;
the empty file was removed, and no diagnostic pass is claimed.

**Documentation-guided next step:** the manufacturer's
[Mini USB orientation instructions](https://support.stereolabs.com/articles/4067397457-why-is-my-zed-mini-not-detected-usb-type-c-orientation)
match partial HID-only detection: flip the camera-side USB-C plug 180 degrees,
use its original USB 3 cable, connect directly without a hub, and check for
5000M video enumeration. This is a suspected physical cause, not a confirmed
fix. [Factory/self-calibration documentation](https://docs.stereolabs.com/docs/development/zed-sdk/modules/camera/camera-calibration/)
requires successful camera opening; calibration and attendance integration remain
pending physical reconnection and a real video test. No factory calibration was
overwritten and no retired portrait fixture was used.

**Evidence:** [hardware/dependency report](Hardware_testing/reports/zed_mini_2026-12-02.json),
[reproduction commands](Dependencies.txt), [camera instructions](Hardware_testing/README.md).

Update-history entry: 2026-12-02 — ZED Mini partial USB detection confirmed;
matching Python dependencies installed and import/pip checks passed; one live
SDK opening failed, vendor diagnostic timed out, calibration blocked by missing
video interface. Physical cable/orientation correction remains pending.

Documentation verification: saved JSON parses and new relative evidence links exist.
`git diff --check` could not run because Git object
`09c0df4c6b149eddbfd4650ae336722379106637` is empty; repository repair was not attempted.


### ZED Mini USB recovery and factory calibration — 2 December 2026

**SG1 camera input / SG2 calibration resource, actual Orin Nano:** after the
user's follow-up, USB now enumerates `2b03:f682` ZED-M video at **5000M** with
`uvcvideo`, alongside HID; `/dev/video0` and `/dev/video1` exist. It remains
behind the Realtek hub in the observed tree. The precise physical action was
not reported, so cable rotation alone is not established as the cause.

**Failure and fix:** first SDK opening after reconnection detected HD720 video
but failed `CALIBRATION FILE NOT AVAILABLE`: the SDK downloader failed and
EEPROM fallback contained invalid/empty calibration. Downloaded the unit's
factory file directly by HTTPS from [Stereolabs calibration service](https://calib.stereolabs.com/),
validated both HD focal lengths and installed it in `/usr/local/zed/settings/`
without overwriting an existing file. SHA-256:
`f804237df29dfae7a326e6ebc6be61ac2dedfe20a79aed0187faa249a4348b4a`.
This is manufacturer factory calibration, not a newly fitted checkerboard
calibration. No new packages, models or datasets were installed in this follow-up.

**Executed validation:** ZED SDK 5.4.1 / pyzed 5.4, camera firmware 1523,
HD720 (1280×720 per eye), configured 30 FPS, depth NONE, automatic
self-calibration enabled. Second SDK opening returned SUCCESS and **60/60 live
frame grabs succeeded**, with zero grab errors. Reported rectified intrinsics
are finite, and baseline is approximately 62.942 mm. No images or biometric
outputs saved. The configured 30 FPS is not a measured throughput result;
60 frames are not 60 distinct people. No depth accuracy, checkerboard residual,
recognition, SG2 intrinsics wiring or end-to-end attendance validation occurred.
SDK opening with self-calibration enabled is an operational calibration check,
not independent proof of geometric accuracy.

**Evidence:** [connected camera report](Hardware_testing/reports/zed_mini_connected_2026-12-02.json).
The earlier failed connection and missing-calibration results remain preserved.

Update-history entry: 2026-12-02 — ZED Mini video recovered at USB 3 speed;
SDK factory download failed, direct HTTPS download and validation fixed it;
SDK open succeeded with self-calibration enabled, 60/60 real frame grabs passed,
zero stored images. Classroom/geometry/depth accuracy remains unmeasured.


### GitHub sync recovery and SG5 regression — 2 December 2026

Git 2.43.0 sync initially failed because its GitHub credential helper referenced
a missing temporary executable and 19 loose objects were empty. After GitHub
CLI authentication, `gh auth setup-git` restored access. Eight blobs were
recovered only after their contents matched their original Git hashes; 11 empty
objects and three broken internal checkpoint references were quarantined in an
external local backup alongside the index, refs and changed working files.
A full refetch was stopped in favor of a successful normal fetch after repair.
All 1,233 objects reachable from retained refs were available before the new
commit. Unreachable historical checkpoint damage remains; a clean full fsck
is not claimed. Remote main contained three newer dataset commits, inspected
as Git changes only; no dataset/model accuracy test was performed.

SG5 pre-sync checks: `.venv/bin/python -m unittest app.tests.test_app` passed
23/23 using mocks and temporary placeholder files, and Node 24.18.0 / Vite
6.4.3 production build passed with 38 modules. These repeat the earlier focused
checks and must not be added as independent milestone coverage. Both saved
SG1/SG2 hardware JSON reports parsed, and staged whitespace validation passed.
No new hardware, camera, GPU inference, portrait fixture or accuracy run occurred.
No model or application dependency version was changed for sync.
The first push was blocked by an existing Git LFS hook with no `git-lfs`
executable. Restored Git LFS 3.4.1 (Ubuntu ARM64 package
`3.4.1-1ubuntu0.4`, [Ubuntu source](https://ports.ubuntu.com/ubuntu-ports/))
under the user-local tools directory without sudo, retaining the LFS hooks.

Evidence: [sync validation report](integration/github_sync_2026-12-02.json),
[focused test code](app/tests/test_app.py), and the hardware reports linked above.
Update-history entry: 2026-12-02 — restored GitHub credentials, recovered working
Git history access, preserved damaged checkpoints externally, and verified SG5
regression/build before synchronizing the pending app and hardware documentation.

### SG2 model download — 2 December 2026

Ran `.venv/bin/python -m sg2_face_quality download-model` successfully (exit 0).
The SG2 YuNet March 2023 landmark asset is available at
`sg2_face_quality/assets/face_landmarks_yunet_2023mar.onnx`; SHA-256 verified as
`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
Source: public OpenCV Zoo asset pinned to commit
`f12e12798e8314f7c074a6656816c048dcc95b7a`, using the URL and integrity check in
[the SG2 downloader](sg2_face_quality/sg2_face_quality/model.py).
Scope: one model file downloaded/verified; zero inference or camera frames.
No failures occurred in this command; accuracy and hardware inference were not tested.

Update-history entry: 2026-12-02 — completed the requested SG2 model download
and verified the pinned asset checksum.

### SG1–SG5 dependency completion — 2 December 2026

Installed the combined root requirements, SG4 build tools, benchmark extras,
SG1 Jetson/export extras and editable SG1/SG2/SG3/SG5 modules in the existing
Linux ARM64 Python 3.11.18 `.venv`. Retained root pyzmq 27.2.0/jsonschema 4.26.0
instead of older standalone requirement pins; both satisfy module metadata.
PyPI timeouts/interrupted metadata recovered through pip retries and resume.
Added Ninja 1.11.1.4, SciPy 1.15.3, pycocotools 2.0.11, tabulate 0.9.0,
psutil 7.2.2, cuda-python/bindings 13.5.0, cuda-core 1.2.2, cuda-pathfinder
1.9.1. Final pip compatibility check and core/benchmark/CUDA imports passed.

All SG1 detector and SG2 model download commands passed. Downloaded/prepared SG3
MobileFaceNet from the public InsightFace v0.7 buffalo_sc archive using the
existing pinned downloader; prepared SHA-256
`99f07803db1a1467b78a544edd7e4667d0a842cfa36a87a2f8dac8e7cc256363`
verified and CPU OnnxEmbedder loading passed. The pretrained InsightFace assets
retain their non-commercial-research restriction. SG5 needs no neural model.

SG4 CMake Release configure/build passed using its pinned native dependencies;
CTest **1/1** passed. SG5 unit discovery passed **35/35**. Frontend `npm ci` and
Vite 6.4.3 build passed (38 modules, Node 24.18.0). npm warned about esbuild
script approval; the build still succeeded. Native optional libbsd/AsciiDoc
warnings did not block building. Existing pyzed import reports SDK 5.4.1.

Remaining optional GPU limitation: installed TensorRT 10.16.2.10 bindings target
system Python 3.12, not the project's Python 3.11. Compatible bindings and a
target engine remain necessary. CUDA imports alone do not establish GPU runtime
compatibility. Zero camera or face-model inference frames ran; these setup
checks do not measure accuracy or throughput. Historical test counts remain
separate. [Setup evidence](integration/dependency_setup_2026-12-02.json) and
[reproduction commands](Dependencies.txt).

Update-history entry: 2026-12-02 — SG1–SG5 dependencies and models available,
native/frontend builds and focused operational checks passed; documented the
remaining optional TensorRT Python ABI mismatch.

### SG4 real-recording replay and classroom continuity — 11 December 2026

**Request:** SG-5 asked SG-4 for a tracker replay from a real recording (not mock
classroom/upstream data), the matching video or verified presence notes, and the
track-ID→student mapping with recording date, frame count, gaps and occlusions.

**Tools added:** [`integration/sg4_real_replay.py`](integration/sg4_real_replay.py)
captures real SG1→SG2→SG3 output from a video (FFmpeg decode honouring the MP4 edit
list) into the exact SG-4 v1 input stream in checkpointed chunks; per-frame
embeddings stay in a private folder. [`integration/sg4_handoff.py`](integration/sg4_handoff.py)
replays SG-4 and writes the tracks JSONL, track map, gap/occlusion summary, SG-5
replay, blank ground-truth sheet, manifest and annotated review video.
[`sg4_tracking/tools/replay_report.py`](sg4_tracking/tools/replay_report.py)
summarizes any SG-4 output replay. Both integration scripts work with the root
layout and the earlier `modules/` layout; without an app classroom profile they
apply the recorded classroom quality/recognition settings (R17, 22 Oct 2026).

**Run:** CR #28 busy excerpt `CR28_busy_15min_29m06s_to_44m06s.mp4`, Thursday 8 Oct
2026; burned-in camera clock 12:24:07–12:39:06 PM. YuNet 640, classroom quality,
MobileFaceNet with the 20-student revision-3 gallery, every second frame:
11,250 frames, about 3 FPS upstream on a 2-vCPU Linux cloud workspace (no Windows
or Jetson timing implied). No identity/box ground truth.

**SG4 changes (opt-in, `sg4_tracking/config/classroom.json`):** `unknown_vote_weight`
0.1, same-place appearance waiver (`appearance_veto_overlap` 0.5) and stationary
retention (`max_lost_stationary_ms` 8000). Always on: per-component assignment
(same optimum), cheap gates before the Mahalanobis solve, elapsed time measured at
the current frame. Against `main`'s tracker on identical input: established tracks
2,201 → 1,110, identity changes 0 → 0, identity segments 69 → 128 (12 students),
and with re-entry 132 segments. 64 C++ cases pass. Details:
[SG4 verification](sg4_tracking/docs/verification.md).

**Limits:** identities are system proposals; SG-5 Present over this clip is a
policy output, not verified attendance (five students). Recognition of small
faces, not tracking, limits attendance. Verified presence notes still need a
person to review the video. App session profiles are unchanged on `main`. The
handoff output itself is local and Git-ignored (student video and names).

Update-history entry: 2026-12-11 — SG4 real-recording replay/handoff tools and
opt-in classroom continuity settings; 64 C++ cases; established tracks halved on
the real CR28 excerpt with no identity changes.

### 2026-12-13 — SG1–SG3 CR-28 enrollment diagnostic

Private local classroom MP4 (2254×1502, 30 fps), gallery and enrollment photos.
Windows CPU, Python 3.13.14, OpenCV 5.0.0, ONNX Runtime 1.30.0. Used
[pinned YuNet](sg2_face_quality/sg2_face_quality/model.py) for detection
(default DetectorConfig) and standard landmarks, [MobileFaceNet W600K](sg3_face_recognition/assets/mobilefacenet_w600k.source.json)
(local research-only weights) with [SG3 process](sg3_face_recognition/sg3_recognition/cli.py).
25 rounded evenly spaced indices 0–1140, intentional gaps. 800 observations,
708 quality skips (477 too small), 92 scored, all below 0.65. Top-1
min/median/max 0.002944/0.124028/0.431742, median gap 0.011129, only
one gap >=0.08. [Local scores](sg3_face_recognition/output/cr28_diag_dec13/scores.csv)
are ignored and omit identities. No unique-person or accuracy claims.

SQLite integrity and model profile passed. All 57 source hashes and re-embeddings
agreed (cosine >=0.9999999), but all arrays reproduced by whole-photo RGB
resize, bypassing [alignment](sg2_face_quality/sg2_face_quality/geometry.py).
Video tensor comparison against SG3 RGB normalization had zero max difference.
54 singleton IDs plus a three-sample nonstudent centroid, never top two.
Same 92 probes reused in memory. Original exceeded SG1 64 MiB limit, retried
at <=1500 px long side. Excluded three nonstudent samples, two multi-detection
photos and 19 alignment failures. 33 aligned references grouped by filename
pose suffix into 18 provisional centroids gave median/max 0.161075/0.546179,
zero passes. No gallery changes. Verify labels, rebuild with quality-accepted
aligned photos and validate held-out camera probes before calibration.

Update-history entry: 2026-12-13 — Recorded SG1–SG3 CR-28 baseline and
in-memory enrollment comparison. RTSP deferred. No Jetson or SG4–SG5 run.

### 2026-12-13 — SG1–SG3 aligned enrollment and CR-28 profile comparison

[Enrollment tool](sg3_face_recognition/tools/prepare_classroom_enrollment.py)
used the same local private inputs, Windows CPU venv and pinned models as above.
YuNet at 0.6 after proportional resizing to <=1500 px, SG2 five-point alignment
(12 px RMS cap), SG3 enroll with l2_normalized_centroid_v1. Of 57 photos,
3 excluded, 2 multi-face flagged and 19 side views failed alignment (10 left,
9 right, estimated absolute yaw 64.48–82.74°, RMS 12.11–15.64 px).
All 18 fronts passed. Verified 33 distinct samples, every 112×112 RGB uint8
crop and source hash, SQLite integrity, suffix parsing and overwrite refusal.
Only geometric alignment was required for enrollment, not full video quality gates.
[Local photo log](sg3_face_recognition/output/aligned_enrollment/photos.jsonl)
and gallery are ignored. Identity assignments follow filenames, pending verification.

SG3 process replayed the same 25 spaced frames per condition with standard SG2
or [classroom-recovery-v1](sg2_face_quality/sg2_face_quality/recovery.py).
Local ignored CSV links give raw scores and skips. Replays overlap.

| YuNet width / SG2 | Detected | Scored | Median top-1 / top-2 / gap | Max top-1 | Review hits 0.45/0.20 |
|---|---:|---:|---|---:|---:|
| [1280 standard](sg3_face_recognition/output/aligned_enrollment/standard.csv) | 800 | 92 | .1611 / .1331 / .0293 | .5462 | 6 |
| [1280 recovery](sg3_face_recognition/output/aligned_enrollment/recovery.csv) | 800 | 173 | .1584 / .1263 / .0261 | .5462 | 10 |
| [2254 standard](sg3_face_recognition/output/aligned_enrollment/native_standard.csv) | 777 | 95 | .1736 / .1258 / .0449 | .5307 | 5 |
| [2254 recovery](sg3_face_recognition/output/aligned_enrollment/native_recovery.csv) | 777 | 158 | .1600 / .1181 / .0337 | .5548 | 6 |

Zero matches at 0.65/0.08. Temporary review policy returned only one candidate
ID across conditions. Stricter 0.50/0.30 subset retained 3/5/3/4 observations
respectively. No labeled known/unknown probes for calibration or accuracy.
No policy changes, attendance writes, Jetson or live tests.

Update-history entry: 2026-12-13 — Built separate aligned classroom gallery,
verified all FRONT templates, compared four CR-28 profiles and recorded
review-only threshold results. Original gallery preserved.

### 2026-12-13 — SG1–SG4 CR-28 small faces and continuous tracking

Same private video, aligned 18-ID gallery, Windows CPU venv and pinned YuNet
and MobileFaceNet models as above. SG1 width 1280, classroom-recovery-v1,
SG3 0.45 similarity and 0.20 margin. Same 25 spaced frames per run.
Local ignored evidence gives shorter bounding-box side, scores and reasons.

| SG2 minimum and SG1 tiles | Detections | Too small | Scored | Matches | Candidate IDs |
|---|---:|---:|---:|---:|---:|
| [32 px](sg3_face_recognition/output/cr28_small/size32_tile0.csv) | 800 | 477 | 173 | 10 | 1 |
| [24 px](sg3_face_recognition/output/cr28_small/size24_tile0.csv) | 800 | 54 | 339 | 15 | 2 |
| [20 px](sg3_face_recognition/output/cr28_small/size20_tile0.csv) | 800 | 0 | 350 | 15 | 2 |
| [20 px, 960 tiles with 20% overlap](sg3_face_recognition/output/cr28_small/size20_tile960.csv) | 859 | 6 | 376 | 16 | 2 |

24 px yielded five additional candidates for one extra ID. Of 54 untiled
detections at 20–<24 px, only 11 scored, maximum 0.2849. SCRFD refinement
inspected only. SG2 also uses minimum size when calculating quality.

[Continuous scores](sg3_face_recognition/output/cr28_small/segment.csv)
cover frames 100–349 inclusive (250 sequential, chosen to include repeat
candidates), untiled 24 px recovery at SG3 0.50/0.25. 8,023 observations,
3,911 skipped, 3,954 below threshold and 158 matches split 133/25 across
two IDs. Peak 0.564766. Avoided adjacent mock build. Compiled repository
[C++ replay](sg4_tracking/src/main.cpp) without IPC using checksum-verified
[w64devkit 2.4.0](sg4_tracking/scripts/build_windows.ps1) and
[pinned Eigen 3.4.0 and JSON 3.12.0](sg4_tracking/CMakeLists.txt).
[SG4 replay results](sg3_face_recognition/output/cr28_small/tracks.json)
show 90 observation and 115 legacy track IDs. Default 0.65 vote floor blocked
all identity votes. Temporary 0.50 floor yielded one resolved track in each
replay, confirmed in 76 frame outputs including any predictions. Same input,
not additive. No verified identity labels, accuracy estimate, attendance writes,
production changes or Jetson run.

Update-history entry: 2026-12-13 — Compared small-face thresholds and tiling,
then verified SG4 vote-floor effects on the same continuous SG3 outputs.

### 2026-12-13 — SG1–SG5 CR-28 full diagnostic and classroom_live_v1

[Optional profile](sg3_face_recognition/configs/classroom_live_v1.json) and
[stage exporter](sg3_face_recognition/tools/export_classroom_profile.py)
use workspace-relative gallery and tracker paths. Verified SG1 arguments,
SG2/3 process and serve parsing, SG4 native config loading and refusal to
overwrite an export. The preset does not provide DVR transport.

Private local CR-28 clip and aligned 18-ID gallery, Windows CPU Python 3.13.14,
OpenCV 5.0.0 [YuNet](sg2_face_quality/sg2_face_quality/model.py) 1280 untiled,
classroom-recovery-v1 24×24 minimum, ONNX Runtime 1.30.0
[MobileFaceNet W600K](sg3_face_recognition/assets/mobilefacenet_w600k.source.json)
(research-only) 0.50/0.25, same native C++ Observation replay build as above
with vote floor 0.50, stock [SG5 policy](sg5_attendance/sg5_attendance/engine.py).
SG1–3 processed frame ranges in parallel, then one ordered SG4 replay and
one isolated SG5 session using the gallery as roster. Verified all 1,141 frame
IDs and timestamps (0–1140), zero gaps, 18 roster rows and SQLite integrity.

[Local summary](sg3_face_recognition/output/cr28_full_run/summary.json)
records 38,533 detections, 22,139 skipped, 16,114 unknown and 280 candidate
observations across two IDs. Of 236 track IDs one was identity-confirmed for
170 outputs including one prediction. [SG5 export](sg3_face_recognition/output/cr28_full_run/attendance.csv)
has zero Present. Longest qualifying streak 63 frames / 2,067 ms cleared 60
frames but missed the 3,000 ms duration. Absent is an engine label only.

[Segment votes](sg3_face_recognition/output/cr28_full_run/segment_votes.csv)
and [full votes](sg3_face_recognition/output/cr28_full_run/full_votes.csv)
come from an ignored diagnostic C++ copy, checked against original replay
outputs excluding timing. The second candidate stayed on one track per replay.
All 25 segment matches passed quality. Best weighted share after count and
weight gates was 30.07% (36.74% across the full video), below 80%. No change
to default gates. Local diagnostic outputs contain private data and stay ignored.
Replays overlap. No ground-truth validation, production attendance writes,
Jetson, DVR or live test.

Update-history entry: 2026-12-13 — Verified full SG1–SG5 classroom replay,
isolated track vote and attendance streak failures, added opt-in preset export.

### 2026-12-13 — Standalone SG3 cross-pose verification

[Proof script](sg3_face_recognition/tools/generate_sg3_proof.py) used private
aligned enrollment files, read-only SQLite and the local research-only
[MobileFaceNet W600K](sg3_face_recognition/assets/mobilefacenet_w600k.source.json)
on Windows CPU (Python 3.13.14, ONNX Runtime 1.30.0, OpenCV 5.0.0, Pillow).
Used classroom_live_v1 similarity 0.50 and margin 0.25. Source hashes verified,
33 distinct RGB crops re-embedded. All 33 self checks passed across 18 IDs.
Seven singleton IDs lacked independent poses. Recomputing the affected centroid
without each probe gave correct rank one for 26/26 folds across 11 IDs.
16/26 accepted correctly, nine below threshold, one ambiguous, zero wrong ID
acceptances. Removing the entire probe identity yielded UNKNOWN on 33/33
controls. These overlapping, filename-labeled photos do not establish field
accuracy or independent false acceptance rates.

[Local results](sg3_face_recognition/output/sg3_proof/verification.csv),
[summary](sg3_face_recognition/output/sg3_proof/summary.json) and
[private montage](sg3_face_recognition/output/sg3_proof/sg3_proof_matches.png)
are ignored. Re-decoded selected CR-28 frame 142 with SG1 YuNet 1280 and
SG2 recovery 24 px. 31 detections, 15 scored, two predictions without truth
labels. Checked PNG and CSV and tested annotated capture and V1 stdout/file
equality with the same recorded frame via a mocked camera adapter and real
inference. No physical webcam, SG4, SG5, RTSP or hardware deployment test.

Update-history entry: 2026-12-13 — Added standalone SG3 proof script,
cross-pose and exclusion checks, private comparison grid and opt-in capture.

### 2026-12-13 — SG2/SG3 webcam proof warm-up and retries

The user reported a skipped first webcam detection (null identity and zero
quality). V1 alone did not identify the rejection reason. The [proof tool](sg3_face_recognition/tools/generate_sg3_proof.py)
now discards 20 reads and checks up to 30 more, stopping at the first SG2
accepted positive-quality crop. Rejections and per-face top-three cosine
scores with adjacent margins go to stderr, leaving stdout as one V1 record.
Same CPU venv, models and classroom policy as above. Two mock camera sequences
tested with real SG2/SG3 code. A forced dark ROI and no-face frame were skipped
before real CR-28 frame 142 at capture index 22. Validated V1 stdout/file
equality and three scores per embedded face. Exhaustion after 50 reads emitted
no V1, invoked no embedding and released the camera. No physical webcam test.
[Offline rerun](sg3_face_recognition/output/sg3_proof/summary.json) reproduced
33/33 self, 26/26 held-out rank one, 16/26 accepted and 33/33 exclusions.
Same samples as above, no new independent accuracy evidence.

Update-history entry: 2026-12-13 — Added bounded webcam retries and score
diagnostics, checked both exit paths and refreshed the [per-pose table](sg3_face_recognition/output/sg3_proof/verification.csv).

### 2026-12-13 — SG2/SG3 webcam blur fallback

User webcam run rejected 30/30 post-warm-up frames for blur, some also
underexposed. [Proof script](sg3_face_recognition/tools/generate_sg3_proof.py)
already used classroom-recovery-v1, which inherits a blur variance minimum
of 80. Webcam only now uses 30 from the [camera-tolerant settings](app/quality_profiles.py).
If no face passes, retain the highest face ROI Laplacian variance among blur
rejections, warn and attempt five-point alignment and local inference only.
Preserve original quality and SG3 0.50/0.25. Invalid alignment still stops.

Same Windows CPU venv and pinned models as above. Three mocked camera
sequences with real SG2/SG3 code passed. No face for 30 attempts yielded no
record. A dark ROI and empty frame followed by recorded CR-28 frame 142
produced a normal record at index 22. For 30 blurred attempts using two
softness levels from one classroom crop, real YuNet selected index 37
(7.05 vs 4.69), one embedding call, top three, PNG and validated V1 matching
stdout. Temporary outputs only. No live retest or accuracy claim.

Update-history entry: 2026-12-13 — Added diagnostic-only webcam sharpest-frame
retry and verified normal, blur and empty capture paths.

### 2026-12-13 — SG3 live webcam verification and regression tests

The user reported two successful live captures of one enrolled person using
the [SG3 webcam proof tool](sg3_face_recognition/tools/generate_sg3_proof.py),
the private aligned gallery and local [MobileFaceNet W600K](sg3_face_recognition/assets/mobilefacenet_w600k.source.json)
weights (research-only). Both cleared the [classroom preset](sg3_face_recognition/configs/classroom_live_v1.json)
minimum cosine of 0.50 and top-two margin of 0.25.

| Webcam pose | Cosine similarity | Margin | SG3 decision |
|---|---:|---:|---|
| Frontal | 0.618 | 0.437 | Matched |
| Side-turned | 0.522 | 0.372 | Matched |

These user-operated results follow the earlier blur rejection and webcam
recovery changes. Whether either used the blur fallback was not reported.
Two poses of one person establish an operational check only. No independent
camera rerun, classroom accuracy estimate or deployment claim.

Windows CPU regression with the supplied Python 3.13.14 venv and workspace
package first on PYTHONPATH. Copied the checksum-verified prepared ONNX model
to the ignored SG3 assets path for the real-model test. Ran
`python -B -m pytest sg3_face_recognition/tests -q -rs -p no:cacheprovider`.
[Recognition tests](sg3_face_recognition/tests/test_recognition.py) and
[IPC tests](sg3_face_recognition/tests/test_ipc.py) yielded 27 passed,
1 skipped, 0 failed in 3.26 s. The optional C++ IPC test skipped because
build/attendance_tracker.exe was absent. The optional raw-weight comparison
was unavailable. No SG4 or SG5 changes, DVR or RTSP work.

Update-history entry: 2026-12-13 — Recorded two user-reported SG3 webcam
matches and the SG3 regression result with its optional integration skip.

### 2026-12-15 — SG3 ONNX Runtime provider selection and enrollment inventory

Merged origin/main 2f5d96d locally as df83dc9. Both parent histories remain
in this record. [SG3 provider settings](sg3_face_recognition/README.md#choose-an-onnx-runtime-provider)
apply to enrollment and recognition. [OnnxEmbedder](sg3_face_recognition/sg3_recognition/model.py)
filters advertised providers and retries session initialization in preference
order. SG3_BACKEND overrides CLI JSON. CLI reports, audits and app provenance
expose the session's first provider separately from gallery and wire metadata.

Windows CPU, supplied Python 3.13.14 venv, ONNX Runtime 1.30.0,
[local MobileFaceNet W600K](sg3_face_recognition/assets/mobilefacenet_w600k.source.json)
(research-only). Runtime advertised Azure and CPU. All four preferences
selected CPU and produced unit-length 512-vectors on one repeated synthetic
zero tensor per setting. App startup with stub detector and CLI process with
zero frames reported CPU. [Backend tests](sg3_face_recognition/tests/test_backend.py)
cover mocked TensorRT/CUDA choices, configuration, unavailable providers and
initialization failure. Full SG3 pytest run after merge: 36 passed, 1 skipped
in 4.69 s. [Optional C++ IPC](sg3_face_recognition/tests/test_ipc.py) skipped
because build/attendance_tracker.exe was absent. No actual GPU or Jetson
inference, performance measurement or accuracy test.

[App inventory](app/enrollment.py) and [roster validation](app/roster.py)
found 45 photos across 15 IDs under resources/Class_dataset/pictures.
Three further tracked JPEGs sit two directories deep and are skipped by
the one-level scan. The 18-ID private gallery uses different ID strings.
No import, photo relocation or data transfer performed. Main already tracks
all 48 photos and the CSV. New JPEGs and generated galleries remain ignored.

Update-history entry: 2026-12-15 — Merged both records, added optional SG3
GPU selection with CPU fallback, verified CPU behavior and audited the app
enrollment layout.

### 2026-12-15 — SG3 enrollment folder correction

Moved the three previously nested JPEGs into their existing student ID folder
directly under the pictures root. Git detected three 100% renames with the
same blobs as origin/main. Rechecked [inventory](app/enrollment.py) and
[roster handling](app/roster.py) using the Windows Python 3.13.14 venv.
All 48 tracked images were discovered across 16 IDs, three per ID, up from
45 across 15 IDs. The CSV remains unchanged. The added ID uses the folder
name as its display name. This checks discovery only, with no face import,
gallery rebuild, accuracy measurement or Jetson execution.

Update-history entry: 2026-12-15 — Corrected the nested photo path and
verified exact agreement between the app inventory and tracked photos.

### 2026-12-16 — SG3 class enrollment inventory

Compared 57 private source JPEGs against the existing 48 app images using
local pixel and feature comparisons and six frontal duplicate checks with the
existing MobileFaceNet gallery. A JPG-only check missed mixed JPEG extensions,
so the comparison was repeated using both. Removed one user-confirmed duplicate
ID and its three redundant copies. Added five three-pose sets and three
additional images for an existing ID. Used System.Drawing to prepare 18
960×1280 JPEG copies, preserving originals outside the repository. Some
originals exceeded the app's 16-megapixel limit.

Windows Python 3.13.14 venv, OpenCV 5, [app inventory](app/enrollment.py)
and [roster validation](app/roster.py) verified 20/20 CSV IDs, 63/63
indexed images, complete three-pose coverage, distinct file hashes, successful
decoding and app size limits. Nineteen folders have three images and one has
six. This verifies roster discovery, not independent class completeness, model
acceptance, attendance accuracy or Jetson performance.

Update-history entry: 2026-12-16 — Consolidated class enrollment sets and
verified app discovery against the updated roster and Git index.

### SG1–SG5 laptop CR-28 video run and SCRFD provenance fix — 16 December 2026

**All stages, Windows laptop CPU (not Jetson):** Python 3.12.4 project `.venv`,
ONNX Runtime 1.30.0 (CPU and Azure providers only; no GPU provider), NVIDIA
Quadro P2000 present but unused. Main at merged PRs #54/#55/#56. Input: a
1-minute screen recording of the CR-28 class video (2254×1502, 30 fps, 1,141
frames), kept locally and not committed. App enrollment and `app.worker.run`
used YuNet, standard SG2 quality, the Observation tracker and default SG5 policy,
with no real-time frame skipping.

**Enrollment failure:** the repository photo folder (20 students, 63 photos)
was rejected as a whole. Alveena (front blurry), HamzaAlZuhair and Talal (front
pitch) had no acceptable photo, and almost all left/right photos failed pose
checks. A temporary local copy without those three enrolled 17 students from
19 photos. The repository folder was not changed.

**Result (operational, not accuracy):** run completed in 311 s (3.7 frames/s).
Mean per-frame stage time: SG1 24.9 ms, SG2 79.3 ms, SG3 80.1 ms, SG4 0.23 ms,
SG5 17.8 ms. 28,707 detections, of which SG2 accepted 3,193 (17,500 rejected as
too small). SG3 matched **0** of 3,193 to an enrolled student; 0 students were
marked present. This repeats SG3's 13 December finding of no classroom matches.
Detections are repeated across frames, not unique people.

**Failure and fix:** PR #55 added SCRFD `backend_info` to the SG1 wire
`detector` object, whose schema forbids extra keys, so every SCRFD frame failed
validation. It was moved to `detector_config` ([app/detectors.py](app/detectors.py)).
A SCRFD frame then validated, with CPU fallback (no engine on the laptop), and
`app.tests.test_app` passed 23/23. The laptop's editable module installs still
pointed at the pre-28-October `modules/` paths, so the app could not import
`sg3_recognition`. They were reinstalled with `--no-deps` from the root folders.

Remaining: no Jetson end-to-end run, no TensorRT engine, no GPU ONNX Runtime
for SG3 on the Jetson, and no classroom recognition match.

Update-history entry: 2026-12-16 — laptop CPU CR-28 pipeline run completed with
zero recognitions; fixed SCRFD provenance schema break; three students'
photos block enrollment.
Update-history entry: 2026-12-16 — SG5 added offline policy replay and roll-call scoring plus a separate Studio review journal. See sg5_attendance/final-validation/README.md. Synthetic checks passed. Classroom evidence and teacher approval remain pending for #33, #34 and #35.

### SG3 ArcFace R50 recognizer fixes zero classroom matches — 16 December 2026

**Cause:** classroom faces are ~30–70 px tall. SG3's MobileFaceNet
(`w600k_mbf`) never reached its 0.65 cosine threshold on CR-28 (maximum 0.637
over 31,324 attempts in the 22 October survey), which matches the zero-match laptop
run above.

**Change:** SG3 gains a second named profile, `arcface_r50_w600k` (InsightFace
buffalo_l `w600k_r50.onnx`, SHA-256 `4c06341c…9e43`,
[v0.7 release](https://github.com/deepinsight/insightface/releases/tag/v0.7);
non-commercial research licence, like the existing weights). It uses the same
112×112 RGB input, 5-point alignment and normalization, so SG1/SG2 and the SG3→SG4
contract are unchanged. MobileFaceNet remains the standalone SG3 default.
- The app reads each gallery's stored contract to choose the embedder, so old
  galleries and saved sessions keep their recognizer.
- New imports default to R50 with a reference photo profile (blur 30, pitch 45);
  detection, landmark and alignment checks are unchanged.
- R50 sessions use threshold 0.32 / margin 0.06. The session's frozen SG4
  `min_vote_similarity` is set to the same value, otherwise accepted matches
  could never vote.
- New standalone tools: [`integration/r50_attendance.py`](integration/r50_attendance.py)
  (SCRFD-10G + R50, all photo views, IoU tracks, track voting, `--rescore`) and
  [`integration/activate_r50_gallery.py`](integration/activate_r50_gallery.py).

**Executed test (Windows CPU, Ryzen 5 7430U, not Jetson):** first 5:00 of the
busy CR-28 15-minute excerpt at 1 FPS: 301 frames, 12,435 face observations, 381
IoU tracks, 917 s. Of 20 enrolled students, **17 Present, 1 Review, 2 Absent**.
- Each Present student has a confirmed track at one seat, with 44–100% of that
  track's sightings voting for them.
- The evidence sheet's crops visually match the enrollment photos.
- The Review student had one track with low votes (mean cosine 0.318, 13% of its
  sightings), below the 30% track-support rule.
- A 61-second 2 FPS pass showed zero within-track disagreements for votes at
  cosine ≥0.30 / margin ≥0.06 across 16 identified tracks; the app uses 0.32 for
  headroom.

**Checks:**
- `app.tests.test_app`: 25 passed (23 existing + 2 new for R50 gates and for
  libraries that keep MobileFaceNet).
- SG3 module suite: 37 passed, 1 skipped.
- Importing `resources/Class_dataset/pictures` with the new reference profile
  enrolled all 19 student folders (29 photos).
- A real SG1→SG2→SG3 app pipeline matched front probes.

**Limits:** no identity ground truth, five minutes only, and non-enrolled people
are in view (zero observed disagreements is not proof of zero false matches).
About 3 s per 2560×1440 frame on CPU; Jetson/TensorRT is untested. No photos,
embeddings, galleries or video are committed.

Update-history entry: 2026-12-16 — Added the ArcFace R50 SG3 profile with
gallery-driven model selection, R50 match/vote thresholds and standalone tools.
CR-28 first five minutes: 17 Present, 1 Review, 2 Absent of 20.

### Final deliverables folder — 23 December 2026

**Scope: SG6 / whole project, packaging only.** No module code, model or
configuration changed and no pipeline test was run. Added `deliverables/` with
the System Engineering Document (copied unchanged) and one end-to-end demo video.

The video joins a 15 s phone clip of the hardware and a 44 s Attendance Studio
screen recording on the CR-28 video (dated 17 December 2026). FFmpeg 9.0.2 from
the `imageio-ffmpeg` package encoded it as 1920×1080, 30 fps, H.264/AAC. The
result is 59.5 s and 17.8 MB. All 1,784 frames decoded without errors. The
recording shows 16 of 20 enrolled identities marked Present; this is an
operational demo, not an accuracy measurement.

Limitations: the screen recording has no audio. It runs from a folder named
`a9f062c`, the commit in PR #64 (ArcFace R50 app integration), merged the same
day (next entry). The recording also shows a sampled classroom mode with viewer FPS
and recognition-rate counters. That code, the PC webcam launchers, and the
R26–R28 and `integration/jetson_deploy/` evidence cited by the document were not
found on any branch or PR on this date.

Update-history entry: 2026-12-23 — added final deliverables folder, stitched
end-to-end demo video and root README paths.

### PR #64 merged: ArcFace R50 in the app — 23 December 2026

**SG3 / app.** Merged `a9f062c` into `main`. The only conflict was in this file;
both sides' entries were kept in date order. Checks on the merged code, Windows
laptop CPU: app tests 47 of 48 passed, SG3 suite 37 passed.
`test_enrollment_duplicates` errors because the retired `DEMO001` portrait
fixture is absent; PR #64 does not change that test. No classroom video or Jetson
run was made for this merge.

Update-history entry: 2026-12-23 — merged PR #64 (ArcFace R50 recognizer).
