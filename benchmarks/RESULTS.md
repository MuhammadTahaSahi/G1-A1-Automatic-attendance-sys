# Dataset validation — 4 October 2026

**SG1–SG5 pass their operational regression checks. Dependable classroom recognition is still not ready for deployment.** The public datasets exposed real weaknesses and led to changes in SG1, SG2 and SG4. Model weights and recognition/attendance thresholds remain unchanged.

## Implemented changes

- **SG1:** SCRFD now makes at most one 640-pixel fallback pass when its larger normal pass finds no faces. This recovers oversized portrait faces while retaining the normal pass for distant faces, original coordinates and pinned weights. YuNet remains the app default.
- **SG2:** blur measurement downsamples only face ROIs larger than 256 pixels on their long side. This fixes rejection of high-resolution enrollment portraits. Size, exposure and alignment retain the original pixels; the minimum face size remains 32 pixels. `max_blur_side: 0` replays the original calculation.
- **SG4:** initial, process and measurement covariance scale together above a 64-pixel box height. The gate and correction use the same measurement noise. Appearance safeguards, identity voting and observation semantics remain intact. `noise_reference_height: 0` replays fixed pixel noise.
- **SG3/SG5:** cosine threshold 0.65, ambiguity margin 0.08, and attendance 60 observations / 3 seconds / confidence 0.8 remain in place. A full SCface adapter now prepares explicit enrollment, calibration and held-out manifests, including rejected-probe coverage and unknown identities.

## Tracking results

Official TrackEval formulas and MOT class/distractor preprocessing; real sequence FPS. These are **pedestrian geometry experiments**, with recognition identity and appearance absent. Noisy inputs are perturbed annotated boxes with staggered eight-frame detection gaps. Ground-truth IDs never enter SG4 input.

| Sequence / selected frames | Role | Noisy IDF1 before → after | Noisy ID switches before → after |
|---|---|---:|---:|
| MOT16-09 / 1–525 | Development | 20.7% → 89.7% | 1,855 → 20 |
| MOT20-01 / 1–429 | Development | 51.3% → 91.4% | 2,576 → 25 |
| MOT16-05 / 1–837 | Held out | 33.0% → 75.7% | 1,523 → 143 |
| MOT16-11 / 301–600 | Held out | 11.2% → 89.7% | 1,052 → 9 |
| MOT20-03 / 501–800 | Held out | 92.1% → 95.1% | 123 → 5 |
| MOT20-05 / 1501–1680 | Held out / crowded | 82.6% → 95.9% | 1,560 → 14 |

Selected held-out noisy windows total **4,258 → 171 identity switches**. This is a local subset result; it does not measure classroom face tracking accuracy or establish a leaderboard rank.

Supplied public detections also improve on MOT16: MOT16-05 IDF1 11.6% → 30.8%, MOT16-11 7.1% → 40.7%. MOT20 public detections at the frozen 0.5 cutoff have low recall in the crowded windows, so end-to-end MOTA remains low. Near-perfect oracle results do not erase detector misses. Peak input density was 218 boxes/frame; the app retains its 256-observation limit.

Prediction checks follow IDs established by **past** observed IoU matches. Availability and conditional center error are both reported so deleting difficult tracks cannot create misleadingly low error. MOT16-05 prediction availability improves 72.9% → 89.3%, with conditional center RMSE 0.163 → 0.148 ground-truth box heights. MOT16-11 availability improves 65.2% → 100%, while conditional RMSE rises 0.060 → 0.081. Every motion metric does not improve.

**KITTI MOTS:** four complete sequences (0002, 0013, 0016, 0019), pedestrian masks converted to tight boxes, 10 Hz timestamps. Noisy sequence 0016 improves from 422 → 211 ID switches and IDF1 55.4% → 76.3%. These are box-motion experiments, not official segmentation scores.

**MathWorks:** the accessible File Exchange falling-paper-ball clip has 46 video frames and eight visible foreground centroid proxies. Both versions produce six ID switches (proxy IDF1 25%). **Continuity fails on this fast accelerating target.** SG4 uses constant velocity and conservative geometry gates. The clip is different from the requested rolling-green-ball example, and its automatic proxy has no manual ground truth. No hidden-location accuracy claim is made.

## Face detection, quality and recognition

SCface provides **one** public demonstration subject. All 32 full-size public images were downloaded: one frontal enrollment reference and 31 distinct probes. Native crops and 21 additional synthetic 1080p canvases were tested. The canvas results are correlated scale stress; their assumed intrinsics do not model a calibrated classroom camera.

SCRFD finds faces in 43 of 52 original-policy image cases and 52 of 52 after the fallback change. YuNet finds faces in 44 of 52 cases. There are no annotated face boxes in this public subset, so these are **image-hit counts**, not bounding-box precision scores.

YuNet's original blur policy rejects the large enrollment reference; the revised calculation accepts it. Across the 52 SCface image cases, YuNet quality acceptance increases 20 → 24 faces. All alignment tensors still satisfy the real SG2/SG3 contract. Small faces are never upscaled to bypass the original-size check.

**All 15 public visible-light surveillance probes remain unrecognized at the current threshold with either detector.** Some fail size/quality; accepted probes fall below the recognition threshold. Close-up pose probes recognize more successfully. The prepared held-out cameras 3–5 contain six accepted probes, all rejected by SG3: conditional known failure rate is 100%. Unknown-person false identification is unmeasured because this subset has no unknown identities. Lowering the threshold using one person would not establish safe recognition.

**FER2013:** 490 unique test images, seeded 70 per expression class, both detectors at native 48×48. YuNet finds faces in 390 images and SG2 accepts 339; SCRFD finds faces in 434 and accepts 312. Every accepted face reaches real SG3 inference and is UNKNOWN against the one-subject gallery. FER has expression labels, not identity labels, so this is quality/expression stress, not a measured student-recognition false-acceptance rate.

SG2 uses assumed intrinsics unless configured. Cropped SCface images and synthetic composites cannot establish real camera pose-angle accuracy. One synthetic 1080p frontal probe is rejected for pitch by YuNet and correctly produces no attendance. Camera intrinsics and the quality gate need validation on full classroom frames.

## Regression evidence

**220 automated tests pass:** SG1 Python 48; SG2 Python 25; SG3 Python 28; SG4 process/IPC Python 5; SG4 C++ 36; SG5 Python 35; app Python 35; benchmark scorers/adapters 8.

**41 tracking audit groups pass:** 32 crossing/occlusion seeds, malformed-input handling, low FPS, reentry, capacity and a 3,000-frame / 30-face / 512-dimensional appearance soak. Synthetic labeled scenes have no wrong confirmations. They use ideal embeddings and do not measure real biometrics.

**580 video frames** pass six complete SG1–SG5 app cases: both detectors, import/enrollment, insufficient attendance duration, an empty scene and an unenrolled street control.

**720 additional frames** pass through all five stages using repeated SCface probes on 1080p canvases. Both detectors mark the accepted L1 pose probe; SCRFD also marks the F probe. YuNet rejects the F composite for pose and leaves attendance unmarked. These still-image repeats verify temporal evidence and interfaces, not independent video recognition accuracy.

KITTI/ball controls reach SG5 with null identities and produce zero attendance marks. The existing personal gallery digest remains unchanged. Production modules remain isolated; benchmark/integration code composes them through their existing contracts.

## Next validation

The main remaining work is recognition robustness at surveillance face sizes, calibrated camera geometry, real face-track annotations and Jetson runtime verification. Obtain multiple labeled identities before comparing stronger embedding models or changing thresholds. Use separate calibration/test captures and include unknown people; count detection/quality rejects in end-to-end failure rates.

The [full SCface preparation workflow](README.md#full-licensed-scface-recognition-evaluation) is ready. Full dataset access requires the authors' institutional request and staff-signed agreement. No request was sent or agreement signed on the user's behalf.

## Saved evidence

- [Dataset source URLs, sizes and SHA-256](data/sources.json)
- [MOT baseline](output/baseline/tracking/report.json), [MOT improved](output/improved/tracking/report.json)
- [Prediction baseline](output/baseline_predictions/tracking/report.json), [prediction improved](output/improved_predictions/tracking/report.json)
- [SCface / FER / five-stage fixtures](output/faces_improved/report.json)
- [KITTI / MathWorks / SG5 controls](output/external_motion/report.json)
- [SCface manifest coverage](output/scface_manifest_check/coverage.json), [SG3 held-out evaluation](output/scface_manifest_check/evaluation.json)
- [App video regression](../integration/output/detector_selection/latest_report.json)
- [Regression tracking summary](output/regression_tracking/summary.json)
- [Machine-readable summary and source hashes](output/summary.json)
- [Dataset definitions, commands, citations and notices](README.md)
