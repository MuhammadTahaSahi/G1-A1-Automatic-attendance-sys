# SG-1 detector upgrade and new-video tests — 4 October 2026

SG-1 now defaults to SCRFD-2.5G with our own detection-only inference adapter. The two new files are both street scenes at 1920×1080, approximately 60 FPS, with masks, occlusion, and moving crowds. Both originals were left unchanged. The earlier classroom and street source-frame probes were also replayed.

## Implementation

- `sg1_face_detection/scrfd.py` implements RGB normalization, aspect-preserving resize, stride-32 padding, vectorized stride-8/16/32 two-anchor decoding, coordinate restoration, and global NMS. Native 1080p detail is preserved with a 1920-pixel long-side cap.
- Default: SCRFD-2.5G, score 0.5, NMS 0.4, four CPU threads, no tiling or second pass. `--detector yunet` keeps the previous baseline (score 0.6, width cap 1280).
- Optional `--refine-small-faces` reclassifies uncertain candidates below 48 pixels in 2x contextual crops, with a 32-proposal budget. Rescued boxes must overlap their proposals. This is face classification and adds CPU cost; it is not SG-2 quality filtering.
- No recognition, enrollment, quality, tracking, or attendance logic was added. SG-1 remains isolated. Original-frame storage and face fields retain their interface; the detector-name enum now also accepts `scrfd`. Consumers using the old closed enum need the updated schema.
- Both model packs are checksum pinned. SCRFD output dimensions were made symbolic to match its dynamic input graph, eliminating incorrect per-frame shape warnings without changing any neural weights.
- A test exposed a lease-boundary cleanup timing race in the old shutdown code. A 50 ms scheduling margin now allows leases to expire before the final prune; no unexpired snapshot is removed.

These are pretrained InsightFace network weights with our own pipeline, not a network trained from scratch. The upstream weights are [non-commercial research only](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md). See `sg1_face_detection/scrfd.NOTICE`. Only detection weights are extracted and loaded. Commercial deployment needs appropriate permission or replacement weights.

## Full-video handoff and processing

All **1,564 frames** passed ordered IDs, increasing timestamps, schema validation, original-coordinate bounds, unique snapshot paths, unexpired loading, exact pixels against an independent decode, publisher/consumer counts, and expiry cleanup. Both saved annotated videos were decoded again and contain the expected complete frame count and dimensions. These passing checks concern integration; they do not establish detection accuracy.

| Clip | Frames | CPU FPS | Mean inference | Mean capture-to-publish | p95 capture-to-publish | Faces/frame range |
|---|---:|---:|---:|---:|---:|---:|
| `17418628-hd_1920_1080_60fps - Trim.mp4` | 640 | 4.33 | 191.3 ms | 208.2 ms | 251.9 ms | 0–21 |
| `17422380-hd_1920_1080_60fps.mp4` | 924 | 4.52 | 184.5 ms | 198.8 ms | 237.5 ms | 6–29 |

The full-video runs were sequential and used CPU inference, disk snapshots, ZeroMQ, JSONL logging, and annotated-video output. Capture-to-publish excludes SG-2 and encoding after publication; sustained FPS includes processing and encoding. Source playback is about 60 FPS; saved recordings use that original playback rate. Offline processing at 4.3–4.5 FPS is not real-time 60 FPS processing. These are Windows workstation measurements, not Jetson results.

Face counts are observations, not unique people, accuracy, or attendance. Clip 2 contains a large printed face on a billboard; a visible face depiction can be localized by SG-1 and should not be interpreted as physical attendance.

## Comparative visual checks

YuNet and SCRFD were compared on exactly five fixed frames per new clip (first, quarter, half, three-quarters, last), plus the two earlier source frames. Exact decoded PNGs, overlays, predictions, timing, source-region manifests, and magnified crops are saved in `comparison/`.

**20 hand-selected source-image review regions:** YuNet passed **13/20**, SCRFD passed **18/20**. A hit means the center of a prediction lies inside a region. The rectangles identify review areas, not independently labeled face boundaries. This is a targeted spot check, not a mAP/precision/overall-recall measurement. The cases are a mixture of prior known failures and new first-frame probes, not a held-out classroom dataset.

| Review region | Expected | YuNet | SCRFD |
|---|---|---|---|
| old_classroom: classroom_lecturer | Visible face | Pass | Pass |
| old_classroom: classroom_back_of_head | No visible face | Fail | Pass |
| old_street: street_near_face | Visible face | Pass | Pass |
| old_street: street_small_frontal_face | Visible face | Fail | Pass |
| new1_frame0000: masked_left | Visible face | Fail | Pass |
| new1_frame0000: masked_mid_left | Visible face | Fail | Pass |
| new1_frame0000: masked_next | Visible face | Fail | Pass |
| new1_frame0000: masked_light_coat | Visible face | Pass | Pass |
| new1_frame0000: masked_black_coat | Visible face | Fail | Pass |
| new1_frame0000: masked_right_missed | Visible face | Fail | Fail |
| new1_frame0000: masked_far_right | Visible face | Pass | Pass |
| new1_frame0000: gray_coat_back_of_head | No visible face | Pass | Pass |
| new1_frame0000: white_hood_back | No visible face | Pass | Pass |
| new2_frame0000: near_left_mask | Visible face | Pass | Pass |
| new2_frame0000: near_center_mask | Visible face | Pass | Pass |
| new2_frame0000: near_right_mask | Visible face | Pass | Pass |
| new2_frame0000: orange_coat_mask | Visible face | Pass | Pass |
| new2_frame0000: pink_coat_mask | Visible face | Pass | Pass |
| new2_frame0000: tiny_far_left_face | Visible face | Pass | Fail |
| new2_frame0000: tiny_far_left_man | Visible face | Pass | Pass |

The two earlier defects are repaired at the default operating point: the classroom back-of-head region has no box, and the earlier small street face has a box. Four additional masked-face regions in new clip 1 improve. A masked face on the right of clip 1 remains missed by both. A very small left-background face in clip 2 is a remaining SCRFD miss that YuNet did detect; the replacement therefore has a visible local regression as well as improvements.

The optional refinement path also passed a CLI smoke check at a reduced 1280-pixel cap on the earlier street frame. It rescued the previously missed small face. Its extra crop inference is bounded but costly; benchmark records are in `scrfd2500_benchmark.json` and `refinement_smoke_profile.json`. It is not enabled by default. Small-face refinement cannot guarantee detection of every face.

## Automated verification

All **42 SG-1 tests passed**, including both real detector backends, mock PUB/SUB, real SCRFD PUSH/PULL, original-pixel comparison, clip bounds, dynamic head decoding, invalid model dimensions, stride/padding/color normalization, NMS, refinement budgets, dim/blurred faces, leases, quotas, and metrics. The 45-frame SCRFD demo also passed with two faces on every frame. Package version 0.2.0 was installed successfully.

The accuracy-tool smoke test on the existing repeated-portrait scale proxy ran successfully with SCRFD. Its synthetic AP results do not establish classroom accuracy and are not used as a deployment claim.

## Artifacts and rerun

- [17418628-hd_1920_1080_60fps_Trim: annotated video](H:/CV_Project/modules/sg1_face_detection/output/detector_upgrade_2026-10-04/17418628-hd_1920_1080_60fps_Trim/scrfd/detections.mp4)
- [Frame/latency summary](H:/CV_Project/modules/sg1_face_detection/output/detector_upgrade_2026-10-04/17418628-hd_1920_1080_60fps_Trim/scrfd/summary.json)
- [17422380-hd_1920_1080_60fps: annotated video](H:/CV_Project/modules/sg1_face_detection/output/detector_upgrade_2026-10-04/17422380-hd_1920_1080_60fps/scrfd/detections.mp4)
- [Frame/latency summary](H:/CV_Project/modules/sg1_face_detection/output/detector_upgrade_2026-10-04/17422380-hd_1920_1080_60fps/scrfd/summary.json)
- [Comparison JSON](H:/CV_Project/modules/sg1_face_detection/output/detector_upgrade_2026-10-04/comparison/comparison.json)
- [Source hashes and metadata](H:/CV_Project/modules/sg1_face_detection/output/detector_upgrade_2026-10-04/sources.json)
- [Recording validation](H:/CV_Project/modules/sg1_face_detection/output/detector_upgrade_2026-10-04/artifact_validation.json)

```powershell
.\.venv\Scripts\python.exe modules\sg1_face_detection\tools\test_source.py --source "C:\Users\hamza\Downloads\ClassTestVideo\17422380-hd_1920_1080_60fps.mp4" --max-frames 0 --output-dir modules\sg1_face_detection\output\retest_scrfd
.\.venv\Scripts\python.exe modules\sg1_face_detection\tools\compare_detectors.py --cases modules\sg1_face_detection\output\detector_upgrade_2026-10-04\review_manifest.json --output-dir modules\sg1_face_detection\output\retest_comparison
.\.venv\Scripts\python.exe -m unittest discover -s modules\sg1_face_detection\tests -v
```

## What remains before classroom sign-off

The new clips demonstrate street-scene improvements and passing frame handoff. They do not substitute for classroom footage and complete independent face-box labels. Classroom mAP, back-row recall, and error rates remain unverified; two selected new faces are still missed. The CPU pipeline is below real-time 1080p processing. SCRFD TensorRT export/inference, numerical comparison, concurrent pipeline timing, and memory/FPS on the actual Jetson Orin Nano remain pending. The existing TensorRT helper is for YuNet only. SG-2/SG-3 integration is also separate work.
