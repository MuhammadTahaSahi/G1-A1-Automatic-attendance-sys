# SG-2 verification — 4 October 2026

SG-2 is implemented as an isolated package under `modules/sg2_face_quality`. It subscribes to SG-1, crops original pixels, applies cheap blur/illumination/size rejection, estimates five-point pose, scores quality, aligns eligible faces, and publishes shared-file RGB/tensor descriptors for SG-3. The independent mock publisher can unblock downstream development. There is no recognition or attendance implementation in this module.

## Automated checks

The SG-2 wheel built successfully and includes both schemas, its CLI and the landmark-model license. All four review recordings decoded with their expected frame counts (45, 50, 100 and 257).

All **23 SG-2 tests passed**. They cover crop rounding/bounds, known pose projections, rotation/scale alignment, RGB order and CHW normalization, unchanged originals, statistical rejection, early rejection avoiding landmark work, score independence from detector confidence, real YuNet landmarks, simulated motion blur, dark faces, paired/batch artifact storage, common leases, quotas/backpressure, cleanup ownership, missing/expired sources, schema rejection invariants, empty inputs, mock PUB/SUB, source gaps and duplicate rejection.

All **45 SG-1 tests also passed**, including three new TensorRT build-plan checks. No SG-1 detection behavior or existing CPU backend was replaced by an untested GPU runtime. The SCRFD ONNX hash remains unchanged. Its model inspection/dry run passed; actual engine build and inference need the Jetson.

## Concurrent process tests

The harness ran SG-1, SG-2 and a validating SG-3 input consumer in separate processes. It checked every ordered frame, every source box/confidence, raw ROI statistics against an independent video decode, aligned RGB pixels against the emitted affine matrix, normalization of every accepted tensor, unique files and rejection/artifact invariants. The consumer is a verification fixture, not a recognition module.

| Source | Frames | Face observations | Accepted | Rejected | Mean SG-2 processing | Mean receive-to-publish | Artifact mode |
|---|---:|---:|---:|---:|---:|---:|---|
| Two-face real detector demo | 45 | 90 | 90 | 0 | 24.0 ms | 28.5 ms | Live leases |
| Controlled quality video (SG-1 mock boxes) | 50 | 50 | 10 | 40 | 21.9 ms | 25.8 ms | Live leases |
| First 100 provided street frames | 100 | 2076 | 344 | 1732 | 110.2 ms | 152.7 ms | Archive |
| All 257 classroom frames | 257 | 5283 | 10 | 5273 | 28.5 ms | 63.1 ms | Archive |

The 50 controlled decisions all matched the specified expectations: 10 normal crops accepted; 10 simulated horizontal motion-blur, 10 dark, 10 bright and 10 pixelated crops rejected. These inputs use known mock boxes to isolate SG-2 from SG-1 misses. Pixelation was rejected by unavailable landmarks, not by inventing a smaller source box. Minimum original-pixel size and excessive pose have separate unit tests. Pose tests use projected generic 3D points; they are not labeled real head-pose data.

Classroom decisions were dominated by size: **5,176** face observations triggered `too_small`. Only 10 of 5,283 observations passed every baseline gate. Source faces with dimensions below 32 original pixels cannot become eligible simply by resizing to 112×112. These are configured-filter decisions, not independently validated recognition-suitability labels; camera placement, image detail and thresholds need classroom calibration. Rejection reasons can overlap, so their counts need not add up to the rejected count.

The street sample contained 2,076 face observations: 344 accepted and 1,732 rejected. Reasons included size, blur, exposure, unavailable landmarks and pose. A mask/occlusion classifier is not implemented, so passing these checks does not guarantee that SG-3 can identify a covered face. The footage also contains a printed face depiction; quality acceptance is not proof of physical attendance.

## Lease and timing findings

An initial 1080p live verification attempt failed because the heavy validating consumer fell behind the two-second normalized-file lease. SG-2 had ingested the source frames successfully; the consumer later encountered an expired processed face. This failure was not relabeled as a quality rejection or a passing live test. The 1080p street/classroom verification runs therefore use explicit, bounded **archived normalized artifacts** to permit slower pixel/warp checking and replay. The separate two-face live demo and mock PUB/SUB test passed actual expiry/cleanup checks.

A queued ZeroMQ message does not extend its image/tensor lifetime. A real SG-3 consumer must load files promptly, measure its end-to-end budget, and handle expiry. Archive verification does not establish lossless live 1080p delivery or live recognition speed. Artifacts are reserved per complete output frame, and their common expiry begins only after all files are written. Oversized single frames fail explicitly before accumulating unbounded tensors.

These are Windows CPU measurements under concurrent detector and validation workloads. SG-2 `processing_ms` covers input validation/load, filtering/landmarks/alignment and artifact storage; `receive_to_publish_ms` also includes output validation, serialization, send/logging. Neither includes SG-1 capture/detection or SG-3 recognition. Receive-to-publish percentiles cover the bounded last-10,000-frame window. This run is too short to certify sustained memory/thermal behavior on the Orin.

## Review files

- [Two-face real detector demo: recording](H:/CV_Project/modules/sg2_face_quality/output/demo/quality.mp4)
- [Summary and thresholds](H:/CV_Project/modules/sg2_face_quality/output/demo/summary.json); [processor profile](H:/CV_Project/modules/sg2_face_quality/output/demo/sg2_profile.json)
- [Controlled quality video (SG-1 mock boxes): recording](H:/CV_Project/modules/sg2_face_quality/output/controlled_test/quality.mp4)
- [Summary and thresholds](H:/CV_Project/modules/sg2_face_quality/output/controlled_test/summary.json); [processor profile](H:/CV_Project/modules/sg2_face_quality/output/controlled_test/sg2_profile.json)
- [First 100 provided street frames: recording](H:/CV_Project/modules/sg2_face_quality/output/street_archive_test/quality.mp4)
- [Summary and thresholds](H:/CV_Project/modules/sg2_face_quality/output/street_archive_test/summary.json); [processor profile](H:/CV_Project/modules/sg2_face_quality/output/street_archive_test/sg2_profile.json)
- [All 257 classroom frames: recording](H:/CV_Project/modules/sg2_face_quality/output/classroom_test/quality.mp4)
- [Summary and thresholds](H:/CV_Project/modules/sg2_face_quality/output/classroom_test/summary.json); [processor profile](H:/CV_Project/modules/sg2_face_quality/output/classroom_test/sg2_profile.json)

Raw ROI and accepted alignment PNGs are in each run’s `rois/` directory. Archived accepted uint8 RGB and float32 CHW `.npy` files remain in `street_archive_test/sg2_faces/` and `classroom_test/sg2_faces/` and are referenced by `sg2.jsonl`. Live logs have expired artifact references and require archived inputs for replay. `output/crop_validation/crops.json` records another 16 raw crops reviewed from an archived SG-1 frame.

## Remaining calibration/deployment

The current pose model is approximate, using generic five-point head geometry and assumed camera intrinsics unless configured. Blur/exposure/size/pose/quality thresholds are provisional. Labeled classroom accept/reject samples, physical head-turn/motion stress tests, camera calibration, the actual SG-3 tensor/model specification, Jetson-native C++ IPC and ARM measurements remain pending. Math already uses compiled OpenCV and vectorized NumPy on CPU; no GPU compute is used by SG-2. The default SG-3 tensor assumption is configurable 112×112 RGB CHW `(pixel−127.5)/127.5`.

The SG-1 ONNX → TensorRT tasks are preserved in [the Jetson checklist](../../sg1_face_detection/docs/JETSON_DEPLOYMENT_TODO.md). Actual engine compilation, a TensorRT runtime adapter, numerical comparison and concurrent 8GB GPU/memory/FPS profiling require the target hardware.
