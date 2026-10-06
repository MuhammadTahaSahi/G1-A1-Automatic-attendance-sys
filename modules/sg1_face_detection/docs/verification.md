# SG-1 initial verification — 4 October 2026

**Update:** the [detector upgrade](detector_upgrade_2026-10-04.md) adds SCRFD-2.5G as default. All 42 current tests and all 1,564 new-video frame handoffs passed; selected review cases improved from 13/20 to 18/20. The earlier YuNet measurements below are historical. Remaining misses, CPU speed, research-only weight licensing, and unverified classroom/Jetson performance are documented in the new report.

The module was tested locally on Windows with Python 3.11, OpenCV 4.12.0, NumPy 2.2.6, and pyzmq 27.1.0. YuNet model SHA256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.

## Completed checks

All **30 SG-1 tests passed**. The suite covers pretrained face localization, blank images, dim and blurred faces, resizing into original coordinates, tile duplicate suppression, unchanged source pixels, output schema restrictions, finite values, snapshot expiry, archive/live quotas, unique paths, cleanup ownership, low-memory backpressure, metric correctness, bounded profiling, and real mock/ML ZeroMQ handoffs. A built Python wheel was also checked to contain the output schema and model license.

The 45-frame real detector demo passed. Each frame contains two repeated sample portraits. The consumer validated every message and compared the shared image against the independently decoded source frame pixel for pixel. All paths were unique, ordered, and removed after live leases expired. The saved video is `output/demo/sg1_detection.mp4`; JSON messages, timings, and summary are in the same folder.

The first measured run averaged approximately **27.9 ms inference**, **34.1 ms capture-to-publish/log**, and **29.3 sustained FPS** at 640×480. The p95 capture-to-publish/log latency was approximately 41.8 ms. These timings include the first inference and local filesystem/ZeroMQ/logging overhead and exclude SG-2 processing. They are local workload-dependent measurements, not Jetson results. The raw report is `output/demo/profile.json`.

The OpenCV portrait produced one face with approximately 0.909 confidence. A published OpenCV crowded-image example produced 156 boxes with 640-pixel tiling; that source already contains annotations, so this is only a smoke check and does not measure localization accuracy.

## Scale proxy and accuracy tooling

A generated fixture uses 23 repeated sample portraits at three scales with approximate manually specified face boxes, plus an empty frame. At evaluation threshold 0.05 with tiling, AP50 was 1.0 and mAP50:.95 was approximately 0.727; 23 boxes matched and 80 low-confidence false positives were included. This is expected to differ from the default detector operating threshold of 0.6. It validates the evaluation/pipeline path and illustrates why score thresholds and IoU strictness must be reported.

These labels and repeated faces are synthetic proxies. They do not establish classroom front/back-row recall, pose/occlusion robustness, or production precision. The evaluation tool accepts real classroom annotations and reports AP50/AP75/mAP50:.95, false positives/misses, and face-size recall. Empty-frame images are included to expose false positives.

## Isolation and remaining work

SG-1 lives in `modules/sg1_face_detection`; SG-4 source and outputs moved into `modules/sg4_tracking`. SG-4 still passed all 26 C++ tests, five process/IPC integration tests, and its 180-frame demo after the move. Shared `.venv`/`.tools` contain only development runtimes. SG-1 output uses port 5501 and its own schema, without tracking, quality, or recognition fields.

The TensorRT export helper successfully validated the pinned ONNX graph, its fixed 1×3×640×640 input, and its 12 prediction heads in dry-run mode. No TensorRT engine has been built or executed on this workstation. Engine runtime integration, numerical comparison, Jetson GPU/concurrent pipeline profiling, and target memory/FPS checks remain pending on the Jetson.

Live webcam testing is now complete: 300 frames, one face box in every frame, and approximately 26.7 FPS. A downloaded 457-frame classroom stock clip also passed original-frame handoff checks at full 4K resolution and in a smaller 640-pixel-wide copy. The full-resolution run processed at approximately 3.5 FPS; the smaller copy processed at approximately 39.9 FPS offline. See [webcam and classroom measurements](live_testing.md) for source provenance, recordings, latency, count differences, and timing scope. A classroom dataset with independent face-box annotations is still needed to measure classroom mAP and small/back-row recall. SG-2 quality/alignment and SG-3 recognition integration remain separate module tasks.

The subsequent [user-supplied classroom/street tests](user_video_testing_2026-10-04.md) passed all 830 frame handoff checks at portrait 1080p. Visual probes exposed a back-of-head false positive and a missed small visible street face, both persisting with tiling. CPU processing measured 4.63 FPS for the classroom and 4.33 FPS for the street. The interface is validated; these findings do not support a classroom deployment accuracy or real-time sign-off.
