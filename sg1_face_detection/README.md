# SG-1: classroom face detection

Latest [public dataset validation](../benchmarks/RESULTS.md): SCRFD now has a bounded 640-pixel fallback for empty larger-scale passes, recovering oversized portrait faces. `ScrfdConfig(large_face_fallback_side=0)` replays the original behavior. YuNet remains the app default and weights are unchanged.

This isolated module implements **Frame → face boxes + detector confidence**, following `H:\Phase 1 Interface Definition & Mock.txt`. It also shares the original frame through an immutable file path. Face quality, alignment, student identity, tracking, and attendance decisions belong to the later modules.

The default detector is now **SCRFD-2.5G** through ONNX Runtime CPU. Our adapter implements aspect-preserving preprocessing, stride padding, vectorized head decoding, original-coordinate mapping, global duplicate suppression, and an optional bounded small-face second pass. Its network uses pretrained [InsightFace SCRFD weights](https://github.com/deepinsight/insightface/tree/master/detection/scrfd); it is not a newly trained network. Only detection weights are loaded. The [upstream license](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md) permits **non-commercial research only**; see `sg1_face_detection/scrfd.NOTICE`. Commercial use needs appropriately licensed weights.

`--detector yunet` retains the earlier MIT-licensed OpenCV YuNet baseline. Both backends preserve the face-box/frame interface. All downloaded weights are checksum verified. SCRFD output size annotations are repaired for dynamic inputs; its neural weights remain unchanged. No training or PyTorch dependency is required.

## Layout

| Path | Purpose |
|---|---|
| `sg1_face_detection/` | Detection, mock inputs, frame storage, contracts, profiling, evaluation |
| `sg1_face_detection/schemas/output.schema.json` | SG-1 → SG-2 machine readable contract |
| `assets/` | Downloaded model and provenance/license |
| `tools/` | Demo, SG-2 handoff example, mAP evaluation, TensorRT export helper |
| `tests/` | Detector, file lifecycle, wire protocol, metrics, and real IPC checks |
| `docs/` | Interface and measured verification |
| `output/` | Generated images, videos, records, and reports |

All Windows commands below run from `H:\CV_Project` with the shared `.venv`. SG-4 lives in its own sibling folder and is never imported by SG-1.

## Demo and tests

Install dependencies with `pip install -r sg1_face_detection/requirements.txt`, then `python -m sg1_face_detection download-model`. The official pack is approximately 276 MB; only its 3.3 MB detector is extracted. Verified local weights skip the download. Use `download-model --detector yunet` for the earlier baseline.

The historical `tools/run_demo.py` and portrait-based detector cases are retained
with their original reports but retired from future testing. Do not recreate or
run the Amina/Lena single-portrait fixture. Use
[`Hardware_testing/camera_face_detection.py`](../Hardware_testing/camera_face_detection.py)
with user camera data or a representative labeled dataset for new real-model
checks; synthetic blank/geometry controls remain acceptable for operational tests.

For an image:

```powershell
.\.venv\Scripts\python.exe -m sg1_face_detection detect --source sg1_face_detection\output\samples\lena.jpg --output sg1_face_detection\output\image.jsonl --annotated-output sg1_face_detection\output\image.jpg
```

For a local video, change `--source` to its path and optionally add `--max-frames 300`. Without `--publish`, snapshots are archived for offline use. The default archive limit is 128 frames and 512 MiB per run; raise `--max-stored-frames` and `--max-frame-mb` for longer recordings. Reaching the archive limit reports an error and preserves existing snapshots.

## Mock publisher and live SG-2 handoff

Start the consumer first in one terminal:

```powershell
.\.venv\Scripts\python.exe sg1_face_detection\tools\consume_frames.py --show
```

Start a mock video publisher in another:

```powershell
.\.venv\Scripts\python.exe -m sg1_face_detection mock --source sg1_face_detection\output\samples\faces_demo.mp4 --publish --realtime
```

Replace `mock` with `detect` to use pretrained detection with the same interface. Both modes send one JSON object per frame, including empty face arrays. Mock messages explicitly identify their detector as `mock`. Optional `--boxes path.json` supplies hardcoded `[x,y,w,h]` boxes and confidences.

Default SG-1 PUB binds `tcp://127.0.0.1:5501`; the SG-2 SUB connects there. `--warmup 1` allows subscription setup. PUB/SUB can drop startup/backlog messages; the automated demo uses PUSH/PULL. Both PUB and PUSH bind on the SG-1 side; the corresponding SUB/PULL consumer connects. Ports differ from SG-4's 5555/5556.

Frames are saved losslessly as `uint8 BGR .npy` files in a temporary directory on Windows, or `/dev/shm/attendance_sg1_frames` on Linux. Unique filenames prevent a new frame from overwriting a frame being processed downstream. Consumers load them with `np.load(path, allow_pickle=False)` and must respect the expiry time. Default live leases last two seconds; file/byte quotas apply backpressure until old leases expire. Detailed ownership, replay, and host-sharing rules are in [the interface](docs/interface.md).

## Webcam test

After connecting the webcam:

```powershell
.\.venv\Scripts\python.exe -m sg1_face_detection detect --camera 0 --publish --show --max-frames 300 --profile sg1_face_detection\output\webcam_profile.json
```

Press Q/Escape to exit; use `--camera 1` if the connected device has a different index. Start the SG-2 input consumer first if frame handoff is being tested. Quality failures are not filtered by SG-1. Detector confidence thresholding still applies, and a detector may miss severely blurred/occluded faces; that is measured as an SG-1 miss rather than treated as a quality rejection.

To run detection and a validating PUSH/PULL consumer together, saving a local annotated recording, sampled images, JSONL, timings, and a summary:

```powershell
.\.venv\Scripts\python.exe sg1_face_detection\tools\test_source.py --camera 0 --max-frames 300 --output-dir sg1_face_detection\output\live_tests\webcam
```

The webcam test is bounded; add `--show` for a preview. The consumer checks schema, sequence, dimensions, box bounds, snapshot expiry, and cleanup. For a video it also verifies exact pixels against an independent decode. This tests SG-2's input handoff without implementing SG-2 quality or alignment.

For the short classroom sample used in local verification:

```powershell
.\.venv\Scripts\python.exe sg1_face_detection\tools\download_classroom_sample.py
.\.venv\Scripts\python.exe sg1_face_detection\tools\test_source.py --source sg1_face_detection\output\classroom_tests\pexels_6209575_classroom.mp4 --max-frames 0 --output-dir sg1_face_detection\output\classroom_tests\baseline
```

The downloader records the [Pexels source](https://www.pexels.com/video/people-studying-together-6209575/), author, [license](https://www.pexels.com/license/), and verified checksum. The source is 18.28 seconds of classroom stock footage, approximately 32.4 MiB at 4096×2160. Use any local video with `test_source.py --source`; `--max-frames 0` processes the whole file. See [live and classroom results](docs/live_testing.md).

The earlier [classroom/street report](docs/user_video_testing_2026-10-04.md) exposed YuNet failures. The [detector upgrade report](docs/detector_upgrade_2026-10-04.md) compares the new default with YuNet on the two new 1080p videos and the earlier failure regions. `tools/compare_detectors.py --cases manifest.json --output-dir path` saves exact source frames, both overlays, close-up comparisons, timings, and review checks. These illustrative regions are not a fully annotated dataset. `tools/audit_video_samples.py` remains the YuNet-versus-tiling tool.

## Small faces and crowded classrooms

Inference preserves original coordinates even when frames are resized. SCRFD defaults to `--input-long-side 1920 --threads 4 --score-threshold 0.5`, preserving landscape/portrait 1080p detail. Both axes are capped at higher resolutions; stride padding does not stretch the image. `--input-long-side 1280` lowers CPU cost but can miss smaller faces.

`--refine-small-faces` rechecks up to 32 uncertain candidates under 48 pixels in 2x contextual crops, requires overlap with the original proposal, and merges duplicates. This is face classification, not blur/quality filtering. It costs extra inference time; candidates beyond its budget or faces with no proposal can be missed. `--max-refinements` bounds this budget. It is optional because the native-resolution default already repairs both earlier failure probes with less CPU work.

For YuNet, `--max-input-width 1280` limits width; `0` removes the limit. Its default threshold is 0.6. On either backend, `--tile-size 640 --tile-overlap 0.2` adds crops with extra inference cost. Measure recall and false positives before changing scales or thresholds.

The repeated-portrait scale fixture is a pipeline proxy, with approximate manual boxes. The optional OpenCV `largest_selfie.jpg` fixture already contains published annotations and is used only as a crowded-image smoke check. Neither provides a classroom accuracy estimate. Real front/back-row, pose, lighting, and occlusion evaluation needs classroom images with independent face-box labels.

## Accuracy and profiling

Annotation format:

```json
[
  {"image_id": "classroom-001", "image_path": "classroom-001.jpg", "boxes": [[10, 20, 40, 50]], "ignore_boxes": []},
  {"image_id": "empty-room", "image_path": "empty-room.jpg", "boxes": []}
]
```

Image paths may be absolute or relative to the annotation file. Every annotated image is evaluated, including images without faces. Run:

```powershell
.\.venv\Scripts\python.exe sg1_face_detection\tools\evaluate.py --annotations path\to\annotations.json --tile-size 640 --output sg1_face_detection\output\classroom_metrics.json
```

This reports single-class AP50, AP75, mAP50:.95, matched/missed/false-positive counts, and recall by face size. Evaluation defaults to score threshold 0.05 to retain the precision/recall curve; false-positive counts at that low threshold are not the default operating-point precision. The evaluator now defaults to SCRFD. Use `--score-threshold 0.5` for its operating-point counts, or `--detector yunet --score-threshold 0.6` for the baseline, or `--predictions existing.jsonl` to evaluate saved detections. Predictions have `image_id` and `faces` fields. The metric implementation is documented in its report and is not the full COCO evaluator.

Add `--profile output.json` to any detection/mock run for capture/read, inference, frame-write, send/log, and capture-to-publish timings, with mean/p50/p95/p99 and sustained FPS. Percentiles use a bounded last-10,000-frame window; means cover all frames. Publishing time measures local ZeroMQ send return and optional logging, not network delivery or SG-2 processing. The first model inference is included.

## Jetson and TensorRT preparation

Copy this module to the Jetson; install it in a Python 3.10+ environment with compatible NumPy, OpenCV, pyzmq, and jsonschema. If the Jetson already supplies OpenCV, use a virtual environment with `--system-site-packages`, install the other dependencies, and install this package with `--no-deps -e`. Keep the same output schema and original image coordinates. For another host, configure `--endpoint tcp://0.0.0.0:5501`; frame paths also need a filesystem visible to both processes. A network port alone does not share files.

**SCRFD GPU option (TensorRT):** add `--backend tensorrt` (GPU only) or `--backend auto` (GPU with CPU fallback) and `--engine PATH` to `detect`. The default stays `--backend cpu`. Build the engine on the Jetson with `tools/build_scrfd_tensorrt.py`, then check GPU output against CPU with `tools/compare_backends.py`. Step-by-step guide: [docs/TENSORRT_GPU.md](docs/TENSORRT_GPU.md). Status: unit-tested on a laptop; not yet run on the Jetson GPU. See the [Jetson deployment checklist](docs/JETSON_DEPLOYMENT_TODO.md).

The existing **YuNet-only** export helper validates its fixed `1x3x640x640` ONNX graph and runs the target SDK's [TensorRT trtexec](https://github.com/NVIDIA/TensorRT/tree/main/samples/trtexec):

```powershell
.\.venv\Scripts\python.exe -m pip install -r sg1_face_detection\requirements-tensorrt-export.txt
.\.venv\Scripts\python.exe sg1_face_detection\tools\export_tensorrt.py --dry-run
```

On the Jetson, run the helper without `--dry-run` to build an FP16 engine (or pass `--trtexec` and `--precision fp32`). Engine creation and GPU execution must be validated on the actual target. This YuNet helper does not export SCRFD; SCRFD uses `tools/build_scrfd_tensorrt.py` (above). Concurrent pipeline profiling and Jetson FPS/memory measurements remain pending. The dry run does not claim an engine was built.

See [verification results](docs/verification.md) for completed checks and remaining data/hardware needs.
