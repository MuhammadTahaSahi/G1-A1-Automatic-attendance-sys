# SG-2: face quality, alignment and preprocessing

Latest [public dataset validation](../../benchmarks/RESULTS.md): blur measurement downsamples ROIs larger than 256 pixels while retaining native small faces and original size/exposure/alignment evidence. Set `max_blur_side: 0` to replay the earlier pixel-scale measurement. Cropped/composited test images do not validate camera pose accuracy.

This module implements the requirements in `H:\SG2.txt`. It reads SG-1's original frame and boxes, computes **quality and accept/reject**, and publishes accepted normalized faces for SG-3. It owns its code, model, schemas, tools, tests and output. It imports no SG-1, SG-3 or SG-4 implementation.

The baseline runs on CPU: Python handles IPC/lifetimes; OpenCV's compiled C++ operations handle Laplacian, landmark DNN, pose estimation and affine warping, with vectorized NumPy for statistics/tensors. A separately compiled C++ IPC node and Orin ARM profiling are deployment work. See [verification](docs/verification.md) and the [wire interface](docs/interface.md).

## Implemented flow

1. Validate SG-1's JSON contract and read its unexpired immutable uint8 BGR `.npy` snapshot from the configured shared directory.
2. Crop the exact original ROI using floor/ceil bounds; record fractional detection box and integer crop separately. Compute Laplacian variance, grayscale mean, and extreme dark/bright fractions.
3. Reject undersized, blurred, underexposed or overexposed crops before landmark inference.
4. Extract five eye/nose/mouth landmarks using our own pinned [OpenCV YuNet](https://docs.opencv.org/4.12.0/d0/dd4/tutorial_dnn_face.html) asset. Its face candidate must overlap the SG-1 ROI, preventing substitution of a nearby face.
5. Estimate yaw, pitch and roll with OpenCV SQPnP and a generic five-point 3D face. Reject excessive angles, ambiguous pose or high reprojection error.
6. Compute quality in `[0,1]`, independently of detector confidence. Apply the minimum score and fit a similarity affine transform to the five-point recognition template.
7. For accepted faces, save an aligned RGB image and normalized float32 CHW tensor as separate `.npy` files. Publish their descriptors. Rejected faces retain reasons and diagnostic metrics with no normalized artifacts.

No student identities, recognition similarity, track IDs, or attendance decisions are produced. The mock path is explicitly labeled and uses fake quality and a drawn dummy face to unblock SG-3.

## Install and verify

From `H:\CV_Project`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r modules\sg2_face_quality\requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e modules\sg2_face_quality
.\.venv\Scripts\python.exe -m sg2_face_quality download-model
.\.venv\Scripts\python.exe -m unittest discover -s modules\sg2_face_quality\tests -v
```

The 232 KB YuNet ONNX model is owned by this module, checksum verified, and MIT licensed; the license is packaged beside the code. Only landmark estimation uses it here. SCRFD remains SG-1's detector.

## Connect SG-1 → SG-2 → SG-3

Start this sample SG-3 input consumer first (it verifies inputs; it does not recognize people):

```powershell
.\.venv\Scripts\python.exe modules\sg2_face_quality\tools\consume_faces.py --max-frames 100 --show
```

Start SG-2 second:

```powershell
.\.venv\Scripts\python.exe -m sg2_face_quality serve --publish --max-frames 100 --preview-dir modules\sg2_face_quality\output\live_rois --profile modules\sg2_face_quality\output\live_profile.json
```

Start SG-1 last with a connected webcam or a local video:

```powershell
.\.venv\Scripts\python.exe -m sg1_face_detection detect --camera 0 --publish --max-frames 100
```

SG-2 SUB connects to SG-1 on **5501** and its PUB binds to **5502** for SG-3. PUB/SUB can drop startup/backlog messages; SG-2 reports input gaps and rejects duplicate/out-of-order observations. Start all consumers before producers. A webcam opens only when SG-1 receives `--camera`. SG-2 never opens a camera itself. Q exits the sample face viewer.

For deterministic verification using PUSH/PULL in separate processes:

```powershell
.\.venv\Scripts\python.exe modules\sg2_face_quality\tools\test_pipeline.py --source modules\sg1_face_detection\output\samples\faces_demo.mp4 --max-frames 0 --output-dir modules\sg2_face_quality\output\demo
```

This checks every source box and detector confidence, original ROI statistics, aligned RGB pixels against an independent source decode, exact tensor normalization, and artifact paths/lifetimes. The SG-1 demo file is test data, not an SG-2 source-code dependency. Change `--source` to any local video. The heavy 1080p verification consumer can lag; `--archive-artifacts` retains bounded normalized files for offline verification/replay. It is not a live-delivery speed claim.

## Mock output for SG-3

Run the sample consumer above, then:

```powershell
.\.venv\Scripts\python.exe -m sg2_face_quality mock --publish --realtime --max-frames 30 --faces 2 --reject-every 5
```

Every fifth mock frame rejects its faces. All other frames contain fake quality 0.9, a dummy aligned RGB face, and a correctly shaped normalized tensor. `processor.mode` is `mock`; these outputs are fixtures for interface testing and must not be used as real biometric/quality evidence. `serve --mode mock` applies that same fake preprocessing path to an actual SG-1 stream.

## Raw ROI review and offline processing

`serve --preview-dir path` saves raw, unchanged crops and accepted alignment previews at every 30th frame, up to 16 faces per sampled frame. `--preview-every` changes that interval. For an existing archived SG-1 log:

```powershell
.\.venv\Scripts\python.exe modules\sg2_face_quality\tools\inspect_rois.py --input-jsonl path\sg1.jsonl --frame-root path\original_frames --output-dir modules\sg2_face_quality\output\crop_review --show
.\.venv\Scripts\python.exe -m sg2_face_quality process --input-jsonl path\sg1.jsonl --frame-root path\original_frames --artifact-dir modules\sg2_face_quality\output\faces --output modules\sg2_face_quality\output\sg2.jsonl
```

Live SG-1 logs cannot replay images after their leases expire. SG-2 explicitly emits `input_status: frame_unavailable` and `source_frame_unavailable` rejection reasons when a source is expired/missing; this differs from an image-quality rejection.

## Quality and normalization settings

Defaults are provisional operating thresholds, not universal face-quality guarantees:

| Setting | Default |
|---|---:|
| Minimum detected width and height | 32 original pixels |
| Minimum Laplacian variance | 80 |
| Allowed mean grayscale intensity | 45–210 |
| Maximum very-dark / very-bright fraction | 0.65 / 0.50 |
| Maximum absolute yaw / pitch / roll | 45° / 35° / 30° |
| Maximum pose reprojection error / eye distance | 0.12 |
| Minimum combined quality | 0.45 |
| Aligned image | 112×112 RGB uint8 HWC |
| Recognition tensor | float32 RGB CHW, `(pixel−127.5)/127.5` |

Quality is the weighted geometric mean of blur (0.35), illumination (0.25), pose (0.25), and size (0.15) components. Each component is bounded in `[0,1]`; missing pose evidence yields zero combined quality. Hard rejection reasons still control acceptance even when the combined score is high. Face-size decisions use the original fractional detection dimensions, so resizing cannot manufacture eligible pixel detail.

Five-point pose is approximate: it uses a generic face geometry and assumes focal length equal to the longest image dimension unless `camera_matrix` is configured. It is not a calibrated head-pose ground truth or an occlusion/mask classifier. Collect actual classroom accept/reject labels and camera intrinsics before tuning or claiming recognition suitability. Accepted faces may still fail SG-3 recognition.

`--config path.json` overrides `QualityConfig` fields. The wire message includes tensor size/channel order/mean/std explicitly. A common 112×112 RGB `[-1,1]` format is the current assumption until SG-3's actual recognition model is chosen. Example overrides:

```json
{"min_width": 40, "min_height": 40, "min_blur_variance": 100, "output_size": 112,
 "tensor_mean": [127.5,127.5,127.5], "tensor_std": [127.5,127.5,127.5]}
```

## Shared memory and deployment

Linux artifacts default to `/dev/shm/attendance_sg2_faces`; Windows uses the OS temporary directory. Each producer owns a unique `sg2-<uuid>` session, atomic files, a two-second lease, and quotas of 4096 files / 256 MiB. An entire output frame is reserved and written before its common lease begins; an oversized frame fails explicitly. Live backpressure waits for earlier leases. Archived output is retained within the same limits; full archives fail without overwriting data. Quotas are per run, not a global archive cap.

Consumers must load accepted tensors before expiry and skip rejected, expired, or missing files. ZeroMQ does not extend a lease while a message waits in a queue. Configure `--retention-seconds` for a measured workload or archive explicitly for offline replay; longer unexpired files can remain at shutdown and are pruned by the next producer run. Network endpoints alone do not share files: both processes need the same filesystem namespace.

The math currently executes in OpenCV/NumPy's native CPU routines. Jetson-native C++ IPC work, ARM timing, memory/thermal tests, camera calibration, and SG-3 model-specific normalization/integration remain deployment tasks. SG-1 GPU tasks are preserved in [its Jetson checklist](../sg1_face_detection/docs/JETSON_DEPLOYMENT_TODO.md).
