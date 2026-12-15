# SG-3: enrollment and open-set face recognition

Latest [public dataset validation](../benchmarks/RESULTS.md) found poor surveillance-probe recognition with the current conservative threshold. The [SCface preparation adapter](../benchmarks/prepare_scface.py) creates disjoint-camera calibration/test manifests and records quality coverage. Full multi-subject data are required before changing recognition thresholds; the one-subject public sample does not measure stranger rejection.

An isolated implementation of the recognition requirements in `H:\SG3.txt`. SG-3 owns its code, schemas, model, enrollment database, tools, tests and output. Its production package imports no SG-1, SG-2 or SG-4 implementation. Those modules communicate through versioned JSON and shared-file descriptors.

Implemented: independent mock publication, SG-2 SUB/PULL ingestion, prompt bounded tensor loading, CPU ONNX inference, batched 512-dimensional MobileFaceNet embeddings, transactional SQLite enrollment, normalized per-student centroids, exact cosine matching, threshold/ambiguity rejection, unchanged box/quality forwarding to C++ SG-4, diagnostic JSONL, offline replay, finite open-set evaluation and calibration reports. [Verification](docs/verification.md), [interface](docs/interface.md), [fact-checked decisions](docs/decisions.md), and [Jetson tasks](docs/JETSON_DEPLOYMENT_TODO.md) record the scope and remaining work.

## Choose an ONNX Runtime provider

Set `SG3_BACKEND` before starting the app or SG-3 CLI. The environment
overrides the optional `backend` field in SG-3 CLI JSON configuration.

| Setting | Provider preference |
| --- | --- |
| `auto` (default), `tensorrt` | TensorRT, CUDA, CPU |
| `cuda` | CUDA, CPU |
| `cpu` | CPU only |

Only providers advertised by the installed ONNX Runtime are requested.
If session creation fails, SG-3 retries the remaining choices in order.
Use a GPU-capable runtime compatible with the target to enable GPU execution.
The model, gallery and wire format stay the same.

For a Jetson check, run this from the package directory with the model installed.

```sh
SG3_BACKEND=auto python -c "from sg3_recognition.model import OnnxEmbedder; print(OnnxEmbedder().provider)"
```

Check the CLI's stderr, the `provider` field in SG-3 reports and audits,
or `recognition_provider` in app run provenance and import reports.
This reports the session's first registered provider. Confirm per-operation GPU
execution and performance separately on the target.

## Install and test independently

From `H:\CV_Project`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r sg3_face_recognition\requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e sg3_face_recognition
.\.venv\Scripts\python.exe -m sg3_recognition download-model
.\.venv\Scripts\python.exe -m unittest discover -s sg3_face_recognition\tests -q
```

No PyTorch/InsightFace library installation is required. The official compact ONNX model is about 13.6 MB; it accepts RGB CHW `(pixel−127.5)/127.5` at 112×112 and emits 512 values. We repair batch metadata without changing graph operations or weights. Batched, single-face and raw-model outputs are compared in tests. The pretrained weights are **non-commercial research only**; the [model notice](sg3_recognition/mobilefacenet.NOTICE) and provenance file preserve those terms.

SG-3's standalone mock needs neither a model nor enrollment data:

```powershell
.\.venv\Scripts\python.exe -m sg3_recognition mock --max-frames 10 --output sg3_face_recognition\output\mock.jsonl
.\build\attendance_tracker.exe replay --input sg3_face_recognition\output\mock.jsonl --output sg4_tracking\output\sg3_mock_tracks.jsonl
```

Every mock frame contains a clearly named `DEMO-001`, an `UNKNOWN` rejection, and a skipped (`null`) identity. This is an interface fixture. SG-4's existing upstream mock is also still usable independently.

## Run all four modules together

The deterministic four-process test starts real SG-1/SCRFD, SG-2 quality, SG-3 recognition and the C++ SG-4 tracker. It verifies every ordered frame, box, quality, rejected observation and tensor load, then writes logs and an annotated video:

```powershell
.\.venv\Scripts\python.exe sg3_face_recognition\tools\test_pipeline.py --source sg3_face_recognition\output\samples\recognition_demo.mp4 --gallery sg3_face_recognition\output\samples\demo_gallery.sqlite --output-dir sg3_face_recognition\output\pipeline_review --max-frames 0 --expect-known DEMO-001
```

The supplied demo gallery enrolls one sample portrait as `DEMO-001`. The video repeats that same portrait twice; those are **two observations of one demo identity**, not two enrolled people. SG-4 permits only one active track to own that confirmed ID. Other people in the provided street/classroom clips remain unenrolled. SG-5 attendance decisions are not built by this test.

For normal PUB/SUB operation, start consumers first in separate terminals:

```powershell
# 1. C++ SG-4 (its optional SG-5 example consumer can run first)
.\build\attendance_tracker.exe ipc --config sg4_tracking\config\default.json --output sg4_tracking\output\live_tracks.jsonl

# 2. SG-3; wait for "SG-3 ready" before starting the upstream producer
.\.venv\Scripts\python.exe -m sg3_recognition serve --gallery sg3_face_recognition\output\samples\demo_gallery.sqlite --publish --output sg3_face_recognition\output\live.jsonl --audit sg3_face_recognition\output\live_audit.jsonl

# 3. SG-2
.\.venv\Scripts\python.exe -m sg2_face_quality serve --publish

# 4. SG-1; use a local video or explicitly request a webcam with --camera 0
.\.venv\Scripts\python.exe -m sg1_face_detection detect --source path\to\classroom.mp4 --publish --max-faces 256
```

SG-1 publishes on **5501**, SG-2 on **5502**, SG-3 on **5555**, and SG-4 on **5556**. PUB/SUB can drop startup/backlog messages. SG-3 reports gaps and rejects duplicate/out-of-order frames or a camera stream change. Use one SG-1/2/3/4 process chain per camera. The schemas permit up to 4,096 observations, but SG-3 and SG-4 default to **256 per frame**; configure their limits and SG-1's cap together for a larger scene.

For PUSH/PULL, SG-1/SG-2 producers bind and SG-2/SG-3 consumers connect. SG-3 PUSH **connects** to SG-4 PULL, which binds. SG-4 PUSH binds for the final consumer. SG-3 `--input-role` and `--output-role` make these choices explicit for other integrations. The test harness uses these exact roles.

## Enrollment without coupling detection into SG-3

Create good reference faces through SG-1 and SG-2 first. Use SG-2 archive mode to retain accepted RGB `.npy` files. Explicitly select the correct student and face; a detection is not an identity label:

```powershell
.\.venv\Scripts\python.exe sg3_face_recognition\tools\prepare_enrollment.py --input-jsonl path\sg2.jsonl --artifact-root path\sg2_faces --frame-id 0 --face-index 2 --student-id NUST-YOUR-ID --output-dir sg3_face_recognition\data\references
```

The command prints a manifest path. It rejects mock, rejected, expired, out-of-root or incompatible input, copies the approved RGB alignment, and preserves provenance. Enroll that manifest:

```powershell
.\.venv\Scripts\python.exe -m sg3_recognition enroll --gallery sg3_face_recognition\data\students.sqlite --manifest path\printed_manifest.jsonl --image-root sg3_face_recognition\data\references
.\.venv\Scripts\python.exe -m sg3_recognition inspect-gallery --gallery sg3_face_recognition\data\students.sqlite
.\.venv\Scripts\python.exe -m sg3_recognition remove-student --gallery sg3_face_recognition\data\students.sqlite --student-id NUST-YOUR-ID
```

Manifest JSONL rows have `student_id`, `aligned_rgb` (an already aligned uint8 **RGB** HWC `.npy` path), and optional `sample_id`. IDs are explicit strings, at most 128 UTF-8 bytes; `UNKNOWN` is reserved. Multiple labeled references are averaged and L2-normalized into one centroid per student. Sample upserts are idempotent. Transactions roll back invalid/incompatible enrollment; limits are 4,096 students, 8,192 samples total, and 32 samples per student. No live auto-enrollment is implemented.

The database stores normalized embeddings, source checksums and the exact model/preprocessing/aggregation contract. Changing a model or normalization requires a new database and re-enrollment. A running recognizer holds a frozen gallery snapshot; enrollment/deletion changes take effect after restarting the recognition/tracking session. Restart SG-4 too to clear its prior identity votes. Gallery changes require new threshold validation. Raw reference images remain in the explicitly selected local directory.

## Matching and evaluation

`configs/default.json` contains provisional threshold **0.65**, runner-up margin **0.08**, batch cap **8**, CPU threads **2**, tensor preload cap **128 MiB**, and mock-input blocking. The quality score is passed unchanged and does not replace cosine similarity. SG-4 currently accepts votes with quality ≥0.5 and similarity ≥0.65; adjust both modules deliberately when calibrating a lower recognition threshold. Optional `appearance` embeddings help SG-4 associate crossings; `emit_appearance: false` disables them.

Evaluation manifests use the same aligned RGB format, with `student_id: null` for explicitly unenrolled people. Keep reference, calibration and final test images separate. Exact enrollment-file overlap is rejected by default; transformed/correlated references still require dataset review. Demo brightness probes intentionally share one portrait and are not independent camera validation.

```powershell
.\.venv\Scripts\python.exe -m sg3_recognition evaluate --gallery path\students.sqlite --manifest path\held_out.jsonl --image-root path\probes --report path\evaluation.json
.\.venv\Scripts\python.exe -m sg3_recognition calibrate --gallery path\students.sqlite --manifest path\calibration.jsonl --image-root path\probes --report path\calibration_report.json
```

Reports contain FPIR, FNIR, wrong known matches, raw cosine scores, a sample-size uncertainty bound, model/gallery fingerprints and image checksums. Calibration proposes a threshold above excluded observed impostor scores, with the configured threshold as a conservative floor; it does not automatically mark deployment validated or change live policy. Evaluate the proposed threshold on a disjoint held-out set and camera conditions before updating config. A finite zero-error test cannot prove universal 100% rejection.

## Offline replay, leases and profiling

```powershell
.\.venv\Scripts\python.exe -m sg3_recognition process --gallery path\students.sqlite --input-jsonl path\sg2.jsonl --artifact-root path\sg2_faces --output path\sg3.jsonl --audit path\audit.jsonl
.\build\attendance_tracker.exe replay --input path\sg3.jsonl --output path\tracks.jsonl
```

Only SG-2 normalized tensors are required; SG-1/SG-2 need not be running, and SG-3 does not reload original video frames. Archived artifacts permit replay; live paths expire. Accepted tensors are copied before batch inference, with a bounded per-message preload budget. Expired/missing tensors yield a skipped identity and a diagnostic error, preserving the box. Invalid tensors/model profiles fail explicitly. Consumers never delete producer files.

HWM limits and file leases are separate. A queued JSON message does not extend its tensor lifetime. Slow consumers can still miss live files; the first street run exposed this, and subsequent optimized four-module runs passed actual two-second leases. Measure capture-to-recognition age and throughput on the target hardware. Increase an explicit SG-2 retention budget or use bounded archives for offline checks; neither proves camera-rate processing.

`--profile` logs per-frame mean inference/load/matching/processing and bounded-window receive-to-publish percentiles. Audit logs retain individual batch timings. These SG-3 times exclude SG-1/SG-2 processing and SG-4 tracking; they are not capture-to-attendance latency. For a separate warm embedding benchmark:

```powershell
.\.venv\Scripts\python.exe sg3_face_recognition\tools\benchmark.py --aligned-rgb sg3_face_recognition\output\samples\demo_known.npy --report sg3_face_recognition\output\cpu_benchmark.json
```

The [Jetson checklist](docs/JETSON_DEPLOYMENT_TODO.md) covers target TensorRT build/inference, FP16 numerical comparisons, concurrent memory/thermal measurements and real classroom enrollment/calibration.
