# SG2 Lab 11 - root-layout integration (2 December 2026)

Owners: Muhammad Taha and Abdul Rehman. Target: Jetson Orin Nano 8GB.
SG2 remains CPU-based. SG1/SG3 TensorRT work is independent of the V1 wire format.

## What changed

- Uses root `sg2_face_quality/`; no production import from `modules/`.
- Preserves the current main Standard algorithm/defaults. Only CLI additions are an opt-in recovery switch and profile label. Recovery is an alternative with wider pose limits, not an automatic fallback.
- Moves native saved-input demo and 33-check runner inside this module's `lab11/`.
- Adds real-recording profiling with downstream SG3 schema validation, scoped latency, peak Linux process RSS and optional human-label accuracy. Mock detector messages are refused by this profiler.
- Current SG1 output / SG2 input and SG2 output / SG3 input schemas were read from GitHub main and match exactly as JSON. Main inspected: 847d728677a39f207c8a2f44e9d67b8bd53a3f03.

## Directly on the Orin: setup

Run from the team's repository root. Preserve the installed JetPack/OpenCV environment.

```bash
python3 --version  # this source needs Python >= 3.10; stop if older
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -c 'import cv2,numpy; print(cv2.__version__, numpy.__version__)'
python -m pip install pyzmq jsonschema 'setuptools>=68'
python -m pip install --no-deps -e sg2_face_quality
python -m sg2_face_quality download-model
python sg2_face_quality/lab11/run_quality_checks.py --output-dir sg2_face_quality/output/lab11_checks
```

If numpy/cv2 is missing, ask SG6 to provision the intended compatible stack. Do not blindly replace JetPack OpenCV with a pip wheel. Package metadata retains the inherited >=4.10 OpenCV requirement; the no-deps install deliberately preserves the board stack for explicit validation. A lower installed version is not a tested supported stack. Record any package-version exception before proceeding.

## Live launch and shared files

Start SG3 first (their actual consumer), SG2 second, SG1 last. Same filesystem namespace is required, even with TCP sockets. Both SG1 and SG2 must use the same frame directory; SG3 must read SG2's artifact directory.

```bash
python -m sg2_face_quality serve --mode quality --publish --input-endpoint tcp://127.0.0.1:5501 --output-endpoint tcp://127.0.0.1:5502 --frame-root /dev/shm/attendance_sg1_frames --artifact-dir /dev/shm/attendance_sg2_faces --retention-seconds 2 --threads 2 --profile sg2_face_quality/output/jetson_live.json
```

Use this Standard baseline initially. Optional `--camera-recovery` changes policy and must be separately approved/tested with SG3. Rejected faces remain in V1 with null artifacts. SG3 must not attempt recognition on them. Consumers must read files before expiry. Increase retention only after measuring queue delay and memory; do not claim a larger queue fixes insufficient throughput.

## Compare two real-data algorithms on the board

Get SG1's archived V1 JSONL plus immutable original BGR uint8 NPY frames on the same board, with retained (`expires_at_unix_ms: null`) descriptors. Paths must resolve locally under FRAME_ROOT. Run each algorithm in a separate process on exactly the same recording.

```bash
python sg2_face_quality/lab11/profile_replay.py --input-jsonl INPUT/sg1.jsonl --frame-root FRAME_ROOT --algorithm standard --sg3-schema sg3_face_recognition/sg3_recognition/schemas/input.schema.json --output-dir RESULTS/standard
python sg2_face_quality/lab11/profile_replay.py --input-jsonl INPUT/sg1.jsonl --frame-root FRAME_ROOT --algorithm recovery --sg3-schema sg3_face_recognition/sg3_recognition/schemas/input.schema.json --output-dir RESULTS/recovery
```

Use new output directories each run. On a different machine, deliberately regenerate descriptor paths for the copied archived frames; do not merely replay expired live paths. `prepare_saved_inputs.py` can convert real local case manifests into a new archived replay, but supplied boxes are not proof of actual SG1 runtime integration. `--labels labels.json` accepts human usability labels by stream_id/frame_id/face_index. Accuracy is null without labels. Compare confusion, coverage and errors; acceptance is not accuracy.

Profiler scope: load/validate/process/store, includes first inference, excludes detector, recognizer and camera waits. Peak RSS covers this entire process, not GPU memory. Profile SG1/SG3 and full pipeline separately. SG6 should retain `tegrastats`, `nvpmodel -q`, JetPack/CUDA/TensorRT versions and the exact command/input conditions. Do not present Windows checks as Jetson results.

## Exact boundary and failure behavior

SG1 publishes V1 JSON over ZMQ PUB (SG2 SUB connects 5501), one original frame descriptor and original-coordinate `[x,y,width,height]` boxes/confidences. The current schema does not accept landmarks, backend, track ID or identity additions. Keep detector.name `scrfd` for CPU or TensorRT; record backend/FP16 in a separate profile.

SG2 publishes V1 PUB 5502: unchanged stream/frame/time/box provenance; independent quality and accepted/rejected flags; rejected faces retain reasons and null artifacts. Accepted RGB HWC uint8 [112,112,3] and float32 RGB CHW [3,112,112], normalized `(pixel-127.5)/127.5`, have absolute paths and leases. These are normalized pixels, not embeddings. SG3 may adapt its model reader; any future format change needs a coordinated new contract, not silent V1 fields.

A valid readable frame with faces=[] returns a valid empty SG2 message. Missing/expired/corrupt frame data yields frame_unavailable, explicit rejection reasons and no tensor. Malformed JSON, invalid schema, out-of-bounds boxes or duplicate/out-of-order input cause CLI error/exit 1, not a fabricated valid observation. Missing model is a startup failure. Failure correctness probes may be synthetic; Lab 11 algorithm performance/accuracy must use real footage and labels.

## Lab 11 evidence still required

Record input provenance, unique sessions vs repeated observations, camera dimensions/light/pose, both results, three human-confirmed wrong outputs with fixes, technical failures and the final choice. Existing 43-observation saved-input run is small/correlated and lacks independent usability truth. It cannot supply three proven quality mistakes or measured Jetson accuracy. Do not fabricate them.

Both members must make and understand their own genuine commits. No automated commit is presented as both members' contribution. AI use: ChatGPT/Codex assisted implementation, migration and verification; OpenCV/YuNet/NumPy/PyZMQ/jsonschema retain their licenses. The pinned YuNet license is packaged with the module.
