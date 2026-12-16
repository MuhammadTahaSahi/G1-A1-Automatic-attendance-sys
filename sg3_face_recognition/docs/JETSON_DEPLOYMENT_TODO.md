# SG-3 deployment tasks — Jetson Orin Nano 8GB

- [x] Compact pretrained recognition model available in ONNX format; pinned provenance/checksums.
- [x] Explicit SG-2 normalization/model contract; transactional enrollment with compatibility checks.
- [x] Batched CPU baseline and per-frame/per-batch latency measurements.
- [x] `tools/build_tensorrt.py` prepares target-local FP16 engine compilation with batch profiles 1 / 4 / 8; dry run verified.
- [ ] Record actual Orin SKU, JetPack, CUDA, TensorRT, power/clocks and memory budget.
- [ ] Build the engine on that GPU/SDK. Check the installed `trtexec` precision flags; strongly typed versions may need a converted FP16 graph.
- [ ] Verify [ONNX Runtime provider selection](../README.md#choose-an-onnx-runtime-provider) and actual GPU inference on Jetson. The TensorRT execution provider and a standalone trtexec engine are separate deployment paths.
- [ ] Use CUDA event timing/synchronization to measure target inference correctly, including separately measured copies and wrapper overhead.
- [ ] Compare raw heads/normalized embeddings/cosine decisions with the FP32 ONNX baseline over batch sizes 1..8 and representative faces. Recalibrate after precision/model changes.
- [ ] Run SG-1 detection, SG-2 CPU quality, SG-3 recognition and SG-4 CPU tracking concurrently. Measure sustained throughput, capture-to-recognition age, lost frames/files, GPU/CPU memory and thermals under the 8GB budget.
- [ ] Tune batch, queues, file lease/quota budgets and camera resolution from these measurements. Each accepted face must be serviced within the actual system budget; Windows clips do not prove this.
- [ ] Complete real labeled enrollment, independent known/unknown validation, camera/pose/quality calibration and deployment model-rights review.

Prepare on Windows:

```powershell
.\.venv\Scripts\python.exe sg3_face_recognition\tools\build_tensorrt.py --dry-run --report sg3_face_recognition\output\jetson_build_plan.json
```

Build on the actual Jetson after compatible SDK/dependencies are installed:

```bash
python3 sg3_face_recognition/tools/build_tensorrt.py --precision fp16 --max-batch 8
```

Retain the build versions/profiles and model license/provenance. Do not label the deployment complete until real engine inference and numerical/system tests pass. SG-1 has its own [deployment checklist](../../sg1_face_detection/docs/JETSON_DEPLOYMENT_TODO.md).
