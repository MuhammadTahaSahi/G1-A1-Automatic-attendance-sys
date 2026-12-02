# SG-1 deployment tasks — Jetson Orin Nano 8GB

Requested on 4 October 2026. This file preserves the deferred GPU work while SG-2 is built.

## Actual Jetson setup check — 28 October 2026

The current machine identifies as an **NVIDIA Jetson Orin Nano Developer Kit**,
not the older Jetson Nano. It runs Ubuntu 24.04.4, L4T R39.2 / JetPack 7.2,
kernel `6.8.12-1021-tegra`, CUDA 13.2, TensorRT 10.16.2.10 and 15 W mode.
A fresh ARM64 Release build, CPU Python environment, both checksum-pinned SG1
models, CTest, SG5 tests and the synthetic SG4 IPC demo were completed. See
[the dependency record](../../Dependencies.txt) and
[hardware diagnostic](../../Hardware_testing/camera_face_detection.py).

This did **not** complete GPU or camera deployment. `trtexec`, `nvidia-smi` and
Argus reported `NvRmGpuLibOpen failed`, CUDA status 100 / no CUDA-capable device.
No `/dev/video*` node existed; the bounded Argus probe captured zero frames and
crashed inside the NVIDIA camera stack before timing out. The pip OpenCV wheel
has V4L2 but no GStreamer support. Resolve GPU device/driver exposure and attach
or configure the intended camera before building an engine or measuring camera,
TensorRT, thermal or full-pipeline throughput.

- [x] SCRFD-2.5G weights are already exported to ONNX: `assets/scrfd_2.5g_dynamic.onnx`.
- [x] Pin model provenance/checksums; repair output shape metadata without changing weights.
- [x] Add `tools/build_scrfd_tensorrt.py` to validate the nine heads and prepare `trtexec` compilation.
- [ ] On the actual Orin Nano, record JetPack, CUDA, TensorRT, power mode, clocks, camera size, and GPU memory use.
- [ ] Build the TensorRT engine on that Jetson. Do not copy an engine built for a different GPU/SDK.
- [x] Implement the TensorRT runtime adapter behind an explicit SG-1 backend option (`--backend cpu|tensorrt|auto`, `sg1_face_detection/tensorrt_backend.py`). CPU ONNX stays the default. *Written and unit-tested on a laptop; not yet run on the Jetson GPU.*
- [x] Reuse SCRFD's exact RGB preprocessing, stride padding, head ordering, decoding, original coordinate mapping, and global NMS. A fixed 1088×1920 profile needs a fixed-shape preparation path, including portrait handling; never feed a mismatched tensor. *Done: CPU and GPU share `prepare_input`/`decode_heads`/NMS; smaller frames are padded with SCRFD's own zero-pixel value; frames that do not fit a fixed engine fall back to CPU in `auto` mode and raise an error in `tensorrt` mode. Padding checked on a laptop with `compare_backends.py --simulate-fixed`.*
- [ ] Test raw TensorRT heads and decoded boxes against the ONNX baseline on blank, portrait, classroom, masks, tiny faces, edge faces, and the saved review cases. Measure FP16 differences; do not accept a speedup that silently increases misses. *Tool ready: `tools/compare_backends.py` (see [TENSORRT_GPU.md](TENSORRT_GPU.md)); run it on the Jetson.*
- [ ] Run SG-1, SG-2, and later SG-3 concurrently. Measure capture-to-publish, sustained camera FPS, frame loss, process/GPU memory, thermals and power under sustained load.
- [ ] Tune resolution, profiles, refinement/tiling and thread budgets to share the 8GB memory budget. Keep SG-2 statistical/alignment math on CPU.
- [ ] Record results and update the deployment status only after actual engine inference and tests pass.

## Prepare here, build on Jetson

Windows dry run (does not create an engine):

```powershell
.\.venv\Scripts\python.exe sg1_face_detection\tools\build_scrfd_tensorrt.py --dry-run --report sg1_face_detection\output\jetson_build_plan.json
```

On the Jetson after installing the compatible SDK and module dependencies:

```bash
python3 sg1_face_detection/tools/build_scrfd_tensorrt.py --precision fp16
```

The helper generates explicit min/opt/max shapes for input `input.1`. The default fixed landscape profile is **1×3×1088×1920**: 1080 source rows plus eight padding rows. Optional `--dynamic` spans 32×32 to a square maximum and covers crop sizes/orientations, with additional optimization/memory cost. Verify the installed SDK's flags: TensorRT releases with strong typing may need an FP16 ONNX conversion instead of `--fp16`.

The [NVIDIA trtexec documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html) describes dynamic shape profiles and engine building. The current SG-1 CLI still uses ONNX Runtime CPU; a generated command or dry run is not GPU inference validation. No PyTorch export is needed for the already available ONNX weights. If weights are retrained later, export and validate that new model before rebuilding the engine.
