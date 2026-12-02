# SG-1 on the Jetson GPU (TensorRT)

SCRFD can now run on the **CPU** (ONNX Runtime, the default) or on the **Jetson GPU** (TensorRT):

| `--backend` | What it does |
|---|---|
| `cpu` (default) | ONNX Runtime on the CPU. Laptops and the current Windows setup are unchanged. |
| `tensorrt` | TensorRT engine on the GPU. Stops with an error if the GPU or engine is not available. Use this for measurements, so a silent CPU run can't be reported as a GPU result. |
| `auto` | GPU if the engine loads, otherwise CPU, with the reason printed. Also uses the CPU for any frame that doesn't fit the engine. Use this for the live attendance system. |

Preprocessing, box decoding and NMS are the same code for both backends (`scrfd.py`). Only the neural-network step changes (`tensorrt_backend.py`). The V1 output sent to SG-2 does not change. The backend used is recorded in the `--profile` report under `"backend"`.

**Status:** the code is unit-tested on a laptop, and the engine padding was checked against the CPU on real images (`--simulate-fixed`). It has **not yet run on the Jetson GPU**: that needs SG-6 to fix the GPU access error from 28 Oct first.

## Before you start (SG-6 checks)

```bash
tegrastats            # GPU (GR3D) line must appear
/usr/src/tensorrt/bin/trtexec --help | head -3   # must print, not "NvRmGpuLibOpen failed"
python3 -c "import tensorrt; print(tensorrt.__version__)"
```

If `import tensorrt` fails inside your virtual environment, recreate it with `python3 -m venv --system-site-packages .venv`. JetPack installs TensorRT's Python package system-wide.

## Steps on the Jetson

Run from the `sg1_face_detection` folder.

**1. Install the one extra package**

```bash
pip install -r requirements-jetson.txt
```

**2. Build the engines on the Jetson itself** (an engine only works on the GPU and TensorRT version it was built on)

Pick the size from your camera. The input is the frame scaled so its long side is at most `--input-long-side`, then rounded up to a multiple of 32:

| Camera | `--height --width` |
|---|---|
| CR #28 CCTV, 848×478 | `--height 480 --width 864` |
| 1080p USB camera, 1920×1080 | `--height 1088 --width 1920` (default) |

```bash
python tools/build_scrfd_tensorrt.py --height 480 --width 864 --precision fp32 --output assets/scrfd_2.5g_fp32.engine
python tools/build_scrfd_tensorrt.py --height 480 --width 864 --precision fp16 --output assets/scrfd_2.5g_fp16.engine
```

Building takes a few minutes. Each build also writes `<engine>.engine.json` with the command and precision.

Why the size matters: a smaller frame is padded up to the engine size, and the GPU processes the padding too. An 848×478 frame in a 1088×1920 engine is about 80% padding, so most of the GPU work would be wasted. `compare_backends.py` prints a tip when this happens.

**3. Check that GPU output matches CPU output, for FP32 and FP16**

```bash
python tools/compare_backends.py --images test_images --engine assets/scrfd_2.5g_fp32.engine --output output/gpu_check_fp32.json
python tools/compare_backends.py --images test_images --engine assets/scrfd_2.5g_fp16.engine --output output/gpu_check_fp16.json
python tools/compare_backends.py --video class_video.mp4 --max-frames 100 --engine assets/scrfd_2.5g_fp16.engine --output output/gpu_check_fp16_video.json
```

For every frame it lists the faces found on CPU and GPU, how many match, and the timing of both. It passes when:
- every CPU face has a GPU face overlapping it with **IoU ≥ 0.9** (and the other way round), and
- confidences differ by at most **0.02**.

A face sitting right at the 0.5 threshold can be kept by one backend and dropped by the other because of FP16 rounding. These are counted as **borderline**, not as failures.

**4. Measure the full SG-1 run on the GPU**

```bash
python tools/test_source.py --source class_video.mp4 --max-frames 0 --backend tensorrt --engine assets/scrfd_2.5g_fp16.engine --output-dir output/classroom_tests/class_scrfd_trt
```

Leave `tegrastats` running in a second terminal and save its output: it shows GPU load, shared memory use and temperature. Also record `nvpmodel -q` (power mode).

## What to put in the report

| | CPU (Jetson) | GPU FP32 | GPU FP16 |
|---|---|---|---|
| Latency p50 (ms) | | | |
| FPS | | | |
| Faces matched with CPU | — | | |
| Worst IoU / confidence difference | — | | |
| Memory (process + tegrastats) | | | |

Also state: JetPack, CUDA and TensorRT versions, power mode, engine input size, and the test frames used.

## Common errors

| Error | Cause | Fix |
|---|---|---|
| `TensorRT could not load the engine` | Engine built on another machine or TensorRT version | Rebuild it on this Jetson |
| `No module named 'tensorrt'` inside the venv | venv cannot see JetPack's system packages | `python3 -m venv --system-site-packages .venv` |
| `cuda-python is not installed` | Missing package | `pip install -r requirements-jetson.txt` |
| `input HxW does not fit the TensorRT engine` | Frame larger than the engine (e.g. portrait) | Use `--backend auto`, lower `--input-long-side`, or build with `--dynamic` |
| `NvRmGpuLibOpen failed` / CUDA error 100 | GPU not visible to the OS/user | SG-6: check driver, `video`/`render` groups, reflash |
