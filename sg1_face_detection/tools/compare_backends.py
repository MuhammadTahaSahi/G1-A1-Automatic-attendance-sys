"""Check that SCRFD on the Jetson GPU (TensorRT) gives the same faces as on the CPU.

Runs the CPU (ONNX Runtime) and GPU (TensorRT engine) detectors on the SAME
frames with the SAME settings, matches their boxes, and times both. Run it
once for the FP32 engine and once for the FP16 engine.

Examples (on the Jetson, from the sg1_face_detection folder):
    python tools/compare_backends.py --images test_images --engine assets/scrfd_2.5g_fp32.engine
    python tools/compare_backends.py --video class_video.mp4 --max-frames 200 --engine assets/scrfd_2.5g_fp16.engine

Laptop dry run (no GPU): --simulate-fixed 1088 1920 runs the CPU model through
the same fixed-shape padding the engine uses, to test the padding logic only.
It is NOT a GPU measurement.
"""
from __future__ import annotations
import argparse
import json
import os
import platform
from pathlib import Path
import statistics
import sys
import time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sg1_face_detection.evaluation import iou  # noqa: E402
from sg1_face_detection.model import DEFAULT_SCRFD_ENGINE, DEFAULT_SCRFD_MODEL  # noqa: E402
from sg1_face_detection.scrfd import ScrfdConfig, ScrfdDetector, prepare_input  # noqa: E402
from sg1_face_detection.tensorrt_backend import EngineShapeError, fit_blob, target_shape  # noqa: E402

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def memory_mb():
    """Resident memory of this process in MB (None if it cannot be read)."""
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except ImportError:
        try:
            import resource  # Linux / Jetson
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3
        except ImportError:
            return None


class SimulatedFixedEngine:
    """CPU stand-in for a fixed-shape engine: same padding, ONNX Runtime math."""

    def __init__(self, session, input_name, height, width):
        self.session, self.input_name, self.min_hw = session, input_name, (height, width)
        self.max_hw = self.min_hw

    def fits(self, height, width):
        try:
            target_shape(height, width, self.min_hw, self.max_hw)
            return True
        except EngineShapeError:
            return False

    def run(self, blob):
        height, width = target_shape(blob.shape[2], blob.shape[3], self.min_hw, self.max_hw)
        tensor = fit_blob(blob, height, width)
        return self.session.run(None, {self.input_name: tensor}), height, width

    def describe(self):
        return {"engine": "SIMULATED on CPU (padding test only)", "shape": "fixed",
                "min_input_hw": list(self.min_hw), "max_input_hw": list(self.max_hw), "precision": "fp32 (CPU)"}


def load_frames(args):
    frames = []
    if args.images:
        for path in sorted(args.images.iterdir()):
            if path.suffix.lower() in IMAGE_TYPES:
                image = cv2.imread(str(path))
                if image is not None:
                    frames.append((path.name, image))
    if args.video:
        capture = cv2.VideoCapture(str(args.video))
        index = 0
        while len([f for f in frames if f[0].startswith("frame_")]) < args.max_frames:
            ok, image = capture.read()
            if not ok:
                break
            if index % args.stride == 0:
                frames.append((f"frame_{index:05d}", image))
            index += 1
        capture.release()
    if not frames:
        raise SystemExit("No readable frames. Pass --images FOLDER and/or --video FILE.")
    return frames


def match(cpu_faces, gpu_faces, iou_min):
    """Greedy one-to-one matching by IoU (best pairs first)."""
    pairs = sorted(((iou(c.bbox, g.bbox), i, j) for i, c in enumerate(cpu_faces) for j, g in enumerate(gpu_faces)),
                   reverse=True)
    used_c, used_g, matched = set(), set(), []
    for overlap, i, j in pairs:
        if overlap < iou_min:
            break
        if i not in used_c and j not in used_g:
            used_c.add(i)
            used_g.add(j)
            matched.append((overlap, cpu_faces[i], gpu_faces[j]))
    missed = [f for i, f in enumerate(cpu_faces) if i not in used_c]
    extra = [f for j, f in enumerate(gpu_faces) if j not in used_g]
    return matched, missed, extra


def timed_detect(detector, image, runs):
    detector.detect(image)  # warm-up (first GPU call is slow)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        faces = detector.detect(image)
        times.append((time.perf_counter() - start) * 1000)
    return faces, times


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, help="Folder of test images")
    p.add_argument("--video", type=Path, help="Test video")
    p.add_argument("--max-frames", type=int, default=100, help="Video frames to test")
    p.add_argument("--stride", type=int, default=5, help="Use every Nth video frame")
    p.add_argument("--model", type=Path, default=DEFAULT_SCRFD_MODEL)
    p.add_argument("--engine", type=Path, default=DEFAULT_SCRFD_ENGINE)
    p.add_argument("--simulate-fixed", type=int, nargs=2, metavar=("H", "W"),
                   help="Laptop dry run: CPU model with fixed-engine padding instead of TensorRT")
    p.add_argument("--runs", type=int, default=5, help="Timed runs per frame, after 1 warm-up")
    p.add_argument("--input-long-side", type=int, default=1920)
    p.add_argument("--score-threshold", type=float, default=.5)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--iou-min", type=float, default=.9, help="Boxes overlapping at least this much count as the same face")
    p.add_argument("--conf-tol", type=float, default=.02, help="Allowed confidence difference (FP16 rounding)")
    p.add_argument("--output", type=Path, help="JSON report path")
    args = p.parse_args()
    if args.runs < 1 or args.max_frames < 1 or args.stride < 1:
        p.error("--runs, --max-frames and --stride must be at least 1")

    config = ScrfdConfig(score_threshold=args.score_threshold, input_long_side=args.input_long_side, threads=args.threads)
    cv2.setNumThreads(args.threads)
    frames = load_frames(args)
    memory = {"start_mb": memory_mb()}
    cpu = ScrfdDetector(args.model, config, backend="cpu")
    memory["after_cpu_load_mb"] = memory_mb()
    if args.simulate_fixed:
        gpu = ScrfdDetector(args.model, config, backend="cpu")
        gpu._trt = SimulatedFixedEngine(gpu.session, gpu.input_name, *args.simulate_fixed)
        gpu.backend_info.update(requested="tensorrt", active="simulated", tensorrt=gpu._trt.describe())
        label = "SIM"
    else:
        gpu = ScrfdDetector(args.model, config, backend="tensorrt", engine=args.engine)
        label = "GPU"
    memory["after_gpu_load_mb"] = memory_mb()

    rows, cpu_times, gpu_times = [], [], []
    totals = {"cpu_faces": 0, "gpu_faces": 0, "matched": 0, "missed_on_gpu": 0, "extra_on_gpu": 0,
              "borderline_unmatched": 0, "cpu_fallback_frames": 0}
    worst_iou, worst_conf, worst_px = 1.0, 0.0, 0.0
    for name, image in frames:
        cpu_faces, ct = timed_detect(cpu, image, args.runs)
        gpu_faces, gt = timed_detect(gpu, image, args.runs)
        if gpu.last_stats.get("cpu_calls"):
            totals["cpu_fallback_frames"] += 1
        cpu_times += ct
        gpu_times += gt
        matched, missed, extra = match(cpu_faces, gpu_faces, args.iou_min)
        # A face that one backend keeps just above the threshold and the other
        # drops just below it is FP16 rounding, not a real disagreement.
        edge = args.score_threshold + args.conf_tol
        borderline = sum(1 for f in missed + extra if f.confidence < edge)
        conf_diff = max((abs(c.confidence - g.confidence) for _, c, g in matched), default=0.0)
        px_diff = max((max(abs(a - b) for a, b in zip(c.bbox, g.bbox)) for _, c, g in matched), default=0.0)
        low_iou = min((o for o, _, _ in matched), default=1.0)
        worst_iou, worst_conf, worst_px = min(worst_iou, low_iou), max(worst_conf, conf_diff), max(worst_px, px_diff)
        totals["cpu_faces"] += len(cpu_faces)
        totals["gpu_faces"] += len(gpu_faces)
        totals["matched"] += len(matched)
        totals["missed_on_gpu"] += len(missed)
        totals["extra_on_gpu"] += len(extra)
        totals["borderline_unmatched"] += borderline
        rows.append({"frame": name, "size": [image.shape[1], image.shape[0]], "cpu_faces": len(cpu_faces),
                     "gpu_faces": len(gpu_faces), "matched": len(matched), "missed_on_gpu": len(missed),
                     "extra_on_gpu": len(extra), "borderline_unmatched": borderline,
                     "min_iou": round(low_iou, 4), "max_conf_diff": round(conf_diff, 4), "max_box_px_diff": round(px_diff, 2),
                     "cpu_ms_p50": round(statistics.median(ct), 2), "gpu_ms_p50": round(statistics.median(gt), 2)})
    memory["peak_or_final_mb"] = memory_mb()

    real_disagreements = totals["missed_on_gpu"] + totals["extra_on_gpu"] - totals["borderline_unmatched"]
    passed = real_disagreements == 0 and worst_conf <= args.conf_tol
    cpu_p50, gpu_p50 = statistics.median(cpu_times), statistics.median(gpu_times)
    report = {
        "module": "SG1", "test": "TensorRT vs CPU output agreement",
        "status": "passed" if passed else "check_differences",
        "hardware": {"machine": platform.machine(), "platform": platform.platform(), "processor": platform.processor()},
        "gpu_backend": gpu.backend_info, "config": {"input_long_side": args.input_long_side,
                                                   "score_threshold": args.score_threshold, "threads": args.threads},
        "tolerances": {"iou_min": args.iou_min, "conf_tol": args.conf_tol},
        "frames": len(frames), "totals": totals, "real_disagreements": real_disagreements,
        "worst": {"min_iou": round(worst_iou, 4), "max_conf_diff": round(worst_conf, 4), "max_box_px_diff": round(worst_px, 2)},
        "latency_ms_p50": {"cpu": round(cpu_p50, 2), "gpu": round(gpu_p50, 2)},
        "fps_from_p50": {"cpu": round(1000 / cpu_p50, 1), "gpu": round(1000 / gpu_p50, 1)},
        "speedup": round(cpu_p50 / gpu_p50, 2),
        "process_memory_mb": {k: (round(v, 1) if v is not None else None) for k, v in memory.items()},
        "memory_note": "Process RAM only. On the Jetson, GPU memory is shared with the CPU: also record tegrastats.",
        "timing_note": "detect() time per frame: preprocessing + inference + decoding + NMS, after one warm-up.",
        "per_frame": rows,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n{'Frame':<16}{'CPU':>5}{label:>5}{'Match':>7}{'Miss':>6}{'Extra':>6}{'minIoU':>8}{'dConf':>7}"
          f"{'CPU ms':>8}{label + ' ms':>8}")
    for r in rows:
        print(f"{r['frame'][:15]:<16}{r['cpu_faces']:>5}{r['gpu_faces']:>5}{r['matched']:>7}{r['missed_on_gpu']:>6}"
              f"{r['extra_on_gpu']:>6}{r['min_iou']:>8.3f}{r['max_conf_diff']:>7.3f}{r['cpu_ms_p50']:>8.1f}{r['gpu_ms_p50']:>8.1f}")
    print(f"\nFaces: CPU {totals['cpu_faces']}, {label} {totals['gpu_faces']}, matched {totals['matched']}, "
          f"real disagreements {real_disagreements} (borderline {totals['borderline_unmatched']})")
    print(f"Worst: IoU {worst_iou:.3f}, confidence diff {worst_conf:.4f}, box diff {worst_px:.1f} px")
    print(f"Latency p50: CPU {cpu_p50:.1f} ms ({1000/cpu_p50:.1f} FPS), {label} {gpu_p50:.1f} ms "
          f"({1000/gpu_p50:.1f} FPS), speedup x{cpu_p50/gpu_p50:.2f}")
    engine_info = gpu.backend_info.get("tensorrt") or {}
    if engine_info.get("shape") == "fixed":
        blob_h, blob_w = prepare_input(frames[0][1], args.input_long_side)[0].shape[2:]
        eng_h, eng_w = engine_info["max_input_hw"]
        if blob_h * blob_w < 0.6 * eng_h * eng_w:
            print(f"Tip: these frames need only {blob_h}x{blob_w}, but the engine is {eng_h}x{eng_w}, so most of "
                  f"the GPU work is on padding. For this camera, build the engine with: "
                  f"tools/build_scrfd_tensorrt.py --height {blob_h} --width {blob_w}")
    if totals["cpu_fallback_frames"]:
        print(f"Note: {totals['cpu_fallback_frames']} frames did not fit the engine and ran on the CPU.")
    print(f"Result: {report['status'].upper()}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
