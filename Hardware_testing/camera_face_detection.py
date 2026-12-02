#!/usr/bin/env python3
"""Bounded Jetson camera and SG1 face-detector diagnostic.

The default run opens V4L2 camera index 0, processes a finite number of frames,
and writes aggregate operational evidence only. It never saves source frames or
face crops unless --save-preview is explicitly supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

from sg1_face_detection.detector import DetectorConfig, YuNetDetector
from sg1_face_detection.model import DEFAULT_MODEL, DEFAULT_SCRFD_MODEL
from sg1_face_detection.scrfd import ScrfdConfig, ScrfdDetector


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "Hardware_testing" / "output" / "camera_face_detection_report.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="V4L2/OpenCV camera index")
    parser.add_argument("--backend", choices=("auto", "v4l2", "gstreamer"), default="auto")
    parser.add_argument("--gstreamer-pipeline", help="Explicit CSI/USB GStreamer pipeline")
    parser.add_argument("--detector", choices=("yunet", "scrfd"), default="yunet")
    parser.add_argument("--model", type=Path, help="Override detector model path")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--max-read-failures", type=int, default=15)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--preview", action="store_true", help="Show a local preview; q stops early")
    parser.add_argument("--save-preview", type=Path, help="Explicitly save one annotated frame")
    args = parser.parse_args()
    if args.width < 1 or args.height < 1 or args.fps <= 0 or args.frames < 1:
        parser.error("width, height, fps and frames must be positive")
    if args.max_read_failures < 1:
        parser.error("max-read-failures must be positive")
    if args.backend == "gstreamer" and not args.gstreamer_pipeline:
        parser.error("--backend gstreamer requires --gstreamer-pipeline")
    return args


def inventory() -> dict:
    build = cv2.getBuildInformation()
    return {
        "video_devices": [str(path) for path in sorted(Path("/dev").glob("video*"))],
        "media_devices": [str(path) for path in sorted(Path("/dev").glob("media*"))],
        "nvargus_socket": Path("/tmp/argus_socket").exists(),
        "opencv_gstreamer": "GStreamer:                   YES" in build,
        "opencv_v4l2": "v4l/v4l2:                    YES" in build,
    }


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def make_detector(args: argparse.Namespace):
    if args.detector == "yunet":
        model = (args.model or DEFAULT_MODEL).resolve()
        return YuNetDetector(model, DetectorConfig(max_input_width=min(args.width, 1280))), model
    model = (args.model or DEFAULT_SCRFD_MODEL).resolve()
    long_side = min(1920, max(320, ((max(args.width, args.height) + 31) // 32) * 32))
    return ScrfdDetector(model, ScrfdConfig(input_long_side=long_side, threads=2)), model


def open_capture(args: argparse.Namespace) -> tuple[cv2.VideoCapture, str]:
    if args.gstreamer_pipeline:
        return cv2.VideoCapture(args.gstreamer_pipeline, cv2.CAP_GSTREAMER), "gstreamer"
    backend = cv2.CAP_V4L2 if args.backend in ("auto", "v4l2") else cv2.CAP_ANY
    capture = cv2.VideoCapture(args.camera, backend)
    if not capture.isOpened() and args.backend == "auto":
        capture.release()
        capture = cv2.VideoCapture(args.camera, cv2.CAP_ANY)
        backend_name = "opencv-any"
    else:
        backend_name = "v4l2" if backend == cv2.CAP_V4L2 else "opencv-any"
    if capture.isOpened():
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        capture.set(cv2.CAP_PROP_FPS, args.fps)
    return capture, backend_name


def percentile(values: list[float], value: float) -> float | None:
    return round(float(np.percentile(values, value)), 3) if values else None


def write_report(path: Path, report: dict) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    report = {
        "schema_version": 1,
        "status": "starting",
        "scope": "Jetson camera acquisition and SG1 detector operational check; not recognition or accuracy",
        "privacy": "Aggregate counts/timings only; no source frame or face crop saved by default",
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
        },
        "inventory": inventory(),
        "requested": {
            "camera": args.camera,
            "backend": args.backend,
            "gstreamer_pipeline": bool(args.gstreamer_pipeline),
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "frames": args.frames,
            "detector": args.detector,
        },
    }
    capture = None
    last_annotated = None
    try:
        detector, model = make_detector(args)
        report["detector"] = {
            "name": args.detector,
            "model": str(model.relative_to(ROOT)) if model.is_relative_to(ROOT) else str(model),
            "model_sha256": file_sha256(model),
            "provider": "OpenCV CPU" if args.detector == "yunet" else "ONNX Runtime CPU",
        }
        capture, backend_name = open_capture(args)
        report["camera_backend"] = backend_name
        if not capture.isOpened():
            report.update({
                "status": "camera_unavailable",
                "error": "Camera could not be opened. Check /dev/video*, ribbon/USB connection, permissions, and the selected backend.",
                "frames_read": 0,
            })
            return 2

        read_ms: list[float] = []
        inference_ms: list[float] = []
        face_counts: list[int] = []
        read_failures = 0
        resolution = None
        started = time.perf_counter()
        while len(face_counts) < args.frames and read_failures < args.max_read_failures:
            before_read = time.perf_counter()
            ok, frame = capture.read()
            read_ms.append((time.perf_counter() - before_read) * 1000)
            if not ok or frame is None or frame.size == 0:
                read_failures += 1
                continue
            read_failures = 0
            resolution = [int(frame.shape[1]), int(frame.shape[0])]
            before_inference = time.perf_counter()
            faces = detector.detect(frame)
            inference_ms.append((time.perf_counter() - before_inference) * 1000)
            face_counts.append(len(faces))
            if args.preview or args.save_preview:
                last_annotated = frame.copy()
                for face in faces:
                    x, y, width, height = (round(value) for value in face.bbox)
                    cv2.rectangle(last_annotated, (x, y), (x + width, y + height), (0, 255, 0), 2)
                    cv2.putText(last_annotated, f"face {face.confidence:.2f}", (x, max(18, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
            if args.preview:
                cv2.imshow("Jetson camera face diagnostic", last_annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        elapsed = time.perf_counter() - started
        if not face_counts:
            report.update({
                "status": "camera_read_failed",
                "error": "Camera opened but returned no usable frames.",
                "frames_read": 0,
                "read_failures": read_failures,
            })
            return 3
        if args.save_preview and last_annotated is not None:
            destination = args.save_preview.resolve()
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), last_annotated):
                raise RuntimeError(f"Could not save preview to {destination}")
            report["saved_preview"] = str(destination)
        report.update({
            "status": "passed",
            "frames_read": len(face_counts),
            "read_failures_at_end": read_failures,
            "actual_resolution": resolution,
            "elapsed_seconds": round(elapsed, 3),
            "processing_fps": round(len(face_counts) / elapsed, 3) if elapsed else None,
            "read_ms": {"median": percentile(read_ms, 50), "p95": percentile(read_ms, 95)},
            "inference_ms": {"median": percentile(inference_ms, 50), "p95": percentile(inference_ms, 95)},
            "face_observations": int(sum(face_counts)),
            "frames_with_faces": int(sum(count > 0 for count in face_counts)),
            "face_detection_observed": any(count > 0 for count in face_counts),
            "interpretation": "Camera and detector operated" + (" and at least one face was detected." if any(face_counts) else "; no face was detected in this run."),
        })
        return 0
    except Exception as error:  # Produce machine-readable evidence for setup/model failures.
        report.update({"status": "error", "error": f"{type(error).__name__}: {error}"})
        return 4
    finally:
        if capture is not None:
            capture.release()
        if args.preview:
            cv2.destroyAllWindows()
        write_report(args.report, report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    sys.exit(main())
