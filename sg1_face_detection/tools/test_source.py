"""Exercise the actual SG-1 publisher against a webcam or local video."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import cv2
import numpy as np
import zmq
from sg1_face_detection.cli import annotate
from sg1_face_detection.detector import Face
from sg1_face_detection.frames import read_frame
from sg1_face_detection.protocol import validate_message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", type=int)
    source.add_argument("--source", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--tile-size", type=int, default=0)
    parser.add_argument("--max-input-width", type=int, default=1280)
    parser.add_argument("--detector", choices=("scrfd", "yunet"), default="scrfd")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--input-long-side", type=int, default=1920)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--refine-small-faces", action="store_true")
    parser.add_argument("--backend", choices=("cpu", "tensorrt", "auto"), default="cpu",
                        help="SCRFD inference backend (tensorrt/auto need the Jetson engine)")
    parser.add_argument("--engine", type=Path, help="SCRFD TensorRT engine path")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.max_frames < 0 or (args.camera is not None and args.max_frames == 0):
        parser.error("Use a positive bounded frame count for webcam tests; video accepts 0 for the whole clip")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        endpoint = f"tcp://127.0.0.1:{reservation.getsockname()[1]}"
    frame_dir = output / "shared_frames"
    command = [sys.executable, "-m", "sg1_face_detection", "detect", "--publish", "--pattern", "push",
               "--endpoint", endpoint, "--frame-dir", str(frame_dir), "--max-frames", str(args.max_frames),
               "--tile-size", str(args.tile_size), "--max-input-width", str(args.max_input_width),
               "--detector", args.detector, "--input-long-side", str(args.input_long_side), "--threads", str(args.threads),
               "--output", str(output / "detections.jsonl"), "--profile", str(output / "profile.json"),
               "--annotated-output", str(output / "detections.mp4")]
    command += ["--camera", str(args.camera)] if args.camera is not None else ["--source", str(args.source.resolve())]
    if args.show:
        command.append("--show")
    if args.model:
        command += ["--model", str(args.model)]
    if args.refine_small_faces:
        command.append("--refine-small-faces")
    if args.backend != "cpu":
        command += ["--backend", args.backend]
    if args.engine:
        command += ["--engine", str(args.engine)]
    original = cv2.VideoCapture(str(args.source)) if args.source else None
    process = None
    paths, counts, confidences, dimensions, load_times = set(), [], [], set(), []
    last_timestamp, best_count, last_preview = -1, -1, None
    checks = ["ordered frame IDs", "increasing timestamps", "output schema", "unique snapshot paths",
              "readable unexpired original BGR snapshots", "bounding boxes within source dimensions"]
    if original:
        if not original.isOpened():
            raise RuntimeError("Cannot independently decode source")
        checks.append("exact pixels match independent source decode")
    try:
        with zmq.Context() as context:
            with context.socket(zmq.PULL) as consumer:
                consumer.setsockopt(zmq.LINGER, 0)
                consumer.connect(endpoint)
                process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                last_received = time.monotonic()
                while True:
                    if not consumer.poll(200):
                        if process.poll() is not None:
                            break
                        if time.monotonic() - last_received > 30:
                            raise TimeoutError("No SG-1 frame arrived within 30 seconds")
                        continue
                    message = consumer.recv_json()
                    last_received = time.monotonic()
                    validate_message(message)
                    index = len(counts)
                    if message["frame_id"] != index or message["timestamp_ms"] <= last_timestamp:
                        raise AssertionError("Invalid frame sequence/timestamp")
                    last_timestamp = message["timestamp_ms"]
                    started = time.perf_counter()
                    image = read_frame(message["frame"], frame_dir)
                    load_times.append((time.perf_counter() - started) * 1000)
                    if original:
                        ok, expected = original.read()
                        if not ok or not np.array_equal(image, expected):
                            raise AssertionError("Shared snapshot differs from independently decoded source")
                    if message["frame"]["path"] in paths:
                        raise AssertionError("Snapshot filename reused")
                    paths.add(message["frame"]["path"])
                    height, width = image.shape[:2]
                    dimensions.add((width, height))
                    for face in message["faces"]:
                        x, y, w, h = face["bbox"]
                        if not (x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= width + .01 and y + h <= height + .01):
                            raise AssertionError("Face box outside original frame")
                    faces = [Face(tuple(face["bbox"]), face["confidence"]) for face in message["faces"]]
                    count = len(faces)
                    counts.append(count)
                    confidences.extend(face.confidence for face in faces)
                    preview = annotate(image, faces, message["detector"]["name"], index)
                    if index == 0 or index % 100 == 0:
                        cv2.imwrite(str(output / f"frame_{index:04d}.jpg"), preview)
                    if count > best_count:
                        best_count = count
                        cv2.imwrite(str(output / "most_faces.jpg"), preview)
                    last_preview = preview
                _, errors = process.communicate(timeout=5)
                if process.returncode:
                    raise RuntimeError(errors)
        if not counts:
            raise AssertionError("SG-1 published no frames")
        if args.camera is not None and not args.show and len(counts) != args.max_frames:
            raise AssertionError("Webcam stopped before the requested frame count")
        if original and (args.max_frames == 0 or len(counts) < args.max_frames) and original.read()[0]:
            raise AssertionError("Publisher stopped before the video ended")
        if last_preview is not None:
            cv2.imwrite(str(output / "last_frame.jpg"), last_preview)
        profile = json.loads((output / "profile.json").read_text(encoding="utf-8"))
        if profile["frames"] != len(counts):
            raise AssertionError("Publisher/consumer frame counts differ")
        leases_cleaned = all(not Path(path).exists() for path in paths)
        if not leases_cleaned:
            raise AssertionError("Expired snapshots were not cleaned")
        checks.extend(["publisher and consumer frame counts agree", "expired snapshot cleanup"])
        summary = {"module": "SG1", "status": "passed", "handoff_status": "passed",
                   "detection_accuracy_status": "not_scored_without_independent_labels", "source": profile["source"],
                   "frames": len(counts), "dimensions": sorted(dimensions), "frames_with_faces": sum(c > 0 for c in counts),
                   "face_observations": sum(counts), "faces_per_frame": {"min": min(counts), "max": max(counts), "mean": float(np.mean(counts))},
                   "confidence": {"min": min(confidences), "max": max(confidences), "mean": float(np.mean(confidences))} if confidences else None,
                   "checks": checks, "all_leases_cleaned": leases_cleaned, "sustained_fps": profile["sustained_fps"],
                   "latency_ms": profile["latency_ms"], "consumer_snapshot_load_ms": {"mean": float(np.mean(load_times)), "p95": float(np.percentile(load_times, 95))},
                   "config": profile["config"], "detector": profile["detector"], "backend": profile.get("backend"), "recording": str(output / "detections.mp4"),
                   "scope": "Face counts are observations, not recall or identity counts; accuracy needs independent labels. Latency ends at local publish, before SG-2."}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        if original:
            original.release()
        if process:
            if process.poll() is None:
                process.terminate()
            process.communicate(timeout=5)


if __name__ == "__main__":
    main()
