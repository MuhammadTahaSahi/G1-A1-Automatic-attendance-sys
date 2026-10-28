"""One-command SG-1 real detection -> ZeroMQ -> original frame handoff demo."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import cv2
import numpy as np
import zmq
from create_demo_inputs import create
from sg1_face_detection.cli import annotate
from sg1_face_detection.detector import Face
from sg1_face_detection.frames import read_frame
from sg1_face_detection.model import MODULE_ROOT, download_scrfd_model
from sg1_face_detection.protocol import validate_message


def main():
    download_scrfd_model()
    sample_dir = MODULE_ROOT / "output" / "samples"
    create(sample_dir)
    output = MODULE_ROOT / "output" / "demo"
    output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        endpoint = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
    frame_dir = output / "shared_frames"
    original = cv2.VideoCapture(str(sample_dir / "faces_demo.mp4"))
    writer = cv2.VideoWriter(str(output / "sg1_detection.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (640, 480))
    if not original.isOpened() or not writer.isOpened():
        original.release()
        writer.release()
        raise RuntimeError("Cannot open demo video/recording")
    counts, paths = [], set()
    process = None
    try:
        with zmq.Context() as context:
            with context.socket(zmq.PULL) as consumer:
                consumer.setsockopt(zmq.LINGER, 0)
                consumer.setsockopt(zmq.RCVTIMEO, 10000)
                consumer.connect(endpoint)
                process = subprocess.Popen([sys.executable, "-m", "sg1_face_detection", "detect", "--source", str(sample_dir / "faces_demo.mp4"),
                    "--publish", "--pattern", "push", "--endpoint", endpoint, "--frame-dir", str(frame_dir),
                    "--output", str(output / "detections.jsonl"), "--profile", str(output / "profile.json")],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                for index in range(45):
                    message = consumer.recv_json()
                    validate_message(message)
                    assert message["frame_id"] == index, "IPC frame sequence mismatch"
                    image = read_frame(message["frame"], frame_dir)
                    ok, expected = original.read()
                    assert ok and np.array_equal(image, expected), "Original frame was modified or misassociated"
                    assert message["frame"]["path"] not in paths, "Frame filename reused"
                    paths.add(message["frame"]["path"])
                    faces = [Face(tuple(f["bbox"]), f["confidence"]) for f in message["faces"]]
                    assert len(faces) == 2, f"Expected two demo faces in frame {index}, got {len(faces)}"
                    counts.append(len(faces))
                    preview = annotate(image, faces, message["detector"]["name"], index)
                    writer.write(preview)
                    if index in (0, 22, 44):
                        cv2.imwrite(str(output / f"frame_{index:03d}.jpg"), preview)
                _, errors = process.communicate(timeout=10)
                if process.returncode:
                    raise RuntimeError(errors)
        profile = json.loads((output / "profile.json").read_text())
        summary = {"status": "passed", "module": "SG1", "frames": len(counts), "faces_per_frame": 2,
                   "detector": "SCRFD-2.5G", "checks": ["ordered ZeroMQ handoff", "unique immutable frame paths",
                       "exact original pixels", "face localization", "output schema", "expired live frame cleanup"],
                   "all_leases_cleaned": all(not Path(path).exists() for path in paths),
                   "sustained_fps": profile["sustained_fps"], "latency_ms": profile["latency_ms"],
                   "scope": "Windows CPU and repeated sample portraits; real classroom and Jetson validation pending"}
        assert summary["all_leases_cleaned"], "Expired snapshots were not cleaned"
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        original.release()
        writer.release()
        if process:
            if process.poll() is None:
                process.terminate()
            process.communicate(timeout=5)


if __name__ == "__main__":
    main()
