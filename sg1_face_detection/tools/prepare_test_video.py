"""Make an aspect-preserving smaller test video and record the transformation."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or args.width < 32 or args.width % 2:
        parser.error("Use a different output path and an even width of at least 32")
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not capture.isOpened():
            raise RuntimeError("Cannot open source video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not 0 < fps <= 1000:
            raise RuntimeError("Source has no valid frame rate")
        frames = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if writer is None:
                original_size = [image.shape[1], image.shape[0]]
                size = (args.width, max(2, round(image.shape[0] * args.width / image.shape[1] / 2) * 2))
                output.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                if not writer.isOpened():
                    raise RuntimeError("Cannot write prepared video")
            writer.write(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
            frames += 1
        if frames == 0:
            raise RuntimeError("Source contains no readable frames")
        writer.release()
        writer = None
        provenance = {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "source_dimensions": original_size, "output": str(output), "output_dimensions": size,
                      "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "frames": frames, "fps": fps,
                      "transform": "OpenCV INTER_AREA resize, even aspect-preserving dimensions, MP4V encoding; no audio"}
        output.with_suffix(".transform.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(provenance, indent=2))
    finally:
        capture.release()
        if writer:
            writer.release()


if __name__ == "__main__":
    main()
