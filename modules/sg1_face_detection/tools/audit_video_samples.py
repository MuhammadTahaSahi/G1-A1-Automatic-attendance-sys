"""Compare baseline and tiled detection on fixed video frames for visual review."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from sg1_face_detection.cli import annotate
from sg1_face_detection.detector import DetectorConfig, YuNetDetector
from sg1_face_detection.model import DEFAULT_MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=640)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(args.source))
    samples = []
    try:
        if not capture.isOpened():
            raise RuntimeError("Cannot open audit source")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if count < 1 or not 0 < fps <= 1000:
            raise RuntimeError("Source lacks valid frame count/rate")
        ids = sorted(set([0, count // 4, count // 2, 3 * count // 4, count - 1]))
        for frame_id in ids:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot read audit frame {frame_id}")
            cv2.imwrite(str(output / f"source_{frame_id:04d}.png"), image)
            samples.append((frame_id, image))
    finally:
        capture.release()
    report = {"source": str(args.source.resolve()), "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
              "model_sha256": hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest(), "sample_frame_ids": ids,
              "fps": fps, "variants": {}, "scope": "Five fixed frames per source, for visual review; unlabeled box counts do not establish recall or precision."}
    for name, tile in [("baseline", 0), ("tiled", args.tile_size)]:
        config = DetectorConfig(tile_size=tile)
        detector = YuNetDetector(config=config)
        entries, times = [], []
        directory = output / name
        directory.mkdir(exist_ok=True)
        for frame_id, image in samples:
            original = image.copy()
            start = time.perf_counter()
            faces = detector.detect(image)
            elapsed = (time.perf_counter() - start) * 1000
            if not np.array_equal(image, original):
                raise AssertionError("Detector modified the source image")
            times.append(elapsed)
            preview = annotate(image, faces, f"yunet {name}", frame_id)
            cv2.imwrite(str(directory / f"frame_{frame_id:04d}.jpg"), preview, [cv2.IMWRITE_JPEG_QUALITY, 95])
            # Crop only the review image, after inference; shared/input coordinates remain full-frame.
            height = image.shape[0]
            for part in range(3):
                y1, y2 = round(part * height / 3), round((part + 1) * height / 3)
                cv2.imwrite(str(directory / f"frame_{frame_id:04d}_part{part + 1}.jpg"), preview[y1:y2], [cv2.IMWRITE_JPEG_QUALITY, 95])
            entries.append({"frame_id": frame_id, "timestamp_ms": round(frame_id * 1000 / fps),
                            "faces": [face.to_dict() for face in faces], "inference_ms": elapsed})
        report["variants"][name] = {"config": asdict(config), "mean_inference_ms": float(np.mean(times)),
                                     "frames": entries, "total_boxes": sum(len(entry["faces"]) for entry in entries)}
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"source": report["source"], "sample_frame_ids": ids,
                      "variants": {name: {"total_boxes": data["total_boxes"], "mean_inference_ms": data["mean_inference_ms"],
                                            "boxes_per_sample": [len(entry["faces"]) for entry in data["frames"]]}
                                   for name, data in report["variants"].items()}}, indent=2))


if __name__ == "__main__":
    main()
