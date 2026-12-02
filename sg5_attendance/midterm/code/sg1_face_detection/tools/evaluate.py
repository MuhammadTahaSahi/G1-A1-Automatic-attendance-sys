"""Evaluate SG-1 against independently annotated classroom image boxes."""
import argparse
import json
from pathlib import Path
import time
import cv2
from sg1_face_detection.detector import DetectorConfig, YuNetDetector
from sg1_face_detection.evaluation import evaluate
from sg1_face_detection.model import DEFAULT_MODEL, DEFAULT_SCRFD_MODEL
from sg1_face_detection.scrfd import ScrfdDetector, ScrfdConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="Evaluate existing JSONL instead of running detector")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector", choices=("scrfd", "yunet"), default="scrfd")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--input-long-side", type=int, default=1920)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--score-threshold", type=float, default=.05, help="Low threshold keeps the score range for AP curves")
    parser.add_argument("--tile-size", type=int, default=0)
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    predictions = []
    start = time.perf_counter()
    if args.predictions:
        predictions = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        cv2.setNumThreads(args.threads)
        detector = (ScrfdDetector(args.model or DEFAULT_SCRFD_MODEL,
                                 ScrfdConfig(score_threshold=args.score_threshold, tile_size=args.tile_size,
                                             input_long_side=args.input_long_side, threads=args.threads))
                    if args.detector == "scrfd" else
                    YuNetDetector(args.model or DEFAULT_MODEL, DetectorConfig(score_threshold=args.score_threshold, tile_size=args.tile_size)))
        for entry in annotations:
            path = Path(entry["image_path"])
            if not path.is_absolute():
                path = args.annotations.resolve().parent / path
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot read annotated image: {path}")
            predictions.append({"image_id": entry["image_id"], "faces": [f.to_dict() for f in detector.detect(image)]})
    report = evaluate(annotations, predictions)
    report["elapsed_seconds"] = time.perf_counter() - start
    report["annotations"] = str(args.annotations.resolve())
    report["detector"] = args.detector if not args.predictions else "supplied_predictions"
    report["dataset_note"] = "Results apply only to these annotations; synthetic examples do not establish classroom accuracy."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in predictions), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
