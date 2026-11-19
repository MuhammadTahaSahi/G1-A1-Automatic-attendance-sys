"""SG1 task: compare detector configurations on the same test images.

Run from the repository root, for example:
    # earlier week-5 test images (default folders)
    python sg1_face_detection/tools/compare_configs.py

    # any other folder of images, e.g. classroom photos
    python sg1_face_detection/tools/compare_configs.py --images path/to/images --output sg1_face_detection/output/compare --runs 3

For every image and every configuration below it:
  - runs the detector once to warm up, then --runs more times to measure speed
  - saves an image with boxes and a JSON file with boxes + confidence in the output folder
  - prints a comparison table and saves it as comparison.csv
  - prints and saves summary.csv: average boxes, latency and FPS per configuration
You then fill in the Correct / Wrong columns by looking at the result images.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sg1_face_detection.cli import annotate  # noqa: E402  (same box drawing as the CLI)
from sg1_face_detection.detector import DetectorConfig, YuNetDetector  # noqa: E402
from sg1_face_detection.model import DEFAULT_MODEL, DEFAULT_SCRFD_MODEL  # noqa: E402
from sg1_face_detection.scrfd import ScrfdConfig, ScrfdDetector  # noqa: E402

# SCRFD rows change ONE setting compared with the baseline.
# The yunet row is a different detector (the older, lighter one) at its defaults.
CONFIGS = {
    "baseline": lambda: ScrfdDetector(DEFAULT_SCRFD_MODEL, ScrfdConfig()),  # score 0.5, input 1920
    "thresh03": lambda: ScrfdDetector(DEFAULT_SCRFD_MODEL, ScrfdConfig(score_threshold=0.3)),
    "refine":   lambda: ScrfdDetector(DEFAULT_SCRFD_MODEL, ScrfdConfig(refine_small_faces=True)),
    "res1280":  lambda: ScrfdDetector(DEFAULT_SCRFD_MODEL, ScrfdConfig(input_long_side=1280)),
    "yunet":    lambda: YuNetDetector(DEFAULT_MODEL, DetectorConfig()),  # score 0.6, width 1280
}

IMAGE_TYPES = (".jpg", ".jpeg", ".png")
SKIP_WORDS = ("_result", "_after")  # old annotated outputs are not test inputs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, default=ROOT / "test_images", help="Folder of test images")
    p.add_argument("--output", type=Path, default=ROOT / "results", help="Folder for annotated images, JSON and CSV")
    p.add_argument("--runs", type=int, default=10, help="Timed runs per image (after 1 warm-up run)")
    p.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS), help="Which configurations to run")
    args = p.parse_args()

    if not args.images.is_dir():
        sys.exit(f"Image folder not found: {args.images}")
    images = sorted(f for f in args.images.iterdir()
                    if f.suffix.lower() in IMAGE_TYPES and not any(w in f.stem for w in SKIP_WORDS))
    if not images:
        sys.exit(f"No test images found in {args.images}")
    if not DEFAULT_SCRFD_MODEL.exists():
        sys.exit(f"SCRFD model missing: {DEFAULT_SCRFD_MODEL}\nRun: python -m sg1_face_detection download-model")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in args.configs:
        if name == "yunet" and not DEFAULT_MODEL.exists():
            print("Skipping yunet: run  python -m sg1_face_detection download-model --detector yunet")
            continue
        detector = CONFIGS[name]()
        for n, path in enumerate(images, 1):
            image = cv2.imread(str(path))
            if image is None:
                print(f"Skipping unreadable image: {path.name}")
                continue
            faces = detector.detect(image)  # warm-up run, not timed
            times = []
            for _ in range(args.runs):
                start = time.perf_counter()
                faces = detector.detect(image)
                times.append((time.perf_counter() - start) * 1000)
            ms = sum(times) / len(times)
            print(f"[{name}] {n}/{len(images)} {path.name}: {len(faces)} faces, {ms:.1f} ms")

            label = name if name == "yunet" else f"scrfd-{name}"
            cv2.imwrite(str(out / f"{path.stem}_{name}.jpg"), annotate(image, faces, label, 0))
            (out / f"{path.stem}_{name}.json").write_text(json.dumps(
                {"image": path.name, "config": name, "faces": [f.to_dict() for f in faces]}, indent=2))

            scores = [f.confidence for f in faces]
            rows.append({
                "image": path.stem, "config": name, "width": image.shape[1], "height": image.shape[0],
                "boxes": len(faces),
                "min_conf": round(min(scores), 2) if scores else "",
                "mean_conf": round(sum(scores) / len(scores), 2) if scores else "",
                "ms": round(ms, 1), "fps": round(1000 / ms, 1),
                "real_faces": "", "correct": "", "wrong": "", "missed": "", "precision": "", "recall": "",
            })

    if not rows:
        sys.exit("No images were processed.")
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # One line per configuration: averages over all images
    summary = []
    for name in args.configs:
        r = [x for x in rows if x["config"] == name]
        if not r:
            continue
        mean_ms = sum(x["ms"] for x in r) / len(r)
        summary.append({
            "config": name, "images": len(r),
            "total_boxes": sum(x["boxes"] for x in r),
            "mean_boxes": round(sum(x["boxes"] for x in r) / len(r), 1),
            "mean_ms": round(mean_ms, 1),
            "max_ms": round(max(x["ms"] for x in r), 1),
            "mean_fps": round(1000 / mean_ms, 1),
        })
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print(f"\n{'config':<10}{'images':>7}{'boxes':>7}{'mean_boxes':>11}{'mean_ms':>9}{'max_ms':>8}{'fps':>7}")
    for s in summary:
        print(f"{s['config']:<10}{s['images']:>7}{s['total_boxes']:>7}{s['mean_boxes']:>11}{s['mean_ms']:>9}{s['max_ms']:>8}{s['mean_fps']:>7}")
    print(f"\nSaved images, JSON, comparison.csv and summary.csv in {out}")


if __name__ == "__main__":
    main()
