"""SG1 W5 task: compare detector configurations on the same test images.

Run from modules/sg1_face_detection:
    python tools/compare_configs.py

For every image in test_images/ and every configuration below it:
  - runs SCRFD once to warm up, then RUNS more times to measure speed
  - saves an image with boxes and a JSON file with boxes + confidence in results/
  - prints a comparison table and saves it as results/comparison.csv
You then fill in the Correct / Wrong columns by looking at the result images.
"""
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
RUNS = 10  # timed runs per image (after 1 warm-up run)

IMAGE_TYPES = (".jpg", ".jpeg", ".png")
SKIP_WORDS = ("_result", "_after")  # old annotated outputs are not test inputs


def main():
    images = sorted(p for p in (ROOT / "test_images").iterdir()
                    if p.suffix.lower() in IMAGE_TYPES and not any(w in p.stem for w in SKIP_WORDS))
    if not images:
        sys.exit("No test images found in test_images/")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    rows = []
    for name, make_detector in CONFIGS.items():
        if name == "yunet" and not DEFAULT_MODEL.exists():
            print("Skipping yunet: run  python -m sg1_face_detection download-model --detector yunet")
            continue
        detector = make_detector()
        for path in images:
            image = cv2.imread(str(path))
            if image is None:
                print(f"Skipping unreadable image: {path.name}")
                continue
            faces = detector.detect(image)  # warm-up run, not timed
            times = []
            for _ in range(RUNS):
                start = time.perf_counter()
                faces = detector.detect(image)
                times.append((time.perf_counter() - start) * 1000)
            ms = sum(times) / len(times)

            label = name if name == "yunet" else f"scrfd-{name}"
            cv2.imwrite(str(out / f"{path.stem}_{name}.jpg"), annotate(image, faces, label, 0))
            (out / f"{path.stem}_{name}.json").write_text(json.dumps(
                {"image": path.name, "config": name, "faces": [f.to_dict() for f in faces]}, indent=2))

            scores = [f.confidence for f in faces]
            rows.append({
                "image": path.stem, "config": name, "boxes": len(faces),
                "min_conf": round(min(scores), 2) if scores else "",
                "mean_conf": round(sum(scores) / len(scores), 2) if scores else "",
                "ms": round(ms, 1), "fps": round(1000 / ms, 1),
                "real_faces": "", "correct": "", "wrong": "", "missed": "", "precision": "", "recall": "",
            })

    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'image':<12}{'config':<10}{'boxes':>6}{'min_conf':>9}{'mean_conf':>10}{'ms':>8}{'fps':>7}")
    for r in sorted(rows, key=lambda r: (r["image"], r["config"])):
        print(f"{r['image']:<12}{r['config']:<10}{r['boxes']:>6}{r['min_conf']!s:>9}{r['mean_conf']!s:>10}{r['ms']:>8}{r['fps']:>7}")
    print(f"\nSaved images, JSON outputs and comparison.csv in {out}")


if __name__ == "__main__":
    main()