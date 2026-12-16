"""Prepare a fresh SG-3 gallery from <student> FRONT/LEFT/RIGHT photos."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from collections import Counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for module in ("sg1_face_detection", "sg2_face_quality", "sg3_face_recognition"):
    sys.path.insert(0, str(ROOT / module))

from sg1_face_detection.detector import DetectorConfig, YuNetDetector
from sg2_face_quality.config import QualityConfig
from sg2_face_quality.geometry import align_and_normalize, estimate_pose, similarity_transform
from sg2_face_quality.landmarks import YuNetLandmarks
from sg2_face_quality.model import DEFAULT_MODEL as YUNET, MODEL_SHA256
from sg3_recognition.cli import main as sg3
from sg3_recognition.gallery import valid_id
from sg3_recognition.model import DEFAULT_MODEL


def label(stem):
    name = " ".join(stem.upper().split())
    if name in {"IMG_3879", "IMG_3880", "IMG_3881"}:
        return None
    match = re.fullmatch(r"(.+?)[ _-]+(FRONT|LEFT|RIGHT)", name)
    if not match:
        raise ValueError(f"Expected student and pose in {stem!r}")
    return valid_id(match[1]), match[2]


def prepare(path, detector, landmarks, config, log):
    image = cv2.imread(str(path))
    if image is None:
        log["status"] = "unreadable"
        return
    scale = 1500 / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    faces = detector.detect(image)
    log["faces"] = len(faces)
    if len(faces) != 1:
        log["status"] = "multiple_faces" if faces else "no_face"
        return
    points = landmarks.extract(image, faces[0].bbox)
    if points is None:
        log["status"] = "no_landmarks"
        return
    try:
        log["yaw_deg"] = estimate_pose(points, image.shape[1], image.shape[0])["yaw_deg"]
    except (ValueError, cv2.error):
        log["yaw_deg"] = None
    try:
        log["rms_px"] = similarity_transform(points, config.output_size)[1]
        rgb, _, alignment = align_and_normalize(image, points, config)
    except (ValueError, cv2.error) as exc:
        log.update(status="alignment_failed", error=str(exc))
        return
    if rgb.shape != (112, 112, 3) or rgb.dtype != np.uint8:
        raise ValueError("Unexpected aligned RGB format")
    log.update(status="aligned", template=alignment["template"])
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "sg3_face_recognition/output/aligned_enrollment")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--yunet", type=Path, default=YUNET)
    parser.add_argument("--expected-students", type=int, default=18)
    args = parser.parse_args()
    if not args.photos.is_dir() or not args.model.is_file() or args.expected_students < 1:
        parser.error("Check photo directory, recognition model and expected student count")
    if hashlib.sha256(args.yunet.read_bytes()).hexdigest() != MODEL_SHA256:
        parser.error("Expected pinned SG-2 YuNet model")
    config = QualityConfig()
    detector = YuNetDetector(args.yunet, DetectorConfig())
    landmarks = YuNetLandmarks(config, args.yunet)
    out = args.output_dir.resolve()
    if out.exists():
        parser.error("Choose a new output directory to preserve previous enrollment")
    out.mkdir(parents=True)
    manifest = out / "enrollment_manifest.jsonl"
    students, fronts, seen = set(), set(), set()
    counts = Counter()
    with manifest.open("x", encoding="utf-8") as entries, (out / "photos.jsonl").open("x", encoding="utf-8") as audit:
        for path in sorted(args.photos.rglob("*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or not path.is_file():
                continue
            log = {"photo": str(path.relative_to(args.photos))}
            key = label(path.stem)
            if key is None:
                log["status"] = "excluded"
            else:
                if key in seen:
                    parser.error(f"Duplicate normalized student and pose in {path.name}")
                seen.add(key)
                student, pose = key
                students.add(student)
                log.update(student_id=student, pose=pose)
                rgb = prepare(path, detector, landmarks, config, log)
                if rgb is not None:
                    sample = hashlib.sha256(student.encode()).hexdigest() + "_" + pose
                    filename = sample + ".npy"
                    np.save(out / filename, rgb, allow_pickle=False)
                    entries.write(json.dumps(dict(student_id=student, sample_id=sample, aligned_rgb=filename)) + "\n")
                    if pose == "FRONT":
                        fronts.add(student)
            counts[log["status"]] += 1
            audit.write(json.dumps(log) + "\n")
    print(dict(counts), "fronts", len(fronts))
    if students != fronts or len(fronts) != args.expected_students:
        parser.error("Incomplete FRONT coverage. Review photos.jsonl before rebuilding")
    return sg3(["enroll", "--gallery", str(out / "aligned_gallery.sqlite"),
                "--manifest", str(manifest), "--image-root", str(out),
                "--model", str(args.model), "--report", str(out / "enrollment.json")])


if __name__ == "__main__":
    raise SystemExit(main())
