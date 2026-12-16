"""Local SG-3 verification. Requires OpenCV, Pillow and the SG-3 dependencies.

Offline: python tools/generate_sg3_proof.py --model PATH --video PATH
Camera only: python tools/generate_sg3_proof.py --model PATH --webcam
The camera mode prints one V1 record on stdout. Outputs contain private data.
"""
import argparse
from collections import Counter
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MODULE = Path(__file__).resolve().parents[1]
ROOT = MODULE.parent
for part in ("sg1_face_detection", "sg2_face_quality", "sg3_face_recognition"):
    sys.path.insert(0, str(ROOT / part))

from sg1_face_detection.detector import DetectorConfig, YuNetDetector
from sg1_face_detection.frames import FrameStore
from sg1_face_detection.protocol import make_message
from sg2_face_quality.geometry import align_and_normalize
from sg2_face_quality.model import DEFAULT_MODEL as YUNET, MODEL_SHA256
from sg2_face_quality.pipeline import Pipeline as QualityPipeline
from sg2_face_quality.recovery import RecoveryProcessor, classroom_config, RECOVERY_VERSION
from sg2_face_quality.storage import ArtifactStore
from sg3_recognition.config import RecognitionConfig
from sg3_recognition.gallery import Gallery, connect
from sg3_recognition.model import DEFAULT_MODEL, OnnxEmbedder, normalized_rows, rgb_tensor
from sg3_recognition.pipeline import Pipeline
from sg3_recognition.protocol import validate_output


def read_samples(path, gallery, model):
    """Pair the SQLite vectors with their byte-verified aligned RGB files."""
    db = connect(path, readonly=True)
    try:
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Gallery integrity check failed")
        records = db.execute("SELECT student_id,sample_id,embedding,source_sha256 "
                             "FROM samples ORDER BY student_id,sample_id").fetchall()
    finally:
        db.close()
    samples = {}
    seen = set()
    for student, key, blob, digest in records:
        image = (path.parent / (key + ".npy")).resolve()
        if image.parent != path.parent.resolve() or hashlib.sha256(image.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source check failed for {key}")
        rgb = np.load(image, allow_pickle=False)
        tensor = rgb_tensor(rgb, model.profile)
        pixel_hash = hashlib.sha256(rgb.tobytes()).digest()
        if pixel_hash in seen:
            raise ValueError("Duplicate crop would invalidate the holdout")
        seen.add(pixel_hash)
        vector = model.embed(tensor[None])[0]
        stored = np.frombuffer(blob, "<f4")
        if float(vector @ stored) < .9999:
            raise ValueError(f"Re-embedding differs for {key}")
        pose = key.rsplit("_", 1)[-1]
        if pose not in {"FRONT", "LEFT", "RIGHT"} or (student, pose) in samples:
            raise ValueError(f"Unexpected pose key {key}")
        samples[student, pose] = (rgb, vector, stored)
    if set(gallery.ids) != {s for s, pose in samples if pose == "FRONT"}:
        raise ValueError("Expected a FRONT sample per student")
    return samples


def fold(gallery, student, remaining):
    """Replace only this identity's centroid or remove it for an impostor check."""
    ids = gallery.ids.copy()
    index = ids.index(student)
    mat = gallery.vectors.copy()
    counts = gallery.sample_counts.copy()
    if remaining:
        mat[index] = normalized_rows(np.mean(remaining, axis=0)[None])[0]
        counts[student] = len(remaining)
    else:
        ids.pop(index)
        counts.pop(student)
        mat = np.delete(mat, index, axis=0)
    return Gallery(gallery.profile, ids, mat, counts, "temporary-fold")


def evaluate(samples, gallery, policy):
    rows, cards = [], []
    for (student, pose), (rgb, vector, _) in samples.items():
        other = {p: data for (s, p), data in samples.items() if s == student and p != pose}
        tests = {"self": gallery, "excluded": fold(gallery, student, [])}
        if other:
            tests["holdout"] = fold(gallery, student, [d[2] for d in other.values()])
        for test, candidates in tests.items():
            nearest = candidates.ids[int(np.argmax(candidates.vectors @ vector))]
            hit = candidates.match(vector[None], policy.threshold, policy.margin)[0]
            predicted = hit["student_id"]
            expected = "UNKNOWN" if test == "excluded" else student
            row = dict(test=test, student_id=student, pose=pose, top1=nearest,
                       predicted=predicted, similarity=hit["cosine"], runner_up=hit["runner_up"],
                       margin=hit["margin"], reason=hit["reason"],
                       status="PASS" if predicted == expected else "FAIL")
            rows.append(row)
            if test == "holdout":
                ref_pose = "FRONT" if nearest != student or "FRONT" in other else next(iter(other))
                cards.append((row, rgb, samples[nearest, ref_pose][0], ref_pose))
    return rows, cards


def capture(source, index):
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open capture source")
        if isinstance(source, str):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()
        if not ok:
            raise RuntimeError("No frame delivered")
        if isinstance(source, str) and round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
            raise RuntimeError("Unexpected video position")
        fps = cap.get(cv2.CAP_PROP_FPS)
        return image, round(1000 * index / fps) if fps > 0 else 0
    finally:
        cap.release()


def make_processors(profile, *, webcam=False):
    if hashlib.sha256(YUNET.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("Expected pinned SG-2 YuNet weights")
    detection = profile["sg1"].copy()
    quality = profile["sg2"].copy()
    if detection.pop("detector") != "yunet" or quality.pop("profile") != RECOVERY_VERSION:
        raise ValueError("Expected YuNet and classroom recovery")
    detector = YuNetDetector(YUNET, DetectorConfig(**detection))
    if webcam:
        # classroom-recovery-v1 inherits 80. Use the camera_tolerant floor
        # from app/quality_profiles.py only for the single-capture proof.
        quality["min_blur_variance"] = 30.0
    processor = RecoveryProcessor(replace(classroom_config(), **quality))
    return detector, processor


def recognize_frame(image, stream, index, ms, processors, model, gallery, policy, output,
                    on_rejected=None):
    detector, processor = processors
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        root = Path(tmp)
        frames = FrameStore(root / "frames", archive=True)
        store = ArtifactStore(root / "faces", archive=True)
        try:
            message = make_message(stream_id=stream, frame_id=index, timestamp_ms=ms,
                                   frame=frames.wait_for_capacity(image, index)[0],
                                   faces=detector.detect(image), inference_ms=0.,
                                   detector=dict(name="yunet", model_sha256=MODEL_SHA256,
                                                 score_threshold=detector.config.score_threshold))
            aligned = QualityPipeline(processor, store, root / "frames").process(message)
            if stream == "webcam" and not any(
                f["accepted"] and f["quality"] > 0 for f in aligned["faces"]
            ):
                reasons = []
                for face in aligned["faces"]:
                    why = ", ".join(face["rejection_reasons"]) or "no usable crop"
                    if face["metrics"] and "blur" in face["rejection_reasons"]:
                        score = face["metrics"]["blur_variance"]
                        why += f" (sharpness={score:.2f})"
                        if on_rejected is not None:
                            on_rejected(score, image, index, ms, face)
                    reasons.append(f"face {face['face_index']} {why}")
                why = "; ".join(reasons) if reasons else "SG-1 detected no face"
                print(f"Frame {index} skipped - {why}", file=sys.stderr)
                return None
            wire, audit = Pipeline(model, gallery, policy, root / "faces").process(aligned)
            validate_output(wire)
            crops = {f["face_index"]: np.load(f["aligned_face"]["path"], allow_pickle=False)
                     for f in aligned["faces"] if f["accepted"]}
            return wire, audit["faces"], crops
        finally:
            frames.close()
            store.close()


def print_candidates(wire, details, gallery):
    """Keep diagnostics on stderr so stdout remains one exact V1 record."""
    for det, face in zip(wire["detections"], details, strict=True):
        if "appearance" not in det:
            continue
        vector = normalized_rows(np.asarray([det["appearance"]], dtype=np.float32))[0]
        scores = np.clip(gallery.vectors @ vector, -1, 1)
        order = np.argsort(-scores, kind="stable")
        print(f"Face {face['face_index']}  SG-3 {face['reason']}  "
              f"quality={det['quality']:.4f}", file=sys.stderr)
        for rank, idx in enumerate(order[:3]):
            gap = (f"{float(scores[idx]) - float(scores[order[rank+1]]):.6f}"
                   if rank+1 < len(order) else "n/a")
            print(f"  {rank+1}. {gallery.ids[idx]}  similarity={scores[idx]:.6f}  "
                  f"margin_to_next={gap}", file=sys.stderr)


def blur_proof(image, index, ms, face, processor, model, gallery, policy):
    """Score one real aligned crop locally without claiming SG-2 accepted it."""
    box = face["bbox"]
    print(f"WARNING: SG-2 rejected frame {index}, face {face['face_index']} "
          f"({', '.join(face['rejection_reasons'])}). Sharpest blur fallback "
          f"{face['metrics']['blur_variance']:.2f}, diagnostic only.", file=sys.stderr)
    points = processor.landmarker.extract(image, box)
    if points is None:
        raise SystemExit("Sharpest frame has no usable five-point landmarks. No new V1 record.")
    try:
        _, tensor, alignment = align_and_normalize(image, points, processor.config)
    except (ValueError, cv2.error) as exc:
        raise SystemExit(f"Sharpest frame alignment failed: {exc}. No new V1 record.") from exc
    if alignment["template"] != model.profile["alignment"]:
        raise ValueError("Unexpected alignment template")
    vectors = model.embed(tensor[None])
    match = gallery.match(vectors, policy.threshold, policy.margin)[0]
    detection = dict(bbox=dict(zip(("x", "y", "width", "height"), box, strict=True)),
                     quality=face["quality"], student_id=match["student_id"],
                     similarity=max(0., match["cosine"]), appearance=vectors[0].tolist())
    wire = dict(schema_version=1, stream_id="webcam", frame_id=index,
                timestamp_ms=ms, detections=[detection])
    validate_output(wire)
    return wire, [{**face, **match}]


def webcam(processors, model, gallery, policy, out):
    best = None

    def remember(score, image, index, ms, face):
        nonlocal best
        if best is None or score > best[0]:
            best = (score, image.copy(), index, ms, face)

    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            raise SystemExit("Cannot open webcam 0")
        start = time.monotonic()
        for index in range(20):
            ok, frame = cap.read()
            if not ok or frame is None:
                raise SystemExit(f"Webcam failed during warm-up at frame {index}")
        result = None
        for index in range(20, 50):
            ok, image = cap.read()
            if not ok or image is None:
                print(f"Frame {index} skipped - webcam read failed", file=sys.stderr)
                continue
            ms = round(1000 * (time.monotonic() - start))
            result = recognize_frame(image, "webcam", index, ms, processors,
                                     model, gallery, policy, out, on_rejected=remember)
            if result is not None:
                break
    finally:
        cap.release()
    if result is not None:
        wire, details, _ = result
    elif best is not None:
        _, image, index, ms, face = best
        wire, details = blur_proof(image, index, ms, face, processors[1], model, gallery, policy)
        cv2.putText(image, "SG-2 BLUR FALLBACK - DIAGNOSTIC ONLY", (8, image.shape[0]-12),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 175, 255), 2)
    else:
        raise SystemExit("No accepted face or blur candidate in 30 attempts. No new snapshot or V1 record.")
    print_candidates(wire, details, gallery)
    camera(image, wire, details, out)


def camera(image, wire, details, out):
    for detection, detail in zip(wire["detections"], details, strict=True):
        x, y, w, h = map(round, detail["bbox"])
        label = detection["student_id"] or "SKIPPED"
        if detail["cosine"] is not None:
            label += f"  {detail['cosine']:.3f}"
        color = (80, 220, 80) if detail["reason"] == "matched" else (20, 175, 255)
        cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)
        cv2.putText(image, label, (x, max(23, y-6)), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
    if not details:
        cv2.putText(image, "No face detected", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 180, 255), 2)
    if not cv2.imwrite(str(out / "webcam_proof.png"), image):
        raise OSError("Cannot save webcam snapshot")
    record = json.dumps(wire, separators=(",", ":"), allow_nan=False)
    (out / "webcam_v1.json").write_text(record + "\n", encoding="utf-8")
    print(record)


def montage(cards, held, policy, out):
    """Display actual RGB arrays with nearest-neighbor enlargement and no enhancement."""
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    def font(size, bold=False):
        path = fonts / ("segoeuib.ttf" if bold else "segoeui.ttf")
        fallback = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(str(path) if path.exists() else fallback, size)

    cols, width, height = 4, 590, 446
    nrows = (len(cards)+cols-1)//cols
    canvas = Image.new("RGB", (cols*width+64, 250+nrows*height+96), "#edf1f5")
    draw = ImageDraw.Draw(canvas)
    ink, soft = "#122b42", "#465e73"
    big, title, normal, small = font(52, True), font(27, True), font(23), font(20, True)
    draw.rectangle((0, 0, canvas.width, 222), fill=ink)
    draw.text((50, 24), "SG-3   /   Cross-pose face recognition", font=big, fill="white")
    passed = sum(x["status"] == "PASS" for x in held)
    draw.text((52, 110), f"{passed} of {len(held)} held-out crops accepted correctly     |     "
              f"Similarity >= {policy.threshold:.2f}     |     Margin >= {policy.margin:.2f}     |     MobileFaceNet W600K",
              font=title, fill="#94ead6")
    draw.text((52, 164), "Each photo probe is excluded from its gallery. Video predictions are unverified and excluded from the score.",
              font=normal, fill="white")
    for i, (row, probe, ref, pose) in enumerate(cards):
        x, y = 36+i%cols*width, 246+i//cols*height
        video = row["test"] == "video"
        color = "#155c98" if video else "#11725a" if row["status"] == "PASS" else "#a44616"
        draw.rounded_rectangle((x, y, x+width-16, y+height-16), 18, fill="white")
        label = f"VIDEO   /   FRAME {row['frame']}" if video else f"HELD OUT   /   {row['pose']}"
        draw.text((x+22, y+12), label, font=small, fill=color)
        draw.text((x+306, y+12), "REFERENCE   /   "+pose, font=small, fill=soft)
        for offset, pixels in [(22, probe), (306, ref)]:
            canvas.paste(Image.fromarray(pixels).resize((246, 246), Image.Resampling.NEAREST), (x+offset, y+48))
        name = row["predicted"]
        draw.text((x+22, y+301), "Predicted name   "+name, font=title, fill=ink)
        draw.text((x+22, y+345), f"Similarity  {row['similarity']:.4f}       Margin  {row['margin']:.4f}", font=normal, fill=soft)
        state = "MATCHED" if row["reason"] == "matched" else row["reason"].upper().replace("_", " ")
        extra = "UNVERIFIED VIDEO" if video else "Label  "+row["student_id"]
        draw.text((x+22, y+386), state+"    /    "+extra, font=small, fill=color)
    draw.text((52, canvas.height-78), "Left: aligned probe. Right: one reference for the nearest identity. Scores use the full remaining centroid. Private diagnostic.",
              font=normal, fill=soft)
    canvas.save(out / "sg3_proof_matches.png")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--video", type=Path, default=MODULE / "data/video_CR-28.mp4")
    parser.add_argument("--frame", type=int, default=142)
    parser.add_argument("--webcam", action="store_true")
    args = parser.parse_args()
    profile = json.loads((MODULE / "configs/classroom_live_v1.json").read_text())
    settings = profile["sg3"].copy()
    path = ROOT / settings.pop("gallery")
    policy = RecognitionConfig(**settings)
    model = OnnxEmbedder(args.model)
    gallery = Gallery.load(path, model.profile)
    out = MODULE / "output/sg3_proof"
    out.mkdir(exist_ok=True, parents=True)
    processors = make_processors(profile, webcam=args.webcam)
    if args.webcam:
        webcam(processors, model, gallery, policy, out)
        return
    index = args.frame
    image, ms = capture(str(args.video), index)
    wire, faces, crops = recognize_frame(image, "cr28", index, ms, processors,
                                        model, gallery, policy, out)
    samples = read_samples(path, gallery, model)
    rows, cards = evaluate(samples, gallery, policy)
    write_csv(out / "verification.csv", rows)
    held = [x for x in rows if x["test"] == "holdout"]
    video = []
    for f, d in zip(faces, wire["detections"], strict=True):
        if f["reason"] == "matched":
            who = d["student_id"]
            item = dict(test="video", frame=index, face=f["face_index"], predicted=who,
                        similarity=f["cosine"], runner_up=f["runner_up"], margin=f["margin"],
                        reason=f["reason"])
            video.append(item)
            cards.append((item, crops[f["face_index"]], samples[who, "FRONT"][0], "FRONT"))
    montage(cards, held, policy, out)
    summary = dict(model_sha256=model.profile["sha256"], gallery_digest=gallery.digest,
                   threshold=policy.threshold, margin=policy.margin, students=len(gallery.ids),
                   samples=len(samples), video_frame=index, video_detections=len(faces),
                   video_scored=len(crops), video_predictions=video)
    for test in ("self", "holdout", "excluded"):
        group = [x for x in rows if x["test"] == test]
        summary[test] = dict(students=len({x["student_id"] for x in group}), probes=len(group),
                             passed=sum(x["status"] == "PASS" for x in group),
                             reasons=dict(Counter(x["reason"] for x in group)))
    summary["holdout"]["rank1_correct"] = sum(x["top1"] == x["student_id"] for x in held)
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print("Student             Test       Pose   Top 1               Cosine  Margin  Status  Decision")
    for x in rows:
        if x["test"] != "excluded":
            print(f"{x['student_id']:19} {x['test']:10} {x['pose']:6} {x['top1']:19} "
                  f"{x['similarity']:.4f}  {x['margin']:.4f}  {x['status']:6}  {x['predicted']}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
