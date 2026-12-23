"""Classroom attendance with a stronger detector/recognizer (SCRFD-10G + ArcFace ResNet-50).

Why this exists
---------------
The app's SG3 recognizer is MobileFaceNet (InsightFace buffalo_sc). On the CR28
classroom video the faces are ~25-40 px tall, and MobileFaceNet's best cosine
over the whole hour never reached the 0.65 match threshold, so every face became
UNKNOWN. This runner swaps in the InsightFace buffalo_l pair:

  * det_10g.onnx  - SCRFD-10G detector with 5 landmarks (better on small faces)
  * w600k_r50.onnx - ArcFace ResNet-50 trained on WebFace600K (much stronger on
                     low-resolution faces than MobileFaceNet)

and enrolls every usable photo per student (front/left/right, plus a mirrored
copy), matching against the best sample of each student instead of one centroid.
Faces are tracked between sampled frames and a student is marked Present only
after several consistent votes, so a single lucky match cannot mark anyone.

Only numpy, OpenCV and onnxruntime are needed (already in .venv).

Usage (from the repository root):
    .venv\\Scripts\\python.exe integration\\r50_attendance.py ^
        --video <classroom-video.mp4> --photos <student-photo-folder> ^
        --max-seconds 300 --fps 1

Outputs go to integration\\output\\r50_attendance_<time>\\ :
    attendance.csv           one row per student, Present/Absent + evidence
    summary.json             settings, timings, counts
    evidence_sheet.jpg       each student's enrolment photo next to the best
                             video crops that matched them (check these by eye)
    review.mp4               720p annotated video at the processed frame rate
    observations.jsonl       every face: time, box, best student, cosine
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
# Same folder SG3 uses for the R50 weights (root layout; older checkouts used modules/).
SG3_ROOT = ROOT / 'sg3_face_recognition' if (ROOT / 'sg3_face_recognition').is_dir() else ROOT / 'modules' / 'sg3_face_recognition'
ASSET_DIR = SG3_ROOT / 'assets' / 'buffalo_l'
PACK_URL = 'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip'
MODEL_SHA256 = {
    'det_10g.onnx': '5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91',
    'w600k_r50.onnx': '4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43',
}
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


# --------------------------------------------------------------------------- models
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def ensure_models(asset_dir=ASSET_DIR):
    asset_dir.mkdir(parents=True, exist_ok=True)
    missing = [n for n, s in MODEL_SHA256.items()
               if not (asset_dir / n).is_file() or sha256(asset_dir / n) != s]
    if not missing:
        return asset_dir
    print(f'Downloading InsightFace buffalo_l (~290 MB) from {PACK_URL} ...', flush=True)
    req = urllib.request.Request(PACK_URL, headers={'User-Agent': 'attendance-r50/1.0'})
    buf = io.BytesIO()
    with urllib.request.urlopen(req, timeout=120) as r:
        total = int(r.headers.get('Content-Length') or 0)
        while block := r.read(1 << 20):
            buf.write(block)
            if total:
                print(f'\r  {buf.tell() / 1e6:6.0f} / {total / 1e6:.0f} MB', end='', flush=True)
    print()
    with zipfile.ZipFile(buf) as z:
        for name in missing:
            member = next(m for m in z.namelist() if m.endswith(name))
            data = z.read(member)
            if hashlib.sha256(data).hexdigest() != MODEL_SHA256[name]:
                raise RuntimeError(f'{name}: checksum mismatch')
            (asset_dir / name).write_bytes(data)
    (asset_dir / 'SOURCE.json').write_text(json.dumps({
        'url': PACK_URL, 'files': MODEL_SHA256,
        'license': 'InsightFace pretrained models: non-commercial research use only',
    }, indent=2) + '\n', encoding='utf-8')
    return asset_dir


def session(path, threads):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opt.log_severity_level = 3  # silence harmless dynamic-shape warnings
    return ort.InferenceSession(str(path), sess_options=opt, providers=['CPUExecutionProvider'])


class SCRFD:
    """SCRFD-10G with keypoints; standard InsightFace decoding."""
    strides = (8, 16, 32)

    def __init__(self, path, threads):
        self.sess = session(path, threads)
        self.input = self.sess.get_inputs()[0].name
        self.outputs = [o.name for o in self.sess.get_outputs()]
        self._centers = {}

    def _anchor_centers(self, h, w, stride):
        key = (h, w, stride)
        if key not in self._centers:
            fh, fw = h // stride, w // stride
            yy, xx = np.mgrid[:fh, :fw]
            c = (np.stack([xx, yy], -1).reshape(-1, 2) * stride).astype(np.float32)
            self._centers[key] = np.repeat(c, 2, axis=0)  # 2 anchors per cell
        return self._centers[key]

    def detect(self, bgr, long_side=1920, score_thr=0.5, nms_thr=0.4):
        h, w = bgr.shape[:2]
        scale = long_side / max(h, w)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        W, H = -(-nw // 32) * 32, -(-nh // 32) * 32
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128.0, (W, H), (127.5, 127.5, 127.5), swapRB=True)
        out = self.sess.run(self.outputs, {self.input: blob})
        boxes, scores, kpss = [], [], []
        for i, s in enumerate(self.strides):
            sc = out[i].reshape(-1)
            keep = np.where(sc >= score_thr)[0]
            if not len(keep):
                continue
            c = self._anchor_centers(H, W, s)[keep]
            d = out[i + 3].reshape(-1, 4)[keep] * s
            k = out[i + 6].reshape(-1, 10)[keep] * s
            boxes.append(np.stack([c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]], 1))
            kpss.append((k.reshape(-1, 5, 2) + c[:, None, :]))
            scores.append(sc[keep])
        if not boxes:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32)
        boxes, scores, kpss = np.concatenate(boxes) / scale, np.concatenate(scores), np.concatenate(kpss) / scale
        xywh = np.c_[boxes[:, :2], boxes[:, 2:] - boxes[:, :2]]
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), score_thr, nms_thr)
        idx = np.array(idx).reshape(-1)
        return boxes[idx].astype(np.float32), scores[idx].astype(np.float32), kpss[idx].astype(np.float32)


class ArcFace:
    def __init__(self, path, threads):
        self.sess = session(path, threads)
        self.input = self.sess.get_inputs()[0].name

    @staticmethod
    def align(bgr, kps):
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
        if M is None:
            return None
        return cv2.warpAffine(bgr, M, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0)

    def embed(self, faces, flip=False, batch=32):
        if not faces:
            return np.zeros((0, 512), np.float32)
        out = []
        for i in range(0, len(faces), batch):
            chunk = faces[i:i + batch]
            blob = cv2.dnn.blobFromImages(chunk, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            e = self.sess.run(None, {self.input: blob})[0]
            if flip:
                e = e + self.sess.run(None, {self.input: np.ascontiguousarray(blob[:, :, :, ::-1])})[0]
            out.append(e)
        e = np.concatenate(out).astype(np.float32)
        return e / np.linalg.norm(e, axis=1, keepdims=True)


# --------------------------------------------------------------------------- enrolment
def imread(path):
    data = np.fromfile(str(path), np.uint8)  # handles non-ASCII Windows paths
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def build_gallery(photo_root, det, rec):
    ids, vecs, report, thumbs = [], [], [], {}
    for student_dir in sorted(p for p in Path(photo_root).iterdir() if p.is_dir()):
        sid = student_dir.name
        for img_path in sorted(p for p in student_dir.iterdir() if p.suffix.lower() in IMAGE_EXT):
            img = imread(img_path)
            if img is None:
                report.append({'student': sid, 'photo': img_path.name, 'status': 'unreadable'})
                continue
            # Photos can be large close-ups: try a couple of detector scales.
            best = None
            for side in (640, 1280):
                b, s, k = det.detect(img, long_side=side, score_thr=0.4)
                if len(b):
                    areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                    j = int(np.argmax(areas * s))
                    best = (b[j], s[j], k[j])
                    break
            if best is None:
                report.append({'student': sid, 'photo': img_path.name, 'status': 'no_face'})
                continue
            face = rec.align(img, best[2])
            if face is None:
                report.append({'student': sid, 'photo': img_path.name, 'status': 'align_failed'})
                continue
            ids.append(sid)
            vecs.append(rec.embed([face], flip=True)[0])
            thumbs.setdefault(sid, face)
            report.append({'student': sid, 'photo': img_path.name, 'status': 'enrolled',
                           'det_score': round(float(best[1]), 3)})
    if not vecs:
        raise SystemExit('No usable enrolment photos found under ' + str(photo_root))
    return ids, np.stack(vecs), report, thumbs


class Matcher:
    def __init__(self, ids, vecs):
        self.students = sorted(set(ids))
        self.col = np.array([self.students.index(i) for i in ids])
        self.vecs = vecs

    def scores(self, emb):
        """Per-student similarity = best over that student's enrolment samples."""
        sims = emb @ self.vecs.T
        per = np.full((len(emb), len(self.students)), -1.0, np.float32)
        for j in range(len(self.students)):
            per[:, j] = sims[:, self.col == j].max(1)
        return per


# --------------------------------------------------------------------------- tracking
def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


class Track:
    __slots__ = ('tid', 'box', 'last_t', 'first_t', 'hits', 'votes', 'vote_sum', 'emb_sum')

    def __init__(self, tid, box, t):
        self.tid, self.box, self.last_t, self.first_t, self.hits = tid, box, t, t, 0
        self.votes = defaultdict(int)
        self.vote_sum = defaultdict(float)
        self.emb_sum = None

    def identity(self, min_votes, min_ratio, min_support=0.0):
        if not self.votes:
            return None, 0, 0.0
        sid = max(self.vote_sum, key=self.vote_sum.get)
        n = self.votes[sid]
        total = sum(self.votes.values())
        # min_support: share of ALL the track's sightings that voted for this
        # student. A real student votes on 40-100% of sightings; a look-alike
        # stranger only on the occasional good frame (13% in the CR28 check).
        if n >= min_votes and n / max(total, 1) >= min_ratio and n / max(self.hits, 1) >= min_support:
            return sid, n, self.vote_sum[sid] / n
        return None, n, self.vote_sum[sid] / n


class Tracker:
    def __init__(self, max_gap_s=8.0, min_iou=0.2):
        self.tracks, self.next_id, self.max_gap, self.min_iou = [], 1, max_gap_s, min_iou

    def update(self, boxes, t):
        live = [tr for tr in self.tracks if t - tr.last_t <= self.max_gap]
        assigned = [None] * len(boxes)
        if live and len(boxes):
            m = iou(boxes, np.stack([tr.box for tr in live]))
            for _ in range(min(m.shape)):
                i, j = np.unravel_index(np.argmax(m), m.shape)
                if m[i, j] < self.min_iou:
                    break
                assigned[i] = live[j]
                m[i, :], m[:, j] = -1, -1
        for i, b in enumerate(boxes):
            tr = assigned[i]
            if tr is None:
                tr = Track(self.next_id, b, t); self.next_id += 1; self.tracks.append(tr)
                assigned[i] = tr
            tr.box, tr.last_t = b, t
            tr.hits += 1
        return assigned


# --------------------------------------------------------------------------- decision
def claims_from_tracks(tracks, args):
    claims = defaultdict(list)
    for tr in tracks:
        sid, n, mean = tr.identity(args.min_votes, args.min_ratio, args.min_support)
        if sid:
            claims[sid].append({'track': tr.tid, 'votes': n, 'support': round(n / max(tr.hits, 1), 2),
                                'mean_cos': round(mean, 3), 'from': round(tr.first_t, 1), 'to': round(tr.last_t, 1)})
    return claims


def decide(students, per_student_frames, track_claims, weak_votes, args):
    """Present: a confirmed track or enough strong matches. Review: only weak,
    unconfirmed votes (a person should look at the video). Absent: nothing."""
    rows = []
    for sid in students:
        frames = per_student_frames.get(sid, [])
        claims = track_claims.get(sid, [])
        if claims or len(frames) >= args.min_frames:
            status = 'Present'
        elif weak_votes.get(sid, 0) >= args.min_votes:
            status = 'Review'
        else:
            status = 'Absent'
        times = [f[0] for f in frames]
        rows.append({
            'student': sid, 'status': status,
            'strong_matches': len(frames),
            'best_cosine': round(max((f[1] for f in frames), default=0.0), 3),
            'confirmed_tracks': len(claims),
            'max_track_votes': max((c['votes'] for c in claims), default=0),
            'weak_votes': int(weak_votes.get(sid, 0)),
            'first_seen': fmt_t(min(times)) if times else '',
            'last_seen': fmt_t(max(times)) if times else '',
        })
    return rows


def rescore(args):
    """Re-apply the decision rules to a finished run's observations.jsonl (no video needed)."""
    out = Path(args.rescore)
    summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    students = [r['student'] for r in summary['attendance']]
    obs = [json.loads(l) for l in open(out / 'observations.jsonl', encoding='utf-8') if l.strip()]
    tracks = {}
    per_student_frames = defaultdict(list)
    for o in obs:
        tr = tracks.get(o['track'])
        if tr is None:
            tr = tracks[o['track']] = Track(o['track'], None, o['t'])
        tr.last_t = o['t']; tr.hits += 1
        if o['status'] != 'unknown':
            tr.votes[o['best']] += 1; tr.vote_sum[o['best']] += o['cos']
        if o['status'] == 'match':
            per_student_frames[o['best']].append((o['t'], o['cos']))
    track_claims = claims_from_tracks(tracks.values(), args)
    weak_votes = defaultdict(int)
    for tr in tracks.values():
        for sid, n in tr.votes.items():
            weak_votes[sid] += n
    rows = decide(students, per_student_frames, track_claims, weak_votes, args)
    with open(out / 'attendance.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    old = {r['student']: r['status'] for r in summary['attendance']}
    sheet_path = out / 'evidence_sheet.jpg'
    sheet = cv2.imread(str(sheet_path))
    for i, r in enumerate(rows):
        if sheet is not None and old.get(r['student']) != r['status']:
            cv2.rectangle(sheet, (0, i * 150), (300, i * 150 + 24), (255, 255, 255), -1)
            colour = {'Present': (0, 140, 0), 'Review': (0, 140, 230)}.get(r['status'], (0, 0, 200))
            cv2.putText(sheet, f"{r['student']}  [{r['status']}]", (2, i * 150 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
    if sheet is not None:
        cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    summary.update(attendance=rows, track_claims=track_claims,
                   present=sum(r['status'] == 'Present' for r in rows),
                   review=sum(r['status'] == 'Review' for r in rows),
                   rescored_with={k: getattr(args, k) for k in ('min_votes', 'min_ratio', 'min_support', 'min_frames')})
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print_table(rows, f"Rescored {out}")
    return summary


def print_table(rows, title):
    print('=' * 72)
    print(title)
    print(f"Present {sum(r['status'] == 'Present' for r in rows)}, Review {sum(r['status'] == 'Review' for r in rows)}, "
          f"Absent {sum(r['status'] == 'Absent' for r in rows)}  (of {len(rows)})")
    print('-' * 72)
    print(f"{'student':16s} {'status':8s} {'matches':>7s} {'best':>5s} {'tracks':>6s}  first   last")
    for r in rows:
        print(f"{r['student']:16s} {r['status']:8s} {r['strong_matches']:7d} {r['best_cosine']:5.2f} "
              f"{r['confirmed_tracks']:6d}  {r['first_seen']:7s} {r['last_seen']}")
    print('=' * 72)


# --------------------------------------------------------------------------- main run
def fmt_t(s):
    return f'{int(s // 60):02d}:{s % 60:04.1f}'


def run(args):
    t_start = time.time()
    out = Path(args.output or ROOT / 'integration' / 'output' / f"r50_attendance_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    assets = ensure_models()
    det = SCRFD(assets / 'det_10g.onnx', args.threads)
    rec = ArcFace(assets / 'w600k_r50.onnx', args.threads)

    print('Enrolling students ...', flush=True)
    ids, vecs, enrol_report, thumbs = build_gallery(args.photos, det, rec)
    matcher = Matcher(ids, vecs)
    S = matcher.students
    n_ok = sum(r['status'] == 'enrolled' for r in enrol_report)
    print(f'  {len(S)} students, {n_ok}/{len(enrol_report)} photos enrolled', flush=True)
    for r in enrol_report:
        if r['status'] != 'enrolled':
            print(f"  skipped {r['student']}/{r['photo']}: {r['status']}")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f'Cannot open video {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps
    if args.max_seconds:
        duration = min(duration, args.max_seconds)
    step = max(1, int(round(fps / args.fps)))
    planned = int(duration * fps) // step
    print(f'Video: {n_frames} frames @ {fps:.2f} fps ({duration / 60:.1f} min). '
          f'Processing every {step}th frame -> ~{planned} frames', flush=True)

    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(str(out / 'review.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (1280, 720))
    obs_file = open(out / 'observations.jsonl', 'w', encoding='utf-8')
    tracker = Tracker(max_gap_s=args.track_gap)
    per_student_frames = defaultdict(list)      # sid -> [(t, cos)] of strict per-frame matches
    best_crops = defaultdict(list)              # sid -> [(cos, t, crop)]
    all_best = []
    frame_idx, processed, n_faces = -1, 0, 0
    t_det = t_rec = 0.0
    while True:
        frame_idx += 1
        if frame_idx / fps > duration:
            break
        if frame_idx % step:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_idx / fps
        a = time.time()
        boxes, dscores, kpss = det.detect(frame, long_side=args.det_size, score_thr=args.det_thr)
        t_det += time.time() - a
        short = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) if len(boxes) else np.zeros(0)
        usable = np.where(short >= args.min_face)[0]
        faces, keep = [], []
        for i in usable:
            f = rec.align(frame, kpss[i])
            if f is not None:
                faces.append(f); keep.append(i)
        a = time.time()
        emb = rec.embed(faces, flip=args.flip)
        t_rec += time.time() - a
        tracks = tracker.update(boxes[keep], t) if keep else []
        labels = {}
        if len(emb):
            per = matcher.scores(emb)
            order = np.argsort(-per, axis=1)
            best = per[np.arange(len(per)), order[:, 0]]
            second = per[np.arange(len(per)), order[:, 1]] if per.shape[1] > 1 else np.full(len(per), -1.0)
            # one face per student per frame: greedy by score
            taken = set()
            for r in np.argsort(-best):
                sid = S[order[r, 0]]
                cos, gap = float(best[r]), float(best[r] - second[r])
                tr = tracks[r]
                all_best.append(cos)
                status = 'unknown'
                if cos >= args.vote_thr and gap >= args.margin and sid not in taken:
                    taken.add(sid)
                    tr.votes[sid] += 1
                    tr.vote_sum[sid] += cos
                    status = 'vote'
                    if cos >= args.match_thr:
                        status = 'match'
                        per_student_frames[sid].append((t, cos))
                        x1, y1, x2, y2 = boxes[keep[r]].astype(int)
                        pad = int(0.25 * (x2 - x1))
                        crop = frame[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
                        lst = best_crops[sid]
                        if len(lst) < 6 or cos > lst[-1][0]:
                            lst.append((cos, t, cv2.resize(crop, (112, 112)) if crop.size else faces[r]))
                            lst.sort(key=lambda z: -z[0])
                            del lst[6:]
                labels[r] = (sid, cos, status)
                obs_file.write(json.dumps({'t': round(t, 2), 'track': tr.tid,
                                           'box': [round(float(v), 1) for v in boxes[keep[r]]],
                                           'best': sid, 'cos': round(cos, 4), 'margin': round(gap, 4),
                                           'status': status}) + '\n')
        n_faces += len(boxes)
        processed += 1
        if writer is not None:
            vis = frame.copy()
            for b in boxes:
                cv2.rectangle(vis, tuple(b[:2].astype(int)), tuple(b[2:].astype(int)), (90, 90, 90), 2)
            for r, (sid, cos, status) in labels.items():
                tr = tracks[r]
                tsid, _, _ = tr.identity(args.min_votes, args.min_ratio, args.min_support)
                b = boxes[keep[r]].astype(int)
                if tsid:
                    color, text = (40, 200, 40), f'{tsid}'
                elif status != 'unknown':
                    color, text = (0, 200, 255), f'{sid}? {cos:.2f}'
                else:
                    continue
                cv2.rectangle(vis, tuple(b[:2]), tuple(b[2:]), color, 3)
                cv2.putText(vis, text, (b[0], b[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6, cv2.LINE_AA)
                cv2.putText(vis, text, (b[0], b[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)
            cv2.putText(vis, f'{fmt_t(t)}  faces {len(boxes)}', (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4, cv2.LINE_AA)
            writer.write(cv2.resize(vis, (1280, 720), interpolation=cv2.INTER_AREA))
        if processed % 10 == 0 or processed == 1:
            el = time.time() - t_start
            rate = processed / max(el, 1e-6)
            present_now = len({tr.identity(args.min_votes, args.min_ratio, args.min_support)[0] for tr in tracker.tracks} - {None})
            print(f'\r[{fmt_t(t)}/{fmt_t(duration)}] frame {processed}/{planned}  faces {len(boxes):3d}  '
                  f'identified so far {present_now:2d}/{len(S)}  {rate:.2f} fr/s  '
                  f'ETA {(planned - processed) / max(rate, 1e-6) / 60:5.1f} min   ', end='', flush=True)
    print()
    cap.release(); obs_file.close()
    if writer is not None:
        writer.release()

    # ---------------------------------------------------------------- attendance decision
    track_claims = claims_from_tracks(tracker.tracks, args)
    weak_votes = defaultdict(int)
    for tr in tracker.tracks:
        for sid, n in tr.votes.items():
            weak_votes[sid] += n
    rows = decide(S, per_student_frames, track_claims, weak_votes, args)
    with open(out / 'attendance.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # ---------------------------------------------------------------- evidence sheet
    tiles = []
    for sid in S:
        row = np.full((150, 112 * 7 + 70, 3), 255, np.uint8)
        if sid in thumbs:
            row[30:142, :112] = thumbs[sid]
        for k, (cos, tt, crop) in enumerate(best_crops.get(sid, [])):
            x = 112 * (k + 1) + 70
            row[30:142, x:x + 112] = crop
            cv2.putText(row, f'{cos:.2f} {fmt_t(tt)}', (x + 2, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        st = next(r['status'] for r in rows if r['student'] == sid)
        cv2.putText(row, f'{sid}  [{st}]', (2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    {'Present': (0, 140, 0), 'Review': (0, 140, 230)}.get(st, (0, 0, 200)), 1, cv2.LINE_AA)
        tiles.append(row)
    cv2.imwrite(str(out / 'evidence_sheet.jpg'), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])

    hist, edges = np.histogram(all_best, bins=np.arange(-0.1, 1.0001, 0.05))
    summary = {
        'video': str(args.video), 'photos': str(args.photos), 'output': str(out),
        'models': {'detector': 'SCRFD-10G (buffalo_l det_10g.onnx)', 'recognizer': 'ArcFace R50 (buffalo_l w600k_r50.onnx)'},
        'settings': {k: v for k, v in vars(args).items() if k not in ('video', 'photos', 'output')},
        'students': len(S), 'enrolled_photos': n_ok, 'enrolment': enrol_report,
        'video_fps': fps, 'seconds_processed': round(duration, 1), 'frames_processed': processed,
        'faces_detected': n_faces, 'faces_recognised_attempts': len(all_best),
        'tracks': len(tracker.tracks),
        'present': sum(r['status'] == 'Present' for r in rows),
        'review': sum(r['status'] == 'Review' for r in rows),
        'attendance': rows, 'track_claims': track_claims,
        'best_cosine_histogram': {f'{edges[i]:.2f}': int(h) for i, h in enumerate(hist)},
        'time_seconds': {'total': round(time.time() - t_start, 1), 'detect': round(t_det, 1), 'recognise': round(t_rec, 1)},
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print_table(rows, f"Present {summary['present']}/{len(S)}  frames {processed}, faces {n_faces}, {summary['time_seconds']['total'] / 60:.1f} min")
    print('Results in', out)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video')
    p.add_argument('--photos', help='folder with one sub-folder of photos per student')
    p.add_argument('--rescore', help='re-apply decision rules to an existing output folder (no video needed)')
    p.add_argument('--output')
    p.add_argument('--fps', type=float, default=2.0, help='frames per second to analyse (default 2)')
    p.add_argument('--max-seconds', type=float, default=0, help='only process the first N seconds (0 = all)')
    p.add_argument('--det-size', type=int, default=1920, help='detector long side in pixels')
    p.add_argument('--det-thr', type=float, default=0.5)
    p.add_argument('--min-face', type=float, default=18, help='smallest face side (px) sent to recognition')
    p.add_argument('--match-thr', type=float, default=0.40, help='cosine for a strong per-frame match')
    p.add_argument('--vote-thr', type=float, default=0.30, help='cosine for a track identity vote')
    p.add_argument('--margin', type=float, default=0.06, help='best minus second-best student cosine')
    p.add_argument('--min-votes', type=int, default=4, help='votes a track needs to confirm a student')
    p.add_argument('--min-ratio', type=float, default=0.6, help='share of the track votes for that student')
    p.add_argument('--min-support', type=float, default=0.3, help="share of a track's sightings that must vote for the student")
    p.add_argument('--min-frames', type=int, default=6, help='strong matches that also mark Present')
    p.add_argument('--track-gap', type=float, default=8.0, help='seconds a lost track is kept')
    p.add_argument('--flip', action='store_true', help='mirror test-time augmentation (2x slower)')
    p.add_argument('--no-video', action='store_true', help='skip writing review.mp4')
    p.add_argument('--threads', type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = p.parse_args(argv)
    if args.rescore:
        return rescore(args)
    if not (args.video and args.photos):
        p.error('--video and --photos are required (or use --rescore DIR)')
    return run(args)


if __name__ == '__main__':
    main()
