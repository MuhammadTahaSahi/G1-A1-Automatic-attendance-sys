"""Controlled re-entry experiment: identity memory off versus on.

Simulated students leave long enough for their tracks to expire, then return.
SG-3 is modeled as a nearest-template recognizer that also sends its embedding
as `appearance`, as the real SG-3 does. Recognition may run only every Nth
frame. An unenrolled person and an unenrolled look-alike of S01 (template
cosine 0.75) test that memory never transfers an identity on appearance alone.
Ground truth is used only for scoring. This measures tracker mechanics on
synthetic embeddings, not classroom recognition accuracy. No camera is opened.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import numpy as np
from common import ROOT, tracker_binary

FPS = 10
DIM = 128
STUDENTS = [f"S{i:02d}" for i in range(1, 7)]


def unit(v):
    return v / np.linalg.norm(v)


def schedule(rng, seconds):
    """Two absences per student of 10-20 s, beyond both profiles' maximum track age."""
    visible = {}
    for student in STUDENTS:
        frames = np.ones(seconds * FPS, bool)
        for low, high in ((20, 70), (100, 150)):
            start = int(rng.uniform(low, high) * FPS)
            frames[start:start + int(rng.uniform(10, 20) * FPS)] = False
        visible[student] = frames
    # The look-alike sits in S01's seat during S01's first absence only, 4 s
    # after S01's track has expired and leaving 4 s before S01 returns, so it
    # tests the memory rather than ordinary track continuity.
    absent = np.flatnonzero(~visible["S01"])
    first = absent[: np.argmax(np.diff(absent) > 1) + 1]
    lookalike = np.zeros(seconds * FPS, bool)
    lookalike[first[0] + 4 * FPS:first[-1] - 4 * FPS] = True
    visible["UNENROLLED"] = np.ones(seconds * FPS, bool)
    visible["LOOKALIKE"] = lookalike
    return visible


def scenario(seed, stride, seconds):
    rng = np.random.default_rng(seed)
    templates = {s: unit(rng.normal(size=DIM)) for s in STUDENTS}
    other = unit(rng.normal(size=DIM))
    other = unit(other - other @ templates["S01"] * templates["S01"])
    people = dict(templates, UNENROLLED=unit(rng.normal(size=DIM)),
                  LOOKALIKE=unit(0.75 * templates["S01"] + np.sqrt(1 - 0.75 ** 2) * other))
    seats = {s: (80 + 170 * (i % 3), 120 + 200 * (i // 3)) for i, s in enumerate(STUDENTS)}
    seats["UNENROLLED"], seats["LOOKALIKE"] = (80, 520), seats["S01"]
    gallery = np.stack([templates[s] for s in STUDENTS])
    visible = schedule(rng, seconds)
    offsets = {p: int(rng.integers(stride)) for p in people}
    rows, truth = [], []
    for f in range(seconds * FPS):
        detections, boxes = [], []
        for person, template in people.items():
            if not visible[person][f]:
                continue
            x, y = seats[person]
            bbox = dict(x=float(x + rng.normal(0, 1.5)), y=float(y + rng.normal(0, 1.5)),
                        width=float(64 + rng.normal(0, 1)), height=float(80 + rng.normal(0, 1)))
            quality = 0.3 if rng.random() < 0.1 else float(rng.uniform(0.55, 0.95))
            d = dict(bbox=bbox, quality=quality, student_id=None, similarity=0.0)
            if quality >= 0.5 and (f + offsets[person]) % stride == 0:
                embedding = unit(template + rng.uniform(0.5, 1.0) * rng.normal(size=DIM) / np.sqrt(DIM))
                cosines = gallery @ embedding
                best = int(np.argmax(cosines))
                d["student_id"] = STUDENTS[best] if cosines[best] >= 0.5 else "UNKNOWN"
                d["similarity"] = float(max(0.0, cosines[best]))
                d["appearance"] = [round(float(v), 5) for v in embedding]
            detections.append(d)
            boxes.append((person, bbox))
        rows.append(dict(schema_version=1, stream_id=f"reentry-{seed}", frame_id=f, timestamp_ms=f * 1000 // FPS,
                         detections=detections))
        truth.append(boxes)
    return rows, truth


def iou(a, b):
    w = max(0.0, min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"]))
    h = max(0.0, min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]))
    return w * h / (a["width"] * a["height"] + b["width"] * b["height"] - w * h)


def score(truth, outputs):
    """Visit latency, wrong-identity frames and SG-5-eligible correct frames."""
    labels = {p: [] for p in list(STUDENTS) + ["UNENROLLED", "LOOKALIKE"]}
    wrong = {"enrolled": 0, "unenrolled": 0, "lookalike": 0}
    # SG-5 marks Present only after 60 consecutive eligible frames and 3 s, so
    # the longest consecutive wrong-identity run is the attendance-relevant risk.
    streak, longest = {p: 0 for p in labels}, 0
    eligible = 0
    for f, (boxes, output) in enumerate(zip(truth, outputs)):
        tracks = [t for t in output["tracks"] if t["observed"]]
        seen = set()
        for person, box in boxes:
            best = max(((iou(box, t["bbox"]), t) for t in tracks if t["track_id"] not in seen),
                       key=lambda pair: pair[0], default=(0.0, None))
            track = best[1] if best[0] >= 0.5 else None
            if track:
                seen.add(track["track_id"])
            identity = track["student_id"] if track else None
            expected = person if person in STUDENTS else None
            if identity and identity != expected:
                wrong["enrolled" if expected else person.lower()] += 1
                streak[person] += 1
                longest = max(longest, streak[person])
            else:
                streak[person] = 0
            if identity and identity == expected and track["confidence"] >= 0.8:
                eligible += 1
            labels[person].append((f, identity == expected and identity is not None))
    first, returns, never = [], [], 0
    for student in STUDENTS:
        visit, previous = None, None
        for f, correct in labels[student]:
            if previous is None or f != previous + 1:
                visit = dict(start=f, done=False, first=previous is None)
                (first if visit["first"] else returns).append(visit)
            if correct and not visit["done"]:
                visit.update(done=True, latency_ms=(f - visit["start"]) * 1000 // FPS)
            previous = f
    for visit in returns:
        never += not visit["done"]
    latency = lambda visits: [v["latency_ms"] for v in visits if v["done"]]
    return dict(first=latency(first), returns=latency(returns), returns_total=len(returns),
                returns_unconfirmed=never, wrong=wrong, longest_wrong=longest, eligible=eligible,
                core_ms=statistics.fmean(o["processing_ms"] for o in outputs))


def replay(binary, frames, config, config_path):
    """Stream frames through stdin/stdout; inputs with embeddings are too large to keep."""
    config_path.write_text(json.dumps(config), encoding="utf-8")
    process = subprocess.run([str(binary), "replay", "--input", "-", "--output", "-", "--config", str(config_path)],
                             input=frames, capture_output=True, text=True, timeout=300)
    if process.returncode:
        raise RuntimeError(process.stderr)
    return [json.loads(line) for line in process.stdout.splitlines()]


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--strides", default="1,3,6", help="recognition runs every Nth frame per face")
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--window-ms", type=int, default=60000)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "reentry_experiment")
    args = parser.parse_args()
    binary = tracker_binary(args.binary)
    load = lambda name: json.loads((ROOT / "config" / name).read_text(encoding="utf-8"))
    profiles = {"legacy": load("default.json"), "observation": load("observation.json")}
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for stride in [int(s) for s in args.strides.split(",")]:
        runs = {}
        for seed in range(args.seeds):
            rows, truth = scenario(seed, stride, args.seconds)
            frames = "".join(json.dumps(r) + "\n" for r in rows)
            for profile, base in profiles.items():
                for memory in (False, True):
                    config = dict(base, reentry_window_ms=args.window_ms if memory else 0)
                    outputs = replay(binary, frames, config, args.output / "config.json")
                    runs.setdefault((profile, memory), []).append(score(truth, outputs))
        for (profile, memory), scores in runs.items():
            returns = [v for s in scores for v in s["returns"]]
            first = [v for s in scores for v in s["first"]]
            results.append(dict(
                stride=stride, profile=profile, memory=memory, seeds=args.seeds,
                returns=sum(s["returns_total"] for s in scores),
                returns_unconfirmed=sum(s["returns_unconfirmed"] for s in scores),
                return_latency_median_ms=percentile(returns, 50), return_latency_p90_ms=percentile(returns, 90),
                first_latency_median_ms=percentile(first, 50),
                wrong_identity_frames={k: sum(s["wrong"][k] for s in scores) for k in scores[0]["wrong"]},
                longest_wrong_streak_frames=max(s["longest_wrong"] for s in scores),
                eligible_correct_frames=sum(s["eligible"] for s in scores),
                core_mean_ms=statistics.fmean(s["core_ms"] for s in scores)))
    report = dict(scope=__doc__.strip().splitlines()[0], fps=FPS, embedding_dimensions=DIM, seconds=args.seconds,
                  window_ms=args.window_ms, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), results=results)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("| Stride | Profile | Memory | Returns | Unconfirmed | Return median ms | Return p90 ms | "
          "First-visit median ms | Wrong frames (enrolled/unenrolled/look-alike) | Longest wrong run | "
          "Eligible frames | Core ms |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for r in results:
        w = r["wrong_identity_frames"]
        print(f"| {r['stride']} | {r['profile']} | {'on' if r['memory'] else 'off'} | {r['returns']} | "
              f"{r['returns_unconfirmed']} | {r['return_latency_median_ms']:.0f} | {r['return_latency_p90_ms']:.0f} | "
              f"{r['first_latency_median_ms']:.0f} | {w['enrolled']}/{w['unenrolled']}/{w['lookalike']} | "
              f"{r['longest_wrong_streak_frames']} | {r['eligible_correct_frames']} | {r['core_mean_ms']:.3f} |")
    print(f"Saved {args.output / 'results.json'}")


if __name__ == "__main__":
    main()
