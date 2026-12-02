"""Deterministic SG-3 mock: crossings, occlusion, reentry, and unknown faces."""
from __future__ import annotations
import argparse
import json
import random
import time
from pathlib import Path


def scene(frames: int = 180, fps: float = 30.0, seed: int = 7):
    rng = random.Random(seed)
    for index in range(frames):
        detections, truth = [], []
        people = [
            ("S001", 100 + index * 2.0, 130.0, [1.0, 0.0, 0.0], not 60 <= index < 67),
            ("S002", 460 - index * 2.0, 138.0, [0.0, 1.0, 0.0], not 110 <= index < 151),
            ("UNKNOWN", 560.0, 290.0, [0.0, 0.0, 1.0], True),
        ]
        for student, x, y, appearance, visible in people:
            if not visible:
                continue
            bbox = {"x": x + rng.uniform(-0.5, 0.5), "y": y + rng.uniform(-0.5, 0.5), "width": 40.0, "height": 50.0}
            identity = student
            if student != "UNKNOWN":
                if index % 7 == 3:
                    identity = None  # SG-3 skipped recognition this frame.
                elif index in (22, 85):
                    identity = "WRONG_ID"  # Isolated recognition errors.
            detections.append({"bbox": bbox, "quality": 0.9, "student_id": identity,
                               "similarity": 0.95 if identity not in (None, "UNKNOWN") else 0.0,
                               "appearance": appearance})
            truth.append({"student_id": student, "bbox": bbox})
        rng.shuffle(detections)
        yield ({"schema_version": 1, "stream_id": "mock-classroom", "frame_id": index,
                "timestamp_ms": round(index * 1000 / fps), "detections": detections}, truth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, help="Write JSONL instead of publishing")
    parser.add_argument("--truth", type=Path, help="Optional ground truth JSONL")
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:5555")
    parser.add_argument("--pattern", choices=("pub", "push"), default="pub")
    parser.add_argument("--warmup", type=float, default=1.0, help="PUB subscription warmup seconds")
    args = parser.parse_args()
    if args.frames < 1 or not 0 < args.fps <= 1000 or args.warmup < 0:
        parser.error("frames must be positive, fps must be in (0,1000], and warmup cannot be negative")
    from common import validator
    validate = validator("input.schema.json")
    out = truth_out = context = publisher = None
    try:
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            out = args.output.open("w", encoding="utf-8")
        else:
            import zmq
            context = zmq.Context()
            publisher = context.socket(zmq.PUB if args.pattern == "pub" else zmq.PUSH)
            publisher.setsockopt(zmq.SNDHWM, 1000)
            publisher.setsockopt(zmq.SNDTIMEO, 5000)
            if args.pattern == "pub":
                publisher.bind(args.endpoint)
                time.sleep(args.warmup)
            else:
                publisher.connect(args.endpoint)
        if args.truth:
            args.truth.parent.mkdir(parents=True, exist_ok=True)
            truth_out = args.truth.open("w", encoding="utf-8")
        next_send = time.perf_counter()
        for frame, truth in scene(args.frames, args.fps, args.seed):
            validate.validate(frame)
            serialized = json.dumps(frame, separators=(",", ":"), allow_nan=False)
            if out:
                out.write(serialized + "\n")
            else:
                publisher.send_string(serialized)
                next_send += 1 / args.fps
                time.sleep(max(0, next_send - time.perf_counter()))
            if truth_out:
                truth_out.write(json.dumps({"frame_id": frame["frame_id"], "people": truth}) + "\n")
    finally:
        if out:
            out.close()
        if truth_out:
            truth_out.close()
        if publisher:
            publisher.close(linger=1000)
        if context:
            context.term()


if __name__ == "__main__":
    main()

