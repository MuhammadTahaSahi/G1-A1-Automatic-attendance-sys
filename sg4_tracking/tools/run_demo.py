"""Run and verify the real IPC pipeline, and optionally render a synthetic video."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import platform
import sys
import time
import zmq
from common import ROOT, free_endpoint, start_tracker, stop_tracker, tracker_binary, validator
from mock_upstream import scene


def render(image, frame, truth, result):
    import cv2
    image[:] = (24, 29, 37)
    for person in truth:
        b = person["bbox"]
        color = (65, 130, 70) if person["student_id"] == "S001" else ((170, 95, 55) if person["student_id"] == "S002" else (90, 90, 90))
        cv2.rectangle(image, (int(b["x"]), int(b["y"])), (int(b["x"] + b["width"]), int(b["y"] + b["height"])), color, -1)
    for row, track in enumerate(result["tracks"]):
        b = track["bbox"]
        color = (100, 220, 160) if track["observed"] else (50, 170, 230)
        cv2.rectangle(image, (int(b["x"]), int(b["y"])), (int(b["x"] + b["width"]), int(b["y"] + b["height"])), color, 2)
        label = f"T{track['track_id']}  {track['student_id'] or 'pending'}  {track['confidence']:.2f}  {track['state']}"
        cv2.putText(image, label, (405, 32 + row * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        cv2.putText(image, f"T{track['track_id']}", (int(b["x"]) + 2, int(b["y"]) + 14 + row * 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    cv2.putText(image, "SG-4 tracking | synthetic input", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(image, f"Frame {frame['frame_id']:03d} | CPU core {result['processing_ms']:.3f} ms", (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 190, 200), 1, cv2.LINE_AA)
    cv2.putText(image, "Crossing + short occlusion + long absence + unknown rejection", (20, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 190, 200), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracker")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "demo")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_endpoint, output_endpoint = free_endpoint(), free_endpoint()
    while input_endpoint == output_endpoint:
        output_endpoint = free_endpoint()
    validate_in, validate_out = validator("input.schema.json"), validator("output.schema.json")
    process = start_tracker(tracker_binary(args.tracker), input_endpoint, output_endpoint, max_frames=180,
                            output=args.output_dir / "tracks.jsonl")
    writer = None
    try:
        if args.video:
            import cv2
            import numpy as np
            image = np.zeros((430, 720, 3), dtype=np.uint8)
            writer = cv2.VideoWriter(str(args.output_dir / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (720, 430))
            if not writer.isOpened():
                raise RuntimeError("Cannot create demo video")
        latencies, core_times, results = [], [], []
        a_track = None
        b_before = b_after = None
        with zmq.Context() as context:
            with context.socket(zmq.PUSH) as publisher, context.socket(zmq.PULL) as consumer:
                for sock in (publisher, consumer):
                    sock.setsockopt(zmq.LINGER, 0)
                publisher.setsockopt(zmq.SNDTIMEO, 10000)
                consumer.setsockopt(zmq.RCVTIMEO, 10000)
                publisher.connect(input_endpoint)
                consumer.connect(output_endpoint)
                with (args.output_dir / "input.jsonl").open("w", encoding="utf-8") as recording:
                    for frame, truth in scene():
                        validate_in.validate(frame)
                        recording.write(json.dumps(frame) + "\n")
                        start = time.perf_counter()
                        publisher.send_json(frame)
                        result = consumer.recv_json()
                        latencies.append((time.perf_counter() - start) * 1000)
                        validate_out.validate(result)
                        assert result["frame_id"] == frame["frame_id"], "Lost or reordered IPC frame"
                        core_times.append(result["processing_ms"])
                        results.append(result)
                        owners = [t["student_id"] for t in result["tracks"] if t["student_id"]]
                        assert len(owners) == len(set(owners)), "Duplicate identity ownership"
                        assert "WRONG_ID" not in owners and "UNKNOWN" not in owners, "Spurious identity enrolled"
                        for person in truth:
                            observed = [t for t in result["tracks"] if t["observed"]]
                            match = min(observed, key=lambda t: abs(t["bbox"]["x"] - person["bbox"]["x"]) + abs(t["bbox"]["y"] - person["bbox"]["y"]))
                            if person["student_id"] == "UNKNOWN":
                                assert match["student_id"] is None, "Unknown person assigned enrollment"
                            elif match["student_id"]:
                                assert match["student_id"] == person["student_id"], "Identity attached to wrong person"
                                if person["student_id"] == "S001":
                                    a_track = a_track or match["track_id"]
                                    assert a_track == match["track_id"], "S001 continuity lost"
                                elif frame["frame_id"] < 110:
                                    b_before = b_before or match["track_id"]
                                    assert b_before == match["track_id"], "S002 continuity lost before exit"
                                else:
                                    b_after = b_after or match["track_id"]
                                    assert b_after == match["track_id"], "S002 continuity lost after reentry"
                        if writer:
                            render(image, frame, truth, result)
                            writer.write(image)
                            if frame["frame_id"] in (65, 90, 160):
                                cv2.imwrite(str(args.output_dir / f"frame_{frame['frame_id']:03d}.png"), image)
        _, errors = process.communicate(timeout=10)
        if process.returncode:
            raise RuntimeError(errors)
        assert a_track and b_before and b_after and b_before != b_after, "Reentry test did not reconfirm with a fresh track"
        assert all(not t["observed"] for t in results[65]["tracks"] if t["track_id"] == a_track), "Occluded person counted as visible"
        summary = {"status": "passed", "frames": len(results), "transport": "ZeroMQ PUSH/PULL; single JSON message",
                   "S001_track": a_track, "S002_before_exit": b_before, "S002_after_reentry": b_after,
                   "checks": ["crossing continuity", "short occlusion recovery", "long absence expiry and fresh reentry",
                              "unknown rejection", "isolated recognition error resistance", "unique identities", "wire schemas", "ordered IPC"],
                   "mean_core_ms": sum(core_times) / len(core_times), "mean_round_trip_ms": sum(latencies) / len(latencies),
                   "timing_note": f"{platform.platform()} synthetic demo; includes connection startup in round-trip mean; not camera/model throughput"}
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
    except (zmq.Again, AssertionError, RuntimeError) as error:
        print(f"Demo failed: {error}\n{stop_tracker(process)}", file=sys.stderr)
        raise
    finally:
        if writer:
            writer.release()
        stop_tracker(process)


if __name__ == "__main__":
    main()
