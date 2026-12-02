"""SG-5 integration example: inspect track observations, without deciding attendance."""
import argparse
import json
from pathlib import Path
import zmq
from common import validator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:5556")
    parser.add_argument("--pattern", choices=("sub", "pull"), default="sub")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    validate = validator("output.schema.json")
    out = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out = args.output.open("w", encoding="utf-8")
    try:
        with zmq.Context() as context:
            with context.socket(zmq.SUB if args.pattern == "sub" else zmq.PULL) as consumer:
                consumer.setsockopt(zmq.LINGER, 0)
                if args.pattern == "sub":
                    consumer.setsockopt_string(zmq.SUBSCRIBE, "")
                consumer.connect(args.endpoint)
                count = 0
                while not args.max_frames or count < args.max_frames:
                    message = consumer.recv_json()
                    validate.validate(message)
                    if out:
                        out.write(json.dumps(message) + "\n")
                        out.flush()
                    present_observations = [t for t in message["tracks"] if t["observed"] and t["identity_state"] == "confirmed"]
                    print(f"frame {message['frame_id']}: " + ", ".join(
                        f"{t['student_id']} / track {t['track_id']} / votes {t['confidence']:.2f} / seen {t['frames_seen']}"
                        for t in present_observations), flush=True)
                    count += 1
    except KeyboardInterrupt:
        pass
    finally:
        if out:
            out.close()


if __name__ == "__main__":
    main()

