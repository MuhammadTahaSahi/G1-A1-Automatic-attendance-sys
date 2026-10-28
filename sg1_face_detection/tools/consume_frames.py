"""SG-2 input example: validate SG-1 boxes and load the corresponding original frame."""
import argparse
from pathlib import Path
import cv2
import zmq
from sg1_face_detection.frames import default_frame_root, read_frame, FrameUnavailable
from sg1_face_detection.protocol import validate_message
from sg1_face_detection.cli import annotate
from sg1_face_detection.detector import Face


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:5501")
    parser.add_argument("--pattern", choices=("sub", "pull"), default="sub")
    parser.add_argument("--frame-dir", type=Path, default=default_frame_root())
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    count = 0
    try:
        with zmq.Context() as context:
            with context.socket(zmq.SUB if args.pattern == "sub" else zmq.PULL) as receiver:
                receiver.setsockopt(zmq.LINGER, 0)
                if args.pattern == "sub":
                    receiver.setsockopt_string(zmq.SUBSCRIBE, "")
                receiver.connect(args.endpoint)
                while not args.max_frames or count < args.max_frames:
                    message = receiver.recv_json()
                    validate_message(message)
                    try:
                        image = read_frame(message["frame"], args.frame_dir)
                    except FrameUnavailable as error:
                        print(f"Dropped expired frame {message['frame_id']}: {error}", flush=True)
                        continue
                    print(f"SG-1 frame {message['frame_id']}: {len(message['faces'])} face boxes; original {image.shape[1]}x{image.shape[0]}", flush=True)
                    if args.show:
                        faces = [Face(tuple(f["bbox"]), f["confidence"]) for f in message["faces"]]
                        cv2.imshow("SG-2 input from SG-1 - Q exits", annotate(image, faces, message["detector"]["name"], message["frame_id"]))
                        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                            break
                    # SG-2 quality/alignment belongs here in the eventual SG-2 module.
                    count += 1
    except KeyboardInterrupt:
        pass
    finally:
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
