"""Opt-in camera/video tracking test. Face identity must come from your SG-3 module."""
from __future__ import annotations
import argparse
import time
import cv2
import numpy as np
import zmq
from common import free_endpoint, start_tracker, stop_tracker, tracker_binary


def face_quality(crop):
    """Demo-only blur/brightness heuristic, not the SG-2 production quality model."""
    if not crop.size:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 150.0)
    lighting = min(1.0, float(gray.mean()) / 65.0, (255 - float(gray.mean())) / 65.0)
    return max(0.0, min(blur, lighting))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera index or local video path")
    parser.add_argument("--detector", choices=("faces", "motion"), default="faces")
    parser.add_argument("--tracker")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--record", help="Optional annotated local video path")
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    is_video = isinstance(source, str)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open source {args.source}; check camera access or file path")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and 0 < fps <= 1000 else 30.0
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        capture.release()
        raise RuntimeError("OpenCV demo face cascade is unavailable")
    subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)
    input_endpoint, output_endpoint = free_endpoint(), free_endpoint()
    while input_endpoint == output_endpoint:
        output_endpoint = free_endpoint()
    process = start_tracker(tracker_binary(args.tracker), input_endpoint, output_endpoint)
    writer = None
    try:
        with zmq.Context() as context:
            with context.socket(zmq.PUSH) as publisher, context.socket(zmq.PULL) as consumer:
                for sock in (publisher, consumer):
                    sock.setsockopt(zmq.LINGER, 0)
                publisher.setsockopt(zmq.SNDTIMEO, 10000)
                consumer.setsockopt(zmq.RCVTIMEO, 10000)
                publisher.connect(input_endpoint)
                consumer.connect(output_endpoint)
                index, previous_timestamp = 0, -1
                started = time.perf_counter()
                while not args.max_frames or index < args.max_frames:
                    ok, image = capture.read()
                    if not ok:
                        break
                    if args.detector == "faces":
                        boxes = detector.detectMultiScale(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                    else:
                        mask = subtractor.apply(image)
                        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
                        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 1000][:256]
                    detections = []
                    for x, y, width, height in list(boxes)[:256]:
                        quality = face_quality(image[y:y + height, x:x + width]) if args.detector == "faces" else 0.9
                        detections.append({"bbox": {"x": int(x), "y": int(y), "width": int(width), "height": int(height)},
                                           "quality": quality, "student_id": None, "similarity": 0.0})
                    timestamp = round(index * 1000 / fps) if is_video else round((time.perf_counter() - started) * 1000)
                    timestamp = max(previous_timestamp + 1, timestamp)
                    previous_timestamp = timestamp
                    publisher.send_json({"schema_version": 1, "stream_id": "camera-demo", "frame_id": index,
                                         "timestamp_ms": timestamp, "detections": detections})
                    result = consumer.recv_json()
                    for track in result["tracks"]:
                        b = track["bbox"]
                        color = (70, 220, 130) if track["observed"] else (30, 170, 240)
                        cv2.rectangle(image, (round(b["x"]), round(b["y"])), (round(b["x"] + b["width"]), round(b["y"] + b["height"])), color, 2)
                        cv2.putText(image, f"T{track['track_id']} {track['state']} | identity pending", (round(b["x"]), max(20, round(b["y"]) - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                    if args.record:
                        if writer is None:
                            writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), fps, (image.shape[1], image.shape[0]))
                            if not writer.isOpened():
                                raise RuntimeError("Cannot open recording path")
                        writer.write(image)
                    if not args.headless:
                        cv2.imshow("SG-4 camera test - Q exits", image)
                        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                            break
                    index += 1
                print(f"Processed {index} frames. Identity remains pending until SG-3 supplies recognition matches.")
    finally:
        capture.release()
        if writer:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()
        stop_tracker(process)


if __name__ == "__main__":
    main()
