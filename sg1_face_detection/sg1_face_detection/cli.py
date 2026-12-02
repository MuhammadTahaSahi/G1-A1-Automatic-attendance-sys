"""SG-1 command line: pretrained detection, isolated mock publisher, and profiling."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid
import cv2
import zmq
from .detector import DetectorConfig, Face, MockDetector, YuNetDetector
from .frames import FrameStore
from .model import DEFAULT_MODEL, DEFAULT_SCRFD_MODEL, MODULE_ROOT, download_model, download_scrfd_model
from .scrfd import ScrfdConfig, ScrfdDetector
from .profiling import Profiler
from .protocol import make_message



def parser():
    root = argparse.ArgumentParser(prog="sg1", description="SG-1 face localization and original-frame publisher")
    sub = root.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download-model", help="Install checksum-verified detection weights")
    download.add_argument("--detector", choices=("scrfd", "yunet"), default="scrfd")
    download.add_argument("--output", type=Path)
    for name in ("detect", "mock"):
        p = sub.add_parser(name)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--source", type=Path, help="Existing local image or video")
        source.add_argument("--camera", type=int, help="Explicit webcam index; no camera opens without this option")
        p.add_argument("--max-frames", type=int, default=0)
        p.add_argument("--stream-id", default=None)
        p.add_argument("--publish", action="store_true", help="Broadcast one JSON message per frame over ZeroMQ")
        p.add_argument("--endpoint", default="tcp://127.0.0.1:5501")
        p.add_argument("--pattern", choices=("pub", "push"), default="pub")
        p.add_argument("--warmup", type=float, default=1.0)
        p.add_argument("--frame-dir", type=Path)
        p.add_argument("--retention-seconds", type=float, default=2.0)
        p.add_argument("--max-stored-frames", type=int, default=128)
        p.add_argument("--max-frame-mb", type=int, default=512)
        p.add_argument("--archive-frames", action="store_true", help="Keep original snapshots for offline replay (bounded; full store is an error)")
        p.add_argument("--output", type=Path, help="Detection JSONL log; otherwise offline output goes to stdout")
        p.add_argument("--profile", type=Path)
        p.add_argument("--annotated-output", type=Path, help="Annotated image or video; shared original frames remain untouched")
        p.add_argument("--show", action="store_true")
        p.add_argument("--realtime", action="store_true", help="Pace file input to its declared FPS")
        if name == "detect":
            p.add_argument("--detector", choices=("scrfd", "yunet"), default="scrfd")
            p.add_argument("--model", type=Path)
            p.add_argument("--score-threshold", type=float, help="Default SCRFD 0.5, YuNet 0.6")
            p.add_argument("--nms-threshold", type=float, help="Default SCRFD 0.4, YuNet 0.3")
            p.add_argument("--input-long-side", type=int, default=1920, help="SCRFD caps both axes; 1920 preserves 1080p detail")
            p.add_argument("--threads", type=int, default=4, help="CPU inference thread budget")
            p.add_argument("--backend", choices=("cpu", "tensorrt", "auto"), default="cpu",
                           help="SCRFD: cpu (ONNX Runtime), tensorrt (Jetson GPU, fail if unavailable) or auto (GPU with CPU fallback)")
            p.add_argument("--engine", type=Path, help="SCRFD TensorRT engine (default assets/scrfd_2.5g_fp16.engine)")
            p.add_argument("--refine-small-faces", action="store_true", help="SCRFD: bounded contextual second pass (slower)")
            p.add_argument("--max-refinements", type=int, default=32)
            p.add_argument("--max-input-width", type=int, default=1280)
            p.add_argument("--tile-size", type=int, default=0)
            p.add_argument("--tile-overlap", type=float, default=.2)
            p.add_argument("--max-faces", type=int, default=1000)
        else:
            p.add_argument("--boxes", type=Path, help='JSON array: [{"bbox":[x,y,w,h],"confidence":0.9}]')
    return root


def annotate(image, faces, name, frame_id):
    output = image.copy()
    for face in faces:
        x, y, w, h = face.bbox
        cv2.rectangle(output, (round(x), round(y)), (round(x + w), round(y + h)), (70, 220, 130), 2)
        cv2.putText(output, f"{face.confidence:.2f}", (round(x), max(15, round(y) - 5)), cv2.FONT_HERSHEY_SIMPLEX, .45, (70, 220, 130), 1, cv2.LINE_AA)
    # Add a dark 36-px strip above the image so the header never covers a face
    output = cv2.copyMakeBorder(output, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(output, f"SG-1 {name} | frame {frame_id} | faces {len(faces)}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    return output

def run(args):
    if args.max_frames < 0 or args.warmup < 0 or args.max_frame_mb < 1 or (args.camera is not None and args.camera < 0):
        raise ValueError("invalid frame/camera/buffer limits")
    stream_id = args.stream_id or f"sg1-{uuid.uuid4().hex}"
    if not 1 <= len(stream_id) <= 128:
        raise ValueError("stream ID must contain 1 to 128 characters")
    if args.command == "detect":
        if not 1 <= args.threads <= 16:
            raise ValueError("threads must be between 1 and 16")
        cv2.setNumThreads(args.threads)
        if args.detector == "scrfd":
            model = args.model or DEFAULT_SCRFD_MODEL
            cfg = ScrfdConfig(score_threshold=.5 if args.score_threshold is None else args.score_threshold,
                              nms_threshold=.4 if args.nms_threshold is None else args.nms_threshold,
                              input_long_side=args.input_long_side, threads=args.threads,
                              tile_size=args.tile_size, tile_overlap=args.tile_overlap, max_faces=args.max_faces,
                              refine_small_faces=args.refine_small_faces, max_refinements=args.max_refinements)
            detector = ScrfdDetector(model, cfg, backend=args.backend, engine=args.engine)
        else:
            if args.refine_small_faces:
                raise ValueError("--refine-small-faces requires --detector scrfd")
            if args.backend != "cpu" or args.engine:
                raise ValueError("--backend tensorrt/auto and --engine currently support --detector scrfd only")
            model = args.model or DEFAULT_MODEL
            cfg = DetectorConfig(.6 if args.score_threshold is None else args.score_threshold,
                                 .3 if args.nms_threshold is None else args.nms_threshold,
                                 args.max_input_width, args.tile_size, args.tile_overlap, max_faces=args.max_faces)
            detector = YuNetDetector(model, cfg)
        provenance = {"name": args.detector, "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(), "score_threshold": cfg.score_threshold}
    else:
        boxes = None
        if args.boxes:
            values = json.loads(args.boxes.read_text(encoding="utf-8"))
            boxes = [Face(tuple(v["bbox"]), v["confidence"]) for v in values]
        detector = MockDetector(boxes)
        provenance = {"name": "mock", "model_sha256": None, "score_threshold": None}
    image_source = args.source is not None and args.source.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
    if args.source and not args.source.is_file():
        raise FileNotFoundError(args.source)
    capture = store = publisher = context = log = video = None
    try:
        if not image_source:
            capture = cv2.VideoCapture(args.camera if args.camera is not None else str(args.source))
            if not capture.isOpened():
                raise RuntimeError("Cannot open video/camera source; connect the webcam or verify the local file")
            fps = capture.get(cv2.CAP_PROP_FPS)
            fps = fps if 0 < fps <= 1000 else 30.0
        else:
            fps = 30.0
        if args.publish:
            context = zmq.Context()
            publisher = context.socket(zmq.PUB if args.pattern == "pub" else zmq.PUSH)
            publisher.setsockopt(zmq.LINGER, 1000)
            publisher.setsockopt(zmq.SNDHWM, 128)
            publisher.setsockopt(zmq.SNDTIMEO, 5000)
            publisher.bind(args.endpoint)
            if args.pattern == "pub":
                time.sleep(args.warmup)
        archive = args.archive_frames or not args.publish
        frame_dir = args.frame_dir or (MODULE_ROOT / "output" / "frames" if archive else None)
        store = FrameStore(frame_dir, retention_seconds=args.retention_seconds,
                           max_frames=args.max_stored_frames, max_bytes=args.max_frame_mb * 1024 * 1024,
                           archive=archive)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            log = args.output.open("w", encoding="utf-8")
        profiler = Profiler()
        index, previous_timestamp = 0, -1
        video_start = time.perf_counter()
        while not args.max_frames or index < args.max_frames:
            start = time.perf_counter()
            image = cv2.imread(str(args.source)) if image_source else capture.read()[1]
            captured = time.perf_counter()
            if image is None:
                if image_source or index == 0:
                    raise RuntimeError("Source contains no readable frame")
                break
            faces = detector.detect(image)
            inferred = time.perf_counter()
            frame_file, write_ms = store.wait_for_capacity(image, index)
            timestamp = round((captured - video_start) * 1000) if args.camera is not None else round(index * 1000 / fps)
            timestamp = max(previous_timestamp + 1, timestamp)
            previous_timestamp = timestamp
            message = make_message(stream_id=stream_id, frame_id=index, timestamp_ms=timestamp, frame=frame_file,
                                   faces=faces, detector=provenance, inference_ms=(inferred - captured) * 1000)
            serialized = json.dumps(message, separators=(",", ":"), allow_nan=False)
            before_publish = time.perf_counter()
            if publisher:
                publisher.send_string(serialized)
            if log:
                log.write(serialized + "\n")
                log.flush()
            elif not publisher:
                print(serialized)
            after_publish = time.perf_counter()
            profiler.add(capture_ms=(captured - start) * 1000, inference_ms=(inferred - captured) * 1000,
                         frame_store_ms=write_ms, publish_and_log_ms=(after_publish - before_publish) * 1000,
                         capture_to_publish_ms=(after_publish - start) * 1000)
            if args.show or args.annotated_output:
                overlay = annotate(image, faces, provenance["name"], index)
                if args.annotated_output:
                    args.annotated_output.parent.mkdir(parents=True, exist_ok=True)
                    if image_source:
                        if not cv2.imwrite(str(args.annotated_output), overlay):
                            raise RuntimeError("Cannot write annotated image")
                    else:
                        if video is None:
                            video = cv2.VideoWriter(str(args.annotated_output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (overlay.shape[1], overlay.shape[0]))
                            if not video.isOpened():
                                raise RuntimeError("Cannot write annotated video")
                        video.write(overlay)
                if args.show:
                    cv2.imshow("SG-1 face detection - Q exits", overlay)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        index += 1
                        break
            index += 1
            if image_source:
                break
            if args.realtime and args.camera is None:
                time.sleep(max(0, video_start + index / fps - time.perf_counter()))
        report = {"module": "SG1", "detector": provenance, "source": str(args.source) if args.source else f"camera:{args.camera}",
                  "frame_store": store.usage, **profiler.report()}
        if args.command == "detect":
            report["config"] = asdict(cfg)
            report["backend"] = getattr(detector, "backend_info", {"requested": "cpu", "active": "cpu"})
        if args.profile:
            args.profile.parent.mkdir(parents=True, exist_ok=True)
            args.profile.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"SG-1 processed {report['frames']} frames; {report['sustained_fps']:.2f} FPS. Detector: {provenance['name']}"
              f"{' (' + report['backend']['active'] + ')' if 'backend' in report else ''}.", file=sys.stderr)
        return report
    finally:
        if capture:
            capture.release()
        if video:
            video.release()
        if log:
            log.close()
        if publisher:
            publisher.close()
        if context:
            context.term()
        if store:
            # Scheduling/clock-quantization margin at the lease boundary.
            store.close(wait_seconds=min(args.retention_seconds + .05, 2.05))
        if args.show:
            cv2.destroyAllWindows()


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "download-model":
            print(download_scrfd_model(args.output or DEFAULT_SCRFD_MODEL) if args.detector == "scrfd"
                  else download_model(args.output or DEFAULT_MODEL))
        else:
            run(args)
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, cv2.error, zmq.ZMQError) as error:
        print(f"SG-1 error: {error}", file=sys.stderr)
        return 1
    