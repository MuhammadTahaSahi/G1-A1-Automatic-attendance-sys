"""SG-2 real subscriber, offline processor and independent mock publisher."""
import argparse
from collections import Counter, OrderedDict, deque
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid
import cv2
from jsonschema.exceptions import ValidationError
import numpy as np
import zmq
from .config import QualityConfig
from .model import MODULE_ROOT, download_model
from .pipeline import Pipeline
from .protocol import validate_output
from .quality import QualityProcessor, mock_aligned
from .storage import ArtifactStore, shared_root


def parser():
    root = argparse.ArgumentParser(prog='sg2', description=__doc__)
    sub = root.add_subparsers(dest='command', required=True)
    sub.add_parser('download-model')
    for name in ('serve', 'process', 'mock'):
        p = sub.add_parser(name)
        p.add_argument('--config', type=Path)
        p.add_argument('--artifact-dir', type=Path)
        p.add_argument('--retention-seconds', type=float, default=2.)
        p.add_argument('--max-stored-files', type=int, default=4096)
        p.add_argument('--max-artifact-mb', type=int, default=256)
        p.add_argument('--archive-artifacts', action='store_true')
        p.add_argument('--publish', action='store_true')
        p.add_argument('--output-endpoint', default='tcp://127.0.0.1:5502')
        p.add_argument('--output-pattern', choices=('pub', 'push'), default='pub')
        p.add_argument('--warmup', type=float, default=1.)
        p.add_argument('--output', type=Path)
        p.add_argument('--profile', type=Path)
        p.add_argument('--threads', type=int, default=2)
        p.add_argument('--max-frames', type=int, default=30 if name == 'mock' else 0)
        p.add_argument('--preview-dir', type=Path)
        p.add_argument('--preview-every', type=int, default=30)
        if name != 'mock':
            p.add_argument('--mode', choices=('quality', 'mock'), default='quality')
            p.add_argument('--camera-recovery', action='store_true', help='Opt-in classroom alignment/landmark/exposure recovery; provisional, requires SG03 validation')
            p.add_argument('--frame-root', type=Path, default=shared_root('attendance_sg1_frames'))
        if name == 'process':
            p.add_argument('--input-jsonl', type=Path, required=True)
        elif name == 'serve':
            p.add_argument('--input-endpoint', default='tcp://127.0.0.1:5501')
            p.add_argument('--input-pattern', choices=('sub', 'pull'), default='sub')
            p.add_argument('--idle-timeout', type=float, default=30., help='0 waits indefinitely')
        else:
            p.add_argument('--faces', type=int, default=2)
            p.add_argument('--reject-every', type=int, default=5)
            p.add_argument('--fps', type=float, default=10.)
            p.add_argument('--realtime', action='store_true')
    return root


def write_preview(directory, every, message, result, roi, pair):
    if message['frame_id'] % every or result['face_index'] >= 16:
        return
    directory.mkdir(parents=True, exist_ok=True)
    stream = hashlib.sha256(message['stream_id'].encode()).hexdigest()[:8]
    prefix = f"{stream}_{message['frame_id']:06d}_face{result['face_index']:03d}"
    cv2.imwrite(str(directory / f'{prefix}_roi.png'), roi)
    if pair is not None:
        cv2.imwrite(str(directory / f'{prefix}_aligned.png'), cv2.cvtColor(pair[0], cv2.COLOR_RGB2BGR))


def mock_message(pipeline, index, stream_id, faces, reject_every, fps):
    message = pipeline.envelope({'stream_id': stream_id, 'frame_id': index, 'timestamp_ms': round(index*1000/fps)})
    config = pipeline.processor.config
    rgb = mock_aligned(config.output_size)
    tensor = np.ascontiguousarray(((rgb.astype(np.float32)-config.tensor_mean)/config.tensor_std).transpose(2, 0, 1), dtype=np.float32)
    pending = []
    for face_index in range(faces):
        rejected = bool(reject_every and (index+1) % reject_every == 0)
        face = {'face_index': face_index, 'bbox': [face_index*120, 0, 100, 100], 'roi_bbox': [face_index*120, 0, 100, 100],
                'detection_confidence': .8, 'quality': .2 if rejected else .9, 'accepted': not rejected,
                'rejection_reasons': ['mock_reject'] if rejected else [], 'metrics': None, 'score_components': None,
                'pose': None, 'landmarks': None, 'alignment': None, 'aligned_face': None, 'tensor': None}
        message['faces'].append(face)
        if not rejected:
            pending.append(face)
    if pending:
        descriptors, _ = pipeline.store.put_batch([(rgb, tensor)]*len(pending))
        for face, pair in zip(pending, descriptors):
            face['aligned_face'], face['tensor'] = pair
    return validate_output(message)


def run(args):
    if args.max_frames < 0 or not 1 <= args.threads <= 16 or args.preview_every <= 0 or not np.isfinite(args.warmup) or args.warmup < 0 or args.max_artifact_mb < 1:
        raise ValueError('Invalid run limits')
    if args.command == 'mock' and (not 1 <= args.faces <= 1000 or args.max_frames < 1 or not 0 < args.fps <= 120 or args.reject_every < 0):
        raise ValueError('Mock publisher requires bounded frames/faces and positive FPS')
    if args.command == 'serve' and (not np.isfinite(args.idle_timeout) or args.idle_timeout < 0):
        raise ValueError('Invalid idle timeout')
    cv2.setNumThreads(args.threads)
    config = QualityConfig.load(args.config)
    mode = 'mock' if args.command == 'mock' else args.mode
    if getattr(args, 'camera_recovery', False):
        if mode != 'quality':
            raise ValueError('Camera recovery requires real quality mode')
        from .recovery import RecoveryProcessor, classroom_config
        processor = RecoveryProcessor(config if args.config else classroom_config())
    else:
        processor = QualityProcessor(config, mode=mode)
    config = processor.config
    archive = args.archive_artifacts or not args.publish
    artifact_dir = args.artifact_dir or (MODULE_ROOT/'output/faces' if archive else None)
    store = ArtifactStore(artifact_dir, archive=archive, retention_seconds=args.retention_seconds,
                          max_files=args.max_stored_files, max_bytes=args.max_artifact_mb*1024*1024)
    pipeline = Pipeline(processor, store, getattr(args, 'frame_root', None))
    context, publisher, subscriber, input_file, log = zmq.Context(), None, None, None, None
    counts = Counter({'frames': 0, 'faces': 0, 'accepted': 0, 'rejected': 0, 'input_unavailable_frames': 0})
    reasons, timings = Counter(), deque(maxlen=10000)
    total_processing, started = 0., time.perf_counter()
    state, output_status = OrderedDict(), 'completed'
    mock_stream = 'sg2-mock-'+uuid.uuid4().hex
    try:
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            log = args.output.open('w', encoding='utf-8')
        if args.publish:
            publisher = context.socket(zmq.PUB if args.output_pattern == 'pub' else zmq.PUSH)
            publisher.setsockopt(zmq.LINGER, 1000)
            publisher.setsockopt(zmq.SNDHWM, 64)
            publisher.setsockopt(zmq.SNDTIMEO, 5000)
            publisher.bind(args.output_endpoint)
            if args.output_pattern == 'pub':
                time.sleep(args.warmup)
        if args.command == 'serve':
            subscriber = context.socket(zmq.SUB if args.input_pattern == 'sub' else zmq.PULL)
            subscriber.setsockopt(zmq.LINGER, 0)
            subscriber.setsockopt(zmq.RCVHWM, 64)
            if args.input_pattern == 'sub':
                subscriber.setsockopt_string(zmq.SUBSCRIBE, '')
            subscriber.connect(args.input_endpoint)
        elif args.command == 'process':
            input_file = args.input_jsonl.open(encoding='utf-8')
        last_input = time.monotonic()
        while not args.max_frames or counts['frames'] < args.max_frames:
            if args.command == 'serve':
                if not subscriber.poll(100):
                    store.prune()
                    if args.idle_timeout and time.monotonic()-last_input > args.idle_timeout:
                        output_status = 'idle_timeout'
                        break
                    continue
                source = subscriber.recv_json()
                last_input = time.monotonic()
            elif args.command == 'process':
                line = input_file.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                source = json.loads(line)
            tick = time.perf_counter()
            if args.command == 'mock':
                message = mock_message(pipeline, counts['frames'], mock_stream, args.faces, args.reject_every, args.fps)
                message['processing_ms'] = (time.perf_counter()-tick)*1000
            else:
                from .protocol import validate_input
                validate_input(source)
                stream = source['stream_id']
                previous = state.get(stream)
                if previous and (source['frame_id'] <= previous[0] or source['timestamp_ms'] <= previous[1]):
                    raise ValueError('Duplicate or out-of-order SG-1 observation')
                gap = source['frame_id']-previous[0]-1 if previous else source['frame_id']
                preview = (lambda m, r, roi, pair: write_preview(args.preview_dir, args.preview_every, m, r, roi, pair)) if args.preview_dir else None
                message = pipeline.process(source, gap, preview)
                state[stream] = (source['frame_id'], source['timestamp_ms'])
                state.move_to_end(stream)
                if len(state) > 128:
                    state.popitem(last=False)
            serialized = json.dumps(message, separators=(',', ':'), allow_nan=False)
            if publisher:
                publisher.send_string(serialized)
            if log:
                log.write(serialized+'\n')
                log.flush()
            elif not publisher:
                print(serialized)
            total_processing += message['processing_ms']
            timings.append((time.perf_counter()-tick)*1000)
            counts['frames'] += 1
            counts['faces'] += len(message['faces'])
            counts['accepted'] += sum(face['accepted'] for face in message['faces'])
            counts['rejected'] += sum(not face['accepted'] for face in message['faces'])
            counts['input_unavailable_frames'] += message['input_status'] != 'ok'
            for face in message['faces']:
                reasons.update(face['rejection_reasons'])
            if args.command == 'mock' and args.realtime:
                time.sleep(max(0, started+counts['frames']/args.fps-time.perf_counter()))
        elapsed = time.perf_counter()-started
        report = {'module': 'SG2', 'status': output_status, 'processor': pipeline.provenance,
                  'algorithm_profile': 'classroom-recovery-v1' if getattr(args, 'camera_recovery', False) else 'standard',
                  'counts': dict(counts), 'rejection_reasons': dict(reasons), 'config': asdict(config),
                  'elapsed_seconds': elapsed, 'sustained_fps': counts['frames']/elapsed if elapsed else 0,
                  'mean_processing_ms': total_processing/counts['frames'] if counts['frames'] else None,
                  'receive_to_publish_ms': {'mean': float(np.mean(timings)), 'p95': float(np.percentile(timings, 95))} if timings else None,
                  'artifact_store': store.usage,
                  'scope': 'CPU processing; quality thresholds and approximate generic-head pose require classroom/camera calibration. FPS includes upstream waits; timings end at local publish/log, excluding SG-3.'}
        if args.profile:
            args.profile.parent.mkdir(parents=True, exist_ok=True)
            args.profile.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        print(f"SG-2 processed {counts['frames']} frames, accepted {counts['accepted']}, rejected {counts['rejected']}.", file=sys.stderr)
        return report
    finally:
        for file in (input_file, log):
            if file:
                file.close()
        for sock in (subscriber, publisher):
            if sock is not None:
                sock.close()
        context.term()
        store.close(wait_seconds=min(args.retention_seconds+.05, 2.05))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == 'download-model':
            print(download_model())
        else:
            run(args)
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, ValidationError, cv2.error, zmq.ZMQError) as error:
        print(f'SG-2 error: {error}', file=sys.stderr)
        return 1
