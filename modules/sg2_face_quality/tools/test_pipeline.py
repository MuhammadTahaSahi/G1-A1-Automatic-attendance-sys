"""Run actual SG-1 -> SG-2 -> validating SG-3 input consumer in separate processes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import cv2
import numpy as np
import zmq
from sg2_face_quality.protocol import validate_output
from sg2_face_quality.storage import load_artifact


def endpoint():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return f'tcp://127.0.0.1:{sock.getsockname()[1]}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-frames', type=int, default=100, help='0 = whole video')
    parser.add_argument('--sg1-mode', choices=('detect', 'mock'), default='detect')
    parser.add_argument('--boxes', type=Path, help='For controlled SG-1 mock-box tests')
    parser.add_argument('--mode', choices=('quality', 'mock'), default='quality')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--archive-artifacts', action='store_true', help='Retain normalized faces for slower offline verification/replay')
    args = parser.parse_args()
    if args.max_frames < 0:
        parser.error('Frame count cannot be negative')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = cv2.VideoCapture(str(args.source.resolve()))
    if not source.isOpened():
        raise RuntimeError('Cannot open source')
    total = int(source.get(cv2.CAP_PROP_FRAME_COUNT))
    expected = min(total, args.max_frames) if args.max_frames else total
    if expected < 1:
        raise RuntimeError('Source has no declared frames')
    fps = source.get(cv2.CAP_PROP_FPS)
    width, height = int(source.get(cv2.CAP_PROP_FRAME_WIDTH)), int(source.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first_endpoint, second_endpoint = endpoint(), endpoint()
    first_frames, second_frames = output/'sg1_frames', output/'sg2_faces'
    sg2_command = [sys.executable, '-m', 'sg2_face_quality', 'serve', '--input-pattern', 'pull',
                   '--input-endpoint', first_endpoint, '--frame-root', str(first_frames), '--publish',
                   '--output-pattern', 'push', '--output-endpoint', second_endpoint, '--artifact-dir', str(second_frames),
                   '--max-frames', str(expected), '--mode', args.mode,
                   '--output', str(output/'sg2.jsonl'), '--profile', str(output/'sg2_profile.json'),
                   '--preview-dir', str(output/'rois'), '--preview-every', '50']
    if args.config:
        sg2_command += ['--config', str(args.config.resolve())]
    if args.archive_artifacts:
        sg2_command.append('--archive-artifacts')
    sg1_command = [sys.executable, '-m', 'sg1_face_detection', args.sg1_mode, '--source', str(args.source.resolve()),
                   '--publish', '--pattern', 'push', '--endpoint', first_endpoint, '--frame-dir', str(first_frames),
                   '--max-frames', str(expected), '--output', str(output/'sg1.jsonl'), '--profile', str(output/'sg1_profile.json')]
    if args.boxes:
        sg1_command += ['--boxes', str(args.boxes.resolve())]
    processes, logs = [], []
    counts = Counter({'frames': 0, 'faces': 0, 'accepted': 0, 'rejected': 0})
    artifact_paths, reasons, samples = set(), Counter(), []
    writer = cv2.VideoWriter(str(output/'quality.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError('Cannot write quality recording')
    started = time.perf_counter()
    try:
        with zmq.Context() as context:
            with context.socket(zmq.PULL) as consumer:
                consumer.setsockopt(zmq.LINGER, 0)
                consumer.connect(second_endpoint)
                for name, command in [('sg2', sg2_command), ('sg1', sg1_command)]:
                    log = (output/f'{name}_stderr.log').open('w', encoding='utf-8')
                    logs.append(log)
                    processes.append(subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=log))
                received = time.monotonic()
                while counts['frames'] < expected:
                    if not consumer.poll(200):
                        if any(p.poll() is not None and p.returncode != 0 for p in processes):
                            raise RuntimeError(f'Pipeline worker failed; see stderr logs in {output}')
                        if time.monotonic()-received > 30:
                            raise TimeoutError(f'No SG-2 output for 30 seconds; see {output}')
                        continue
                    message = consumer.recv_json()
                    received = time.monotonic()
                    validate_output(message)
                    index = counts['frames']
                    if message['frame_id'] != index or message['input_status'] != 'ok' or message['input_gap']:
                        raise AssertionError('Out-of-order, missing or unavailable source frame')
                    ok, original = source.read()
                    if not ok:
                        raise AssertionError('SG-2 produced more frames than source')
                    overlay = original.copy()
                    normalization = message['normalization']
                    for face in message['faces']:
                        x, y, w, h = face['roi_bbox']
                        roi = original[y:y+h, x:x+w]
                        if face['metrics']:
                            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                            if not np.isclose(face['metrics']['mean_intensity'], gray.mean()) or not np.isclose(face['metrics']['blur_variance'], cv2.Laplacian(gray, cv2.CV_64F).var()):
                                raise AssertionError('Quality metrics not measured on the exact source ROI')
                        if face['accepted']:
                            rgb = load_artifact(face['aligned_face'], second_frames)
                            tensor = load_artifact(face['tensor'], second_frames)
                            for name in ('aligned_face', 'tensor'):
                                path = face[name]['path']
                                if path in artifact_paths:
                                    raise AssertionError('Normalized artifact path was reused')
                                artifact_paths.add(path)
                            expected_tensor = ((rgb.astype(np.float32)-np.asarray(normalization['mean'], np.float32)) /
                                               np.asarray(normalization['std'], np.float32)).transpose(2, 0, 1)
                            np.testing.assert_allclose(tensor, expected_tensor, atol=1e-6)
                            if args.mode == 'quality':
                                size = normalization['size']
                                aligned = cv2.warpAffine(original, np.asarray(face['alignment']['matrix']), (size, size),
                                                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                                np.testing.assert_array_equal(rgb, cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))
                        counts['faces'] += 1
                        counts['accepted' if face['accepted'] else 'rejected'] += 1
                        reasons.update(face['rejection_reasons'])
                        color = (60, 210, 80) if face['accepted'] else (50, 80, 240)
                        cv2.rectangle(overlay, (x, y), (x+w, y+h), color, 2)
                        label = f"{face['face_index']} q={face['quality']:.2f} {'ACCEPT' if face['accepted'] else '/'.join(face['rejection_reasons'][:2])}"
                        cv2.putText(overlay, label, (x, max(18, y-4)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
                    writer.write(overlay)
                    if index == 0 or index % 50 == 0 or index == expected-1:
                        cv2.imwrite(str(output/f'frame_{index:04d}.jpg'), overlay)
                    samples.append({'frame_id': index, 'accepted': sum(f['accepted'] for f in message['faces']),
                                    'rejected': sum(not f['accepted'] for f in message['faces'])})
                    counts['frames'] += 1
                for process in processes:
                    if process.wait(timeout=10) != 0:
                        raise RuntimeError(f'Worker failed; see logs in {output}')
        if args.archive_artifacts:
            if not all(Path(path).is_file() for path in artifact_paths):
                raise AssertionError('Archived normalized artifacts were not retained')
        elif any(Path(path).exists() for path in artifact_paths):
            raise AssertionError('Live normalized artifacts not cleaned after expiry')
        input_rows = [json.loads(line) for line in (output/'sg1.jsonl').read_text().splitlines()]
        output_rows = [json.loads(line) for line in (output/'sg2.jsonl').read_text().splitlines()]
        for first, second in zip(input_rows, output_rows):
            if first['stream_id'] != second['stream_id'] or first['timestamp_ms'] != second['timestamp_ms'] or len(first['faces']) != len(second['faces']):
                raise AssertionError('Source observation provenance changed')
            for index, face in enumerate(second['faces']):
                if face['face_index'] != index or face['bbox'] != first['faces'][index]['bbox'] or face['detection_confidence'] != first['faces'][index]['confidence']:
                    raise AssertionError('SG-2 substituted an SG-1 face or detector confidence')
        if len(input_rows) != expected or len(output_rows) != expected:
            raise AssertionError('Source and output message count mismatch')
        profile = json.loads((output/'sg2_profile.json').read_text())
        summary = {'module': 'SG2', 'status': 'passed', 'source': str(args.source.resolve()), 'sg1_mode': args.sg1_mode,
                   'mode': args.mode, 'counts': dict(counts), 'rejection_reasons': dict(reasons),
                   'checks': ['all source frames delivered', 'output schema and ordered IDs', 'SG-1 face/provenance preserved',
                              'metrics match original source ROI', 'accepted RGB/tensor shape dtype and lease',
                              'RGB pixels equal affine warp of independently decoded source', 'tensor normalization verified',
                              'rejected faces have no normalized artifacts', 'unique paths',
                              'archive retention' if args.archive_artifacts else 'expired live artifact cleanup'],
                   'artifacts_archived': args.archive_artifacts,
                   'mean_sg2_processing_ms': profile['mean_processing_ms'], 'sg2_receive_to_publish_ms': profile['receive_to_publish_ms'],
                   'elapsed_seconds': time.perf_counter()-started, 'recording': str(output/'quality.mp4'),
                   'scope': 'Integration and baseline quality decisions; no recognition or calibrated classroom quality accuracy claims.'}
        (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
        (output/'frame_counts.json').write_text(json.dumps(samples, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(summary, indent=2))
    finally:
        source.release()
        writer.release()
        for process in processes:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)
        for log in logs:
            log.close()


if __name__ == '__main__':
    main()
