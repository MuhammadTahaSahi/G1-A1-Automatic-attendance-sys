import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import zmq
from sg2_face_quality.protocol import validate_output
from sg2_face_quality.storage import load_artifact


def endpoint():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return f'tcp://127.0.0.1:{sock.getsockname()[1]}'


class ProcessTests(unittest.TestCase):
    def test_standalone_mock_pub_sub_accept_reject_and_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            address = endpoint()
            paths = []
            with zmq.Context() as context:
                with context.socket(zmq.SUB) as receiver:
                    receiver.setsockopt(zmq.LINGER, 0)
                    receiver.setsockopt_string(zmq.SUBSCRIBE, '')
                    receiver.setsockopt(zmq.RCVTIMEO, 10000)
                    receiver.connect(address)
                    process = subprocess.Popen([sys.executable, '-m', 'sg2_face_quality', 'mock', '--publish',
                        '--output-endpoint', address, '--max-frames', '3', '--faces', '2', '--reject-every', '2',
                        '--artifact-dir', str(root/'faces'), '--profile', str(root/'profile.json')],
                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                    try:
                        for index in range(3):
                            message = receiver.recv_json()
                            validate_output(message)
                            self.assertEqual(message['frame_id'], index)
                            self.assertEqual(message['processor']['mode'], 'mock')
                            for face in message['faces']:
                                self.assertEqual(face['accepted'], index != 1)
                                if face['accepted']:
                                    tensor = load_artifact(face['tensor'], root/'faces')
                                    self.assertEqual(tensor.shape, (3, 112, 112))
                                    paths.extend(face[key]['path'] for key in ('tensor', 'aligned_face'))
                                else:
                                    self.assertIsNone(face['tensor'])
                        _, errors = process.communicate(timeout=10)
                        self.assertEqual(process.returncode, 0, errors)
                        self.assertEqual(len(paths), len(set(paths)))
                        self.assertTrue(all(not Path(path).exists() for path in paths))
                        report = json.loads((root/'profile.json').read_text())
                        self.assertEqual(report['counts']['accepted'], 4)
                        self.assertEqual(report['counts']['rejected'], 2)
                    finally:
                        if process.poll() is None:
                            process.terminate()
                        process.communicate(timeout=5)

    def test_offline_gap_report_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root/'frame.npy'
            np.save(image, np.zeros((64, 64, 3), np.uint8))
            source = {'schema_version': 1, 'module': 'SG1', 'stream_id': 'test', 'frame_id': 0, 'timestamp_ms': 0,
                'frame': {'path': str(image), 'format': 'npy', 'dtype': 'uint8', 'color_space': 'BGR', 'width': 64, 'height': 64, 'expires_at_unix_ms': None},
                'faces': [{'bbox': [1, 1, 40, 40], 'confidence': .7}],
                'detector': {'name': 'mock', 'model_sha256': None, 'score_threshold': None}, 'inference_ms': 0.}
            path, output = root/'input.jsonl', root/'output.jsonl'
            path.write_text(json.dumps(source)+'\n'+json.dumps(dict(source, frame_id=2, timestamp_ms=40))+'\n')
            command = [sys.executable, '-m', 'sg2_face_quality', 'process', '--mode', 'mock', '--input-jsonl', str(path),
                       '--frame-root', str(root), '--artifact-dir', str(root/'faces'), '--output', str(output)]
            result = subprocess.run(command, text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(rows[1]['input_gap'], 1)
            path.write_text(json.dumps(source)+'\n'+json.dumps(source)+'\n')
            result = subprocess.run(command, text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 1)
            self.assertIn('out-of-order', result.stderr)
