"""Real executable/wire tests. Run with .venv Python after the C++ build."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import zmq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from common import free_endpoint, start_tracker, stop_tracker, tracker_binary, validator
from mock_upstream import scene


class IntegrationTests(unittest.TestCase):
    def test_observation_profile_runs_independently_over_zmq(self):
        import math
        input_endpoint,output_endpoint=free_endpoint(),free_endpoint()
        process=start_tracker(tracker_binary(),input_endpoint,output_endpoint,max_frames=60,
                              config=ROOT/'config/observation.json')
        validate_output=validator('output.schema.json').validate
        try:
            with zmq.Context() as context:
                with context.socket(zmq.PUSH) as publisher,context.socket(zmq.PULL) as consumer:
                    publisher.setsockopt(zmq.SNDTIMEO,5000);consumer.setsockopt(zmq.RCVTIMEO,5000)
                    publisher.setsockopt(zmq.LINGER,0);consumer.setsockopt(zmq.LINGER,0)
                    publisher.connect(input_endpoint);consumer.connect(output_endpoint)
                    for i in range(60):
                        width=350+70*math.sin(i*1.3);height=450+90*math.sin(i*1.1)
                        bbox=dict(x=800-width/2,y=350-height/2,width=width,height=height)
                        message=dict(schema_version=1,stream_id='stationary',frame_id=i,timestamp_ms=i*90,
                            detections=[dict(bbox=bbox,quality=.9,student_id=None,similarity=0.,appearance=[1.,0.])])
                        publisher.send_json(message);result=consumer.recv_json();validate_output(result)
                        self.assertEqual(result['frame_id'],i);self.assertEqual(len(result['tracks']),1)
                        track=result['tracks'][0]
                        self.assertEqual(track['track_id'],1);self.assertEqual(track['frames_seen'],i+1)
                        self.assertEqual(track['bbox'],bbox);self.assertIsNone(track['student_id'])
            _,errors=process.communicate(timeout=10);self.assertEqual(process.returncode,0,errors)
        finally:stop_tracker(process)

    def test_replay_matches_ipc_recording(self):
        source = ROOT / "output" / "demo" / "input.jsonl"
        recorded = ROOT / "output" / "demo" / "tracks.jsonl"
        if not source.exists() or not recorded.exists():
            self.skipTest("Run tools/run_demo.py first to create IPC recording")
        process = subprocess.run([str(tracker_binary()), "replay", "--input", str(source),
                                  "--config", str(ROOT / "config" / "default.json")], capture_output=True, text=True, timeout=30)
        self.assertEqual(process.returncode, 0, process.stderr)
        expected = [json.loads(line) for line in recorded.read_text().splitlines()]
        actual = [json.loads(line) for line in process.stdout.splitlines()]
        self.assertEqual(len(actual), 180)
        for left, right in zip(expected, actual):
            left.pop("processing_ms")
            right.pop("processing_ms")
            self.assertEqual(left, right)

    def test_replay_rejects_malformed_frame_with_line_number(self):
        frame, _ = next(scene())
        frame["detections"][0]["quality"] = 2
        process = subprocess.run([str(tracker_binary()), "replay"], input=json.dumps(frame) + "\n",
                                 capture_output=True, text=True, timeout=10)
        self.assertEqual(process.returncode, 1)
        self.assertIn("line 1", process.stderr)
        self.assertEqual(process.stdout, "")

    def test_ipc_skips_bad_and_multipart_frames(self):
        input_endpoint, output_endpoint = free_endpoint(), free_endpoint()
        process = start_tracker(tracker_binary(), input_endpoint, output_endpoint, max_frames=3)
        try:
            with zmq.Context() as context:
                with context.socket(zmq.PUSH) as publisher, context.socket(zmq.PULL) as consumer:
                    publisher.setsockopt(zmq.SNDTIMEO, 5000)
                    consumer.setsockopt(zmq.RCVTIMEO, 5000)
                    publisher.setsockopt(zmq.LINGER, 0)
                    consumer.setsockopt(zmq.LINGER, 0)
                    publisher.connect(input_endpoint)
                    consumer.connect(output_endpoint)
                    frames = [f for f, _ in scene(3)]
                    publisher.send_json(frames[0])
                    self.assertEqual(consumer.recv_json()["frame_id"], 0)
                    publisher.send_string("{broken JSON")
                    publisher.send_json(frames[0])  # Duplicate/out-of-order.
                    bad = dict(frames[1], timestamp_ms=-1)
                    publisher.send_json(bad)
                    publisher.send_multipart([b"topic", json.dumps(frames[1]).encode()])
                    publisher.send_json(frames[1])
                    second = consumer.recv_json()
                    self.assertEqual(second["frame_id"], 1)
                    self.assertTrue(all(t["frames_seen"] == 2 for t in second["tracks"]))
                    publisher.send_json(frames[2])
                    self.assertEqual(consumer.recv_json()["frame_id"], 2)
            _, errors = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0, errors)
            self.assertIn("Skipped multipart", errors)
            self.assertIn("Skipped frame", errors)
        finally:
            stop_tracker(process)

    def test_default_pub_sub_contract(self):
        input_endpoint, output_endpoint = free_endpoint(), free_endpoint()
        with zmq.Context() as context:
            with context.socket(zmq.XPUB) as publisher, context.socket(zmq.SUB) as consumer:
                publisher.setsockopt(zmq.LINGER, 0)
                consumer.setsockopt(zmq.LINGER, 0)
                consumer.setsockopt_string(zmq.SUBSCRIBE, "")
                consumer.setsockopt(zmq.RCVTIMEO, 5000)
                publisher.setsockopt(zmq.RCVTIMEO, 5000)
                publisher.bind(input_endpoint)
                consumer.connect(output_endpoint)
                process = subprocess.Popen([str(tracker_binary()), "ipc", "--input-endpoint", input_endpoint,
                                            "--output-endpoint", output_endpoint, "--max-frames", "12"],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                try:
                    self.assertEqual(publisher.recv(), b"\x01")  # Actual upstream subscription readiness.
                    time.sleep(0.5)  # Allow downstream SUB reconnect/subscription handshake.
                    validate = validator("output.schema.json")
                    for frame, _ in scene(12):
                        publisher.send_json(frame)
                        result = consumer.recv_json()
                        validate.validate(result)
                        self.assertEqual(result["frame_id"], frame["frame_id"])
                    _, errors = process.communicate(timeout=10)
                    self.assertEqual(process.returncode, 0, errors)
                finally:
                    stop_tracker(process)

    def test_recorded_video_camera_adapter(self):
        video = ROOT / "output" / "demo" / "demo.mp4"
        if not video.exists():
            self.skipTest("Run tools/run_demo.py --video first")
        process = subprocess.run([sys.executable, str(ROOT / "tools" / "camera_demo.py"), "--source", str(video),
                                  "--headless", "--detector", "motion", "--max-frames", "30"],
                                 capture_output=True, text=True, timeout=30)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("Processed 30 frames", process.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
