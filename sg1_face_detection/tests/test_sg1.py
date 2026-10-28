from __future__ import annotations
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import cv2
import numpy as np
import zmq
from sg1_face_detection.detector import DetectorConfig, MockDetector, YuNetDetector, tile_origins
from sg1_face_detection.evaluation import evaluate, iou
from sg1_face_detection.frames import FrameCapacityError, FrameStore, FrameUnavailable, read_frame
from sg1_face_detection.model import DEFAULT_MODEL, MODULE_ROOT, MODEL_SHA256
from sg1_face_detection.profiling import Profiler
from sg1_face_detection.protocol import make_message, output_validator, validate_message


def endpoint():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"tcp://127.0.0.1:{sock.getsockname()[1]}"


class FrameAndContractTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.image = np.random.default_rng(7).integers(0, 256, (60, 80, 3), dtype=np.uint8)

    def tearDown(self):
        self.directory.cleanup()

    def test_lossless_snapshot_and_unique_paths(self):
        store = FrameStore(self.root, archive=True)
        first = store.put(self.image, 0)
        changed = self.image.copy()
        changed[:] = 7
        second = store.put(changed, 1)
        self.assertNotEqual(first.path, second.path)
        np.testing.assert_array_equal(read_frame(first.to_dict(), self.root), self.image)
        np.testing.assert_array_equal(read_frame(second.to_dict(), self.root), changed)

    def test_cannot_reuse_frame_id(self):
        store = FrameStore(self.root, archive=True)
        store.put(self.image, 0)
        with self.assertRaises(ValueError):
            store.put(self.image, 0)

    def test_expired_frame_rejected_and_pruned(self):
        store = FrameStore(self.root, retention_seconds=.05)
        frame = store.put(self.image, 0)
        time.sleep(.07)
        with self.assertRaises(FrameUnavailable):
            read_frame(frame.to_dict(), self.root)
        store.prune()
        self.assertFalse(Path(frame.path).exists())
        self.assertEqual(store.usage["bytes"], 0)

    def test_capacity_does_not_invalidate_pending_paths(self):
        store = FrameStore(self.root, max_frames=1)
        frame = store.put(self.image, 0)
        with self.assertRaises(FrameCapacityError):
            store.put(self.image, 1)
        np.testing.assert_array_equal(read_frame(frame.to_dict(), self.root), self.image)

    def test_archive_full_fails_instead_of_overwriting(self):
        store = FrameStore(self.root, max_frames=1, archive=True)
        store.put(self.image, 0)
        with self.assertRaises(FrameCapacityError):
            store.wait_for_capacity(self.image, 1)

    def test_byte_limit_is_enforced(self):
        store = FrameStore(self.root, max_bytes=1024)
        with self.assertRaises(FrameCapacityError):
            store.wait_for_capacity(self.image, 0)

    def test_missing_and_outside_frames(self):
        store = FrameStore(self.root, archive=True)
        frame = store.put(self.image, 0)
        with self.assertRaises(ValueError):
            read_frame(frame.to_dict(), self.root / "other")
        Path(frame.path).unlink()
        with self.assertRaises(FrameUnavailable):
            read_frame(frame.to_dict(), self.root)

    def test_bad_dimensions_and_format(self):
        store = FrameStore(self.root, archive=True)
        metadata = store.put(self.image, 0).to_dict()
        with self.assertRaises(ValueError):
            read_frame(dict(metadata, width=1), self.root)
        with self.assertRaises(ValueError):
            read_frame(dict(metadata, format="jpeg"), self.root)

    def test_contract_has_detection_only(self):
        store = FrameStore(self.root, archive=True)
        message = make_message(stream_id="test", frame_id=0, timestamp_ms=0, frame=store.put(self.image, 0),
                               faces=MockDetector().detect(self.image),
                               detector={"name": "mock", "model_sha256": None, "score_threshold": None}, inference_ms=1)
        validate_message(message)
        self.assertEqual(message["module"], "SG1")
        self.assertEqual(set(message["faces"][0]), {"bbox", "confidence"})
        message["faces"][0]["quality"] = .5
        with self.assertRaises(Exception):
            validate_message(message)

    def test_empty_faces_valid(self):
        store = FrameStore(self.root, archive=True)
        message = make_message(stream_id="test", frame_id=0, timestamp_ms=0, frame=store.put(self.image, 0), faces=[],
                               detector={"name": "yunet", "model_sha256": MODEL_SHA256, "score_threshold": .6}, inference_ms=1)
        self.assertEqual(message["faces"], [])

    def test_nonfinite_values_are_rejected(self):
        store = FrameStore(self.root, archive=True)
        message = make_message(stream_id="test", frame_id=0, timestamp_ms=0, frame=store.put(self.image, 0),
                               faces=MockDetector().detect(self.image),
                               detector={"name": "mock", "model_sha256": None, "score_threshold": None}, inference_ms=1)
        message["faces"][0]["bbox"][0] = float("nan")
        with self.assertRaises(ValueError):
            validate_message(message)

    def test_cleanup_only_owned_expired_files(self):
        unknown = self.root / "other-data"
        unknown.mkdir()
        unrelated = unknown / "keep.npy"
        unrelated.write_bytes(b"keep")
        store = FrameStore(self.root, retention_seconds=.05)
        frame = store.put(self.image, 0)
        time.sleep(.07)
        store.cleanup_expired()
        self.assertTrue(unrelated.exists())
        self.assertFalse(Path(frame.path).exists())

    def test_live_backpressure_recovers_at_expiry(self):
        store = FrameStore(self.root, retention_seconds=.05, max_frames=1)
        first = store.put(self.image, 0)
        second, elapsed = store.wait_for_capacity(self.image, 1)
        self.assertGreaterEqual(elapsed, 20)
        self.assertEqual(store.usage["files"], 1)
        self.assertNotEqual(first.path, second.path)


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DEFAULT_MODEL.exists():
            raise unittest.SkipTest("Run sg1 download-model first")
        cls.detector = YuNetDetector()
        cls.portrait = cv2.imread(str(MODULE_ROOT / "output" / "samples" / "lena.jpg"))
        if cls.portrait is None:
            raise unittest.SkipTest("Run tools/create_demo_inputs.py first")

    def test_real_pretrained_face(self):
        faces = self.detector.detect(self.portrait)
        self.assertEqual(len(faces), 1)
        self.assertGreater(iou(faces[0].bbox, [210, 180, 145, 215]), .8)

    def test_blank_image(self):
        self.assertEqual(self.detector.detect(np.zeros((480, 640, 3), dtype=np.uint8)), [])

    def test_blurred_and_dim_faces_are_still_forwarded(self):
        blurred = cv2.GaussianBlur(self.portrait, (9, 9), 2)
        dim = (self.portrait * .55).astype(np.uint8)
        self.assertGreaterEqual(len(self.detector.detect(blurred)), 1)
        self.assertGreaterEqual(len(self.detector.detect(dim)), 1)

    def test_resize_maps_to_original_pixels(self):
        enlarged = cv2.resize(self.portrait, (1024, 1024))
        detector = YuNetDetector(config=DetectorConfig(max_input_width=512))
        face = detector.detect(enlarged)[0]
        self.assertGreater(iou(face.bbox, [420, 360, 290, 430]), .8)

    def test_tiling_suppresses_duplicate_faces(self):
        detector = YuNetDetector(config=DetectorConfig(tile_size=400, tile_overlap=.5))
        faces = detector.detect(self.portrait)
        self.assertEqual(len(faces), 1)

    def test_original_pixels_are_unchanged(self):
        before = self.portrait.copy()
        self.detector.detect(self.portrait)
        np.testing.assert_array_equal(before, self.portrait)

    def test_bad_inputs_and_config(self):
        for image in (np.zeros((10, 10), dtype=np.uint8), np.zeros((10, 10, 3), dtype=np.float32)):
            with self.assertRaises(ValueError):
                self.detector.detect(image)
        for config in (DetectorConfig(score_threshold=0), DetectorConfig(tile_overlap=1), DetectorConfig(tile_size=32)):
            with self.assertRaises(ValueError):
                config.validate()

    def test_tile_origins_cover_last_pixel(self):
        self.assertEqual(tile_origins(100, 128, .2), [0])
        self.assertEqual(tile_origins(1000, 640, .2)[-1], 360)


class MetricsTests(unittest.TestCase):
    def test_perfect_predictions(self):
        result = evaluate([{"image_id": "a", "boxes": [[0, 0, 10, 10]]}], [{"image_id": "a", "faces": [{"bbox": [0, 0, 10, 10], "confidence": .9}]}])
        self.assertEqual(result["mAP50_95"], 1)
        self.assertEqual(result["recall_by_face_size_at_50"]["small_under_32px"]["recall"], 1)

    def test_false_positive_ranks_before_match(self):
        result = evaluate([{"image_id": "a", "boxes": [[0, 0, 10, 10]]}], [{"image_id": "a", "faces": [{"bbox": [100, 0, 10, 10], "confidence": .99}, {"bbox": [0, 0, 10, 10], "confidence": .9}]}])
        self.assertAlmostEqual(result["AP50"], .5)
        self.assertEqual(result["counts_at_50"]["false_positives"], 1)

    def test_missed_and_ignored_faces(self):
        result = evaluate([{"image_id": "a", "boxes": [[0, 0, 10, 10]], "ignore_boxes": [[100, 0, 10, 10]]}],
                          [{"image_id": "a", "faces": [{"bbox": [100, 0, 10, 10], "confidence": .9}]}])
        self.assertEqual(result["AP50"], 0)
        self.assertEqual(result["counts_at_50"]["false_negatives"], 1)
        self.assertEqual(result["counts_at_50"]["ignored_predictions"], 1)

    def test_duplicate_detection_is_false_positive(self):
        result = evaluate([{"image_id": "a", "boxes": [[0, 0, 10, 10]]}], [{"image_id": "a", "faces": [{"bbox": [0, 0, 10, 10], "confidence": .9}, {"bbox": [0, 0, 10, 10], "confidence": .8}]}])
        self.assertEqual(result["counts_at_50"]["false_positives"], 1)

    def test_empty_ground_truth_is_not_fake_perfect_ap(self):
        result = evaluate([{"image_id": "a", "boxes": []}], [{"image_id": "a", "faces": []}])
        self.assertIsNone(result["mAP50_95"])

    def test_missing_prediction_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([{"image_id": "a", "boxes": []}], [])

    def test_profiling_is_bounded(self):
        profiler = Profiler(window=3)
        for i in range(10):
            profiler.add(inference_ms=i)
        self.assertEqual(len(profiler.samples["inference_ms"]), 3)
        self.assertEqual(profiler.report()["latency_ms"]["inference_ms"]["mean"], 4.5)


class PipelineTests(unittest.TestCase):
    def test_real_video_push_pull_original_frame_handoff(self):
        self._pipeline("detect", "push", 0)

    def test_scrfd_video_push_pull_original_frame_handoff(self):
        self._pipeline("detect", "push", 0, "scrfd")

    def test_mock_video_pub_sub_handoff(self):
        self._pipeline("mock", "pub", .5)

    def _pipeline(self, mode, pattern, warmup, backend="yunet"):
        source = MODULE_ROOT / "output" / "samples" / "faces_demo.mp4"
        if not source.exists():
            self.skipTest("Run tools/create_demo_inputs.py first")
        with tempfile.TemporaryDirectory() as directory:
            frame_dir = Path(directory) / "frames"
            address = endpoint()
            with zmq.Context() as context:
                with context.socket(zmq.PULL if pattern == "push" else zmq.SUB) as receiver:
                    receiver.setsockopt(zmq.LINGER, 0)
                    receiver.setsockopt(zmq.RCVTIMEO, 10000)
                    if pattern == "pub":
                        receiver.setsockopt_string(zmq.SUBSCRIBE, "")
                    receiver.connect(address)
                    command = [sys.executable, "-m", "sg1_face_detection", mode, "--source", str(source),
                        "--max-frames", "8", "--publish", "--pattern", pattern, "--endpoint", address,
                        "--warmup", str(warmup), "--frame-dir", str(frame_dir), "--retention-seconds", "2",
                        "--profile", str(Path(directory) / "profile.json")]
                    if mode == "detect":
                        command += ["--detector", backend]
                    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    capture = cv2.VideoCapture(str(source))
                    paths = []
                    try:
                        for index in range(8):
                            message = receiver.recv_json()
                            validate_message(message)
                            self.assertEqual(message["frame_id"], index)
                            self.assertEqual(message["detector"]["name"], backend if mode == "detect" else "mock")
                            paths.append(message["frame"]["path"])
                            image = read_frame(message["frame"], frame_dir)
                            ok, expected = capture.read()
                            self.assertTrue(ok)
                            np.testing.assert_array_equal(image, expected)
                            self.assertEqual(len(message["faces"]), 2)
                        _, errors = process.communicate(timeout=10)
                        self.assertEqual(process.returncode, 0, errors)
                        self.assertEqual(len(set(paths)), 8)
                        self.assertTrue(all(not Path(p).exists() for p in paths))
                        report = json.loads((Path(directory) / "profile.json").read_text())
                        self.assertEqual(report["frames"], 8)
                        self.assertIn("capture_to_publish_ms", report["latency_ms"])
                    finally:
                        capture.release()
                        if process.poll() is None:
                            process.terminate()
                        process.communicate(timeout=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
