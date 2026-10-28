import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
import cv2
import numpy as np
from sg2_face_quality.config import QualityConfig
from sg2_face_quality.geometry import POSE_POINTS, TEMPLATE_112, align_and_normalize, estimate_pose, roi_bounds, similarity_transform
from sg2_face_quality.model import DEFAULT_MODEL, MODULE_ROOT
from sg2_face_quality.pipeline import Pipeline
from sg2_face_quality.protocol import validate_input, validate_output
from sg2_face_quality.quality import QualityProcessor, basic_metrics, hard_reasons, quality_score
from sg2_face_quality.storage import ArtifactCapacityError, ArtifactStore, FrameUnavailable, load_artifact, load_original


def original_metadata(path, image, expiry=None):
    np.save(path, image, allow_pickle=False)
    return {'path': str(path.resolve()), 'format': 'npy', 'dtype': 'uint8', 'color_space': 'BGR',
            'width': image.shape[1], 'height': image.shape[0], 'expires_at_unix_ms': expiry}


def source_message(frame, faces=None):
    return {'schema_version': 1, 'module': 'SG1', 'stream_id': 'test', 'frame_id': 0, 'timestamp_ms': 0,
            'frame': frame, 'faces': faces or [], 'detector': {'name': 'mock', 'model_sha256': None, 'score_threshold': None}, 'inference_ms': 0.}


class GeometryQualityTests(unittest.TestCase):
    def test_roi_rounding_edge_clipping_and_invalid_coordinates(self):
        self.assertEqual(roi_bounds([1.2, 2.8, 8.8, 7.2], 10, 10), (1, 2, 9, 8))
        for box in ([0, 0, 0, 10], [float('nan'), 0, 2, 2], [9, 0, 2, 2]):
            with self.assertRaises(ValueError):
                roi_bounds(box, 10, 10)

    def test_pose_recovers_known_projection_angles(self):
        width, height = 640, 480
        camera = np.array([[640, 0, 320], [0, 640, 240], [0, 0, 1]], float)
        yaw = np.deg2rad(50)
        rotation = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
        rvec = cv2.Rodrigues(rotation)[0]
        points = cv2.projectPoints(POSE_POINTS, rvec, np.array([0., 0., 500.]), camera, None)[0].reshape(-1, 2)
        pose = estimate_pose(points, width, height)
        self.assertAlmostEqual(pose['yaw_deg'], 50, places=4)
        self.assertLess(pose['reprojection_error_ratio'], 1e-6)
        self.assertAlmostEqual(pose['roll_deg'], 0, places=4)
        self.assertEqual(pose['intrinsics_source'], 'assumed')

    def test_alignment_removes_known_rotation_scale_translation(self):
        angle = np.deg2rad(20)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        points = TEMPLATE_112 @ rotation.T*2.5+[60, 40]
        affine, error = similarity_transform(points)
        np.testing.assert_allclose(points@affine[:, :2].T+affine[:, 2], TEMPLATE_112, atol=1e-8)
        self.assertLess(error, 1e-8)

    def test_rgb_chw_normalization_and_unchanged_original_pixels(self):
        image = np.empty((112, 112, 3), np.uint8)
        image[:] = [10, 100, 240]
        before = image.copy()
        rgb, tensor, _ = align_and_normalize(image, TEMPLATE_112, QualityConfig())
        np.testing.assert_array_equal(rgb[60, 60], [240, 100, 10])
        np.testing.assert_allclose(tensor[:, 60, 60], (np.array([240, 100, 10])-127.5)/127.5, atol=1e-7)
        self.assertEqual(tensor.shape, (3, 112, 112))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_array_equal(image, before)

    def test_explicit_size_blur_and_exposure_rejections(self):
        config = QualityConfig()
        dark = basic_metrics(np.zeros((64, 64, 3), np.uint8))
        bright = basic_metrics(np.full((64, 64, 3), 255, np.uint8))
        self.assertIn('underexposed', hard_reasons(dark, [0, 0, 64, 64], config))
        self.assertIn('overexposed', hard_reasons(bright, [0, 0, 64, 64], config))
        self.assertIn('blur', hard_reasons(dark, [0, 0, 64, 64], config))
        self.assertIn('too_small', hard_reasons(dark, [0, 0, 31.9, 64], config))

    def test_quality_is_bounded_and_detection_confidence_independent(self):
        config = QualityConfig()
        metrics = {'blur_variance': 1000., 'mean_intensity': 127.5}
        pose = {'yaw_deg': 0., 'pitch_deg': 0., 'roll_deg': 0.}
        score, _ = quality_score(metrics, pose, [0, 0, 100, 100], config)
        self.assertEqual(score, 1)
        metrics['blur_variance'] = 100
        self.assertLess(quality_score(metrics, pose, [0, 0, 100, 100], config)[0], score)

    def test_large_roi_blur_scale_preserves_resolution_and_exposure_evidence(self):
        rng = np.random.default_rng(44)
        small = rng.integers(30, 220, (256, 192, 3), dtype=np.uint8)
        large = cv2.resize(small, (768, 1024), interpolation=cv2.INTER_NEAREST)
        a, b = basic_metrics(small), basic_metrics(large)
        self.assertAlmostEqual(a['blur_variance'], b['blur_variance'], places=8)
        self.assertAlmostEqual(a['mean_intensity'], b['mean_intensity'], places=8)
        self.assertEqual((b['width'], b['height']), (768, 1024))
        blurred = cv2.GaussianBlur(small, (0, 0), 6)
        self.assertIn('blur', hard_reasons(basic_metrics(blurred), [0,0,192,256], QualityConfig()))

    def test_native_small_faces_are_never_upscaled_for_quality(self):
        rng = np.random.default_rng(45)
        image = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.assertEqual(basic_metrics(image)['blur_variance'], float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        for value in (-1, 1, 2048, True):
            with self.assertRaises(ValueError):
                QualityConfig(max_blur_side=value).validate()

    def test_pose_rejection_is_applied_before_artifact_generation(self):
        rng = np.random.default_rng(5)
        image = rng.integers(40, 210, (480, 640, 3), dtype=np.uint8)
        angle = np.deg2rad(60)
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        camera = np.array([[640, 0, 320], [0, 640, 240], [0, 0, 1]], float)
        points = cv2.projectPoints(POSE_POINTS, cv2.Rodrigues(rotation)[0], np.array([0., 0., 500.]), camera, None)[0].reshape(-1, 2)
        class LandmarkFixture:
            def extract(self, *_):
                return points
        processor = QualityProcessor(landmarker=LandmarkFixture())
        result, pair, _ = processor.process_face(image, {'bbox': [260, 180, 120, 120], 'confidence': .9}, 0)
        self.assertFalse(result['accepted'])
        self.assertIn('pose_yaw', result['rejection_reasons'])
        self.assertIsNone(pair)

    def test_early_rejection_skips_landmark_compute(self):
        class NeverCalled:
            def extract(self, *_):
                raise AssertionError('Early rejected face entered landmark model')
        processor = QualityProcessor(landmarker=NeverCalled())
        result, pair, _ = processor.process_face(np.zeros((80, 80, 3), np.uint8), {'bbox': [0, 0, 20, 20], 'confidence': .99}, 0)
        self.assertFalse(result['accepted'])
        self.assertIsNone(pair)

    def test_invalid_config_and_degenerate_alignment(self):
        for config in (QualityConfig(tensor_std=(0, 1, 1)), QualityConfig(min_width=0), QualityConfig(max_yaw_deg=90), QualityConfig(min_mean_intensity=230)):
            with self.assertRaises(ValueError):
                config.validate()
        with self.assertRaises(ValueError):
            similarity_transform(np.ones((5, 2)))


class StorageProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.rgb = np.full((112, 112, 3), 128, np.uint8)
        self.tensor = np.zeros((3, 112, 112), np.float32)

    def tearDown(self):
        self.temp.cleanup()

    def test_pair_files_are_lossless_unique_and_archive_retained(self):
        store = ArtifactStore(self.root, archive=True)
        first, _ = store.put_pair(self.rgb, self.tensor)
        second, _ = store.put_pair(self.rgb, self.tensor)
        self.assertNotEqual(first[0]['path'], second[0]['path'])
        np.testing.assert_array_equal(load_artifact(first[0], self.root), self.rgb)
        np.testing.assert_array_equal(load_artifact(first[1], self.root), self.tensor)
        store.close()
        self.assertTrue(Path(first[0]['path']).exists())

    def test_expiry_cleanup_never_removes_unrelated_files(self):
        unrelated = self.root/'keep.npy'
        np.save(unrelated, self.rgb)
        store = ArtifactStore(self.root, retention_seconds=.05)
        pair, _ = store.put_pair(self.rgb, self.tensor)
        store.close(wait_seconds=.1)
        self.assertFalse(Path(pair[0]['path']).exists())
        self.assertTrue(unrelated.exists())
        with self.assertRaises(FrameUnavailable):
            load_artifact(pair[1], self.root)

    def test_single_frame_quota_fails_without_waiting_or_partial_files(self):
        store = ArtifactStore(self.root, max_files=2)
        with self.assertRaises(ArtifactCapacityError):
            store.put_batch([(self.rgb, self.tensor)]*2)
        self.assertEqual(store.usage['files'], 0)
        self.assertEqual(list(store.session.glob('*.npy')), [])

    def test_archive_full_and_live_backpressure_preserve_valid_paths(self):
        archive = ArtifactStore(self.root, archive=True, max_files=2)
        first, _ = archive.put_pair(self.rgb, self.tensor)
        with self.assertRaises(ArtifactCapacityError):
            archive.put_pair(self.rgb, self.tensor)
        self.assertTrue(Path(first[0]['path']).exists())
        live = ArtifactStore(self.root, max_files=2, retention_seconds=.05)
        first, _ = live.put_pair(self.rgb, self.tensor)
        second, duration = live.put_pair(self.rgb, self.tensor)
        self.assertGreater(duration, 20)
        self.assertFalse(Path(first[0]['path']).exists())
        self.assertTrue(Path(second[0]['path']).exists())
        live.close(wait_seconds=.1)

    def test_batch_lease_starts_after_all_faces_written(self):
        store = ArtifactStore(self.root, retention_seconds=.2)
        groups, _ = store.put_batch([(self.rgb, self.tensor)]*5)
        expiries = [item['expires_at_unix_ms'] for pair in groups for item in pair]
        self.assertEqual(len(set(expiries)), 1)
        self.assertGreater(expiries[0]-round(time.time()*1000), 150)
        store.close(wait_seconds=.25)

    def test_paths_type_shape_and_nonfinite_artifacts_rejected(self):
        store = ArtifactStore(self.root, archive=True)
        pair, _ = store.put_pair(self.rgb, self.tensor)
        with self.assertRaises(ValueError):
            load_artifact(pair[0], self.root/'other')
        metadata = dict(pair[0], shape=[1, 1, 3])
        with self.assertRaises(ValueError):
            load_artifact(metadata, self.root)
        self.tensor[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            store.put_pair(self.rgb, self.tensor)

    def test_missing_original_is_input_failure_not_quality_failure(self):
        image = np.zeros((80, 80, 3), np.uint8)
        frame = original_metadata(self.root/'input.npy', image)
        source = source_message(frame, [{'bbox': [5, 5, 50, 50], 'confidence': .9}])
        Path(frame['path']).unlink()
        pipeline = Pipeline(QualityProcessor(mode='mock'), ArtifactStore(self.root, archive=True), self.root)
        message = pipeline.process(source)
        self.assertEqual(message['input_status'], 'frame_unavailable')
        self.assertEqual(message['faces'][0]['rejection_reasons'], ['source_frame_unavailable'])
        self.assertIsNone(message['faces'][0]['tensor'])

    def test_input_path_expiry_and_pixel_metadata_checks(self):
        image = np.zeros((80, 80, 3), np.uint8)
        frame = original_metadata(self.root/'input.npy', image)
        np.testing.assert_array_equal(load_original(frame, self.root), image)
        with self.assertRaises(ValueError):
            load_original(dict(frame, width=79), self.root)
        with self.assertRaises(FrameUnavailable):
            load_original(dict(frame, expires_at_unix_ms=1), self.root)

    def test_output_accept_reject_invariants_and_no_identity_fields(self):
        image = np.zeros((80, 80, 3), np.uint8)
        frame = original_metadata(self.root/'input.npy', image)
        pipeline = Pipeline(QualityProcessor(mode='mock'), ArtifactStore(self.root, archive=True), self.root)
        message = pipeline.process(source_message(frame, [{'bbox': [5, 5, 50, 50], 'confidence': .7}]))
        validate_output(message)
        face = message['faces'][0]
        self.assertNotEqual(face['quality'], face['detection_confidence'])
        bad = copy.deepcopy(message)
        bad['faces'][0]['accepted'] = False
        bad['faces'][0]['rejection_reasons'] = ['blur']
        with self.assertRaises(Exception):
            validate_output(bad)
        face['student_id'] = 'unauthorized'
        with self.assertRaises(Exception):
            validate_output(message)

    def test_empty_faces_and_nonfinite_input(self):
        frame = original_metadata(self.root/'input.npy', np.zeros((80, 80, 3), np.uint8))
        source = source_message(frame)
        pipeline = Pipeline(QualityProcessor(mode='mock'), ArtifactStore(self.root, archive=True), self.root)
        self.assertEqual(pipeline.process(source)['faces'], [])
        source['inference_ms'] = float('nan')
        with self.assertRaises(ValueError):
            validate_input(source)


class RealLandmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        image_path = MODULE_ROOT/'output/samples/lena.jpg'
        if not DEFAULT_MODEL.is_file() or not image_path.is_file():
            raise unittest.SkipTest('Download SG-2 model and prepare quality fixtures first')
        cls.image = cv2.imread(str(image_path))
        cls.processor = QualityProcessor()

    def test_real_face_is_aligned_and_confidence_does_not_change_quality(self):
        low, pair, _ = self.processor.process_face(self.image, {'bbox': [210, 180, 145, 215], 'confidence': .2}, 0)
        high, _, _ = self.processor.process_face(self.image, {'bbox': [210, 180, 145, 215], 'confidence': .99}, 0)
        self.assertTrue(low['accepted'], low['rejection_reasons'])
        self.assertIsNotNone(pair)
        self.assertAlmostEqual(low['quality'], high['quality'])
        self.assertEqual(len(low['landmarks']), 5)

    def test_real_motion_blur_and_dark_faces_are_rejected(self):
        kernel = np.zeros((41, 41), np.float32)
        kernel[20] = 1/41
        blurred = cv2.filter2D(self.image, -1, kernel)
        dark = (self.image*.08).astype(np.uint8)
        for image, expected in [(blurred, 'blur'), (dark, 'underexposed')]:
            result, pair, _ = self.processor.process_face(image, {'bbox': [210, 180, 145, 215], 'confidence': .9}, 0)
            self.assertFalse(result['accepted'])
            self.assertIn(expected, result['rejection_reasons'])
            self.assertIsNone(pair)


if __name__ == '__main__':
    unittest.main(verbosity=2)
