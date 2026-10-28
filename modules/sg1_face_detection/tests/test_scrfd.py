import hashlib
import unittest
import cv2
import numpy as np
from sg1_face_detection.detector import Face
from sg1_face_detection.evaluation import iou
from sg1_face_detection.model import DEFAULT_SCRFD_MODEL, MODULE_ROOT, SCRFD_SHA256, prepare_scrfd_model
from sg1_face_detection.scrfd import ScrfdConfig, ScrfdDetector, decode_heads, prepare_input


class DecodeTests(unittest.TestCase):
    def heads(self, height=32, width=64):
        sizes = [(height // s) * (width // s) * 2 for s in (8, 16, 32)]
        return ([np.zeros((n, 1), np.float32) for n in sizes] +
                [np.ones((n, 4), np.float32) for n in sizes] +
                [np.zeros((n, 10), np.float32) for n in sizes])

    def test_stride_anchor_order_and_invalid_distances(self):
        heads = self.heads()
        # Anchor 20 => grid (2,1), stride 8, center (16,8).
        heads[0][20] = .5
        heads[0][21] = .9
        heads[3][21, 0] = np.nan
        heads[1][0] = np.inf
        rows = decode_heads(heads, 32, 64, .5, {})
        np.testing.assert_allclose(rows, [[8, 0, 24, 16, .5]])

    def test_incompatible_output_dimensions_fail(self):
        heads = self.heads()
        heads[0] = heads[0][:-1]
        with self.assertRaises(RuntimeError):
            decode_heads(heads, 32, 64, .5, {})

    def test_portrait_scale_padding_and_rgb_normalization(self):
        image = np.zeros((1081, 551, 3), np.uint8)
        image[:] = [0, 128, 255]
        before = image.copy()
        blob, sx, sy = prepare_input(image, 640)
        self.assertEqual(blob.shape, (1, 3, 640, 352))
        self.assertAlmostEqual(sx, 551 / 326)
        self.assertAlmostEqual(sy, 1081 / 640)
        np.testing.assert_allclose(blob[0, :, 0, 0], [(255 - 127.5) / 128, .5 / 128, -127.5 / 128])
        np.testing.assert_array_equal(before, image)

    def test_face_in_padding_is_removed_and_edge_box_clipped(self):
        detector = ScrfdDetector.__new__(ScrfdDetector)
        detector.config = ScrfdConfig(input_long_side=320)
        detector.input_name, detector._anchors = "input", {}
        heads = self.heads(64, 64)
        heads[0][0] = .9  # Partly outside image, clipped to 8x8.
        heads[0][(7 * 8 + 7) * 2] = .8  # Fully inside padding, removed.
        class Session:
            def run(self, *_):
                return heads
        detector.session = Session()
        faces = detector._crop(np.zeros((33, 33, 3), np.uint8))
        self.assertEqual(len(faces), 1)
        np.testing.assert_allclose(faces[0].bbox, [0, 0, 8, 8])

    def test_exact_threshold_and_global_duplicate_suppression(self):
        detector = ScrfdDetector.__new__(ScrfdDetector)
        detector.config = ScrfdConfig()
        faces = detector._nms([Face((10, 10, 20, 20), .5), Face((11, 11, 20, 20), .7)], .5)
        self.assertEqual(len(faces), 1)
        self.assertEqual(faces[0].confidence, .7)
        self.assertEqual(len(detector._nms([Face((10, 10, 20, 20), .5)], .5)), 1)

    def test_config_rejects_unbounded_refinement_and_invalid_scales(self):
        for config in (ScrfdConfig(input_long_side=1080), ScrfdConfig(threads=0),
                       ScrfdConfig(max_refinements=129), ScrfdConfig(proposal_threshold=float('nan'))):
            with self.assertRaises(ValueError):
                config.validate()

    def test_refinement_limit_is_enforced(self):
        detector = ScrfdDetector.__new__(ScrfdDetector)
        detector.config = ScrfdConfig(refine_small_faces=True, max_refinements=2)
        detector._crop = lambda *args, **kwargs: [Face((i * 50, 10, 12, 12), .4) for i in range(5)]
        calls = []
        def refine(image, face):
            calls.append(face)
            return [Face(face.bbox, .8)]
        detector._refine = refine
        faces = detector.detect(np.zeros((200, 300, 3), np.uint8))
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(faces), 2)
        self.assertTrue(detector.last_stats['refinement_limit_hit'])

    def test_empty_large_frame_gets_one_bounded_fallback(self):
        detector = ScrfdDetector.__new__(ScrfdDetector)
        detector.config = ScrfdConfig()
        calls = []
        def crop(image, *args, **kwargs):
            calls.append(kwargs.get('long_side'))
            return [Face((100,100,300,400),.9)] if kwargs.get('long_side') == 640 else []
        detector._crop = crop
        self.assertEqual(len(detector.detect(np.zeros((1080,1920,3),np.uint8))),1)
        self.assertEqual(calls,[None,640])
        calls.clear()
        detector.config = ScrfdConfig(large_face_fallback_side=0)
        self.assertEqual(detector.detect(np.zeros((1080,1920,3),np.uint8)),[])
        self.assertEqual(calls,[None])

    def test_large_face_fallback_does_not_repeat_successful_pass_or_upscale(self):
        detector = ScrfdDetector.__new__(ScrfdDetector)
        detector.config = ScrfdConfig()
        calls = []
        def crop(image,*args,**kwargs):
            calls.append(kwargs)
            return [Face((100,100,40,50),.9)]
        detector._crop = crop
        detector.detect(np.zeros((1080,1920,3),np.uint8))
        self.assertEqual(len(calls),1)
        detector._crop = lambda *args,**kwargs: []
        detector.detect(np.zeros((48,48,3),np.uint8))
        self.assertEqual(detector.last_stats['large_face_fallback_calls'],0)
        for value in (-1,1080,True):
            with self.assertRaises(ValueError):
                ScrfdConfig(large_face_fallback_side=value).validate()


class RealScrfdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DEFAULT_SCRFD_MODEL.is_file():
            raise unittest.SkipTest('Run sg1 download-model --detector scrfd first')
        cls.detector = ScrfdDetector()
        cls.portrait = cv2.imread(str(MODULE_ROOT / 'output/samples/lena.jpg'))
        if cls.portrait is None:
            raise unittest.SkipTest('Demo portrait missing')

    def test_pinned_model_and_shape_repair(self):
        self.assertEqual(hashlib.sha256(DEFAULT_SCRFD_MODEL.read_bytes()).hexdigest(), SCRFD_SHA256)
        raw = MODULE_ROOT / 'assets/scrfd_2.5g.onnx'
        if raw.exists():
            self.assertEqual(prepare_scrfd_model(raw.read_bytes()), DEFAULT_SCRFD_MODEL.read_bytes())

    def test_real_localization_original_coordinates_and_immutable_pixels(self):
        image = cv2.resize(self.portrait, (1024, 1024))
        before = image.copy()
        detector = ScrfdDetector(config=ScrfdConfig(input_long_side=512))
        faces = detector.detect(image)
        self.assertEqual(len(faces), 1)
        self.assertGreater(iou(faces[0].bbox, [420, 360, 290, 430]), .7)
        np.testing.assert_array_equal(before, image)

    def test_blank_and_blurred_dim_face(self):
        self.assertEqual(self.detector.detect(np.zeros((480, 640, 3), np.uint8)), [])
        self.assertTrue(self.detector.detect(cv2.GaussianBlur(self.portrait, (9, 9), 2)))
        self.assertTrue(self.detector.detect((self.portrait * .55).astype(np.uint8)))

    def test_large_portrait_uses_original_coordinates_and_immutable_pixels(self):
        image = cv2.resize(self.portrait,(3072,3072),interpolation=cv2.INTER_CUBIC)
        before = image.copy()
        faces = self.detector.detect(image)
        self.assertEqual(len(faces),1)
        self.assertGreater(iou(faces[0].bbox,[1260,1080,870,1290]),.65)
        np.testing.assert_array_equal(image,before)

    def test_tiled_duplicate_face_is_suppressed(self):
        detector = ScrfdDetector(config=ScrfdConfig(tile_size=400, tile_overlap=.5))
        self.assertEqual(len(detector.detect(self.portrait)), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
