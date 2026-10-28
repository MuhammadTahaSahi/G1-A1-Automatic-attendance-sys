import importlib.util
from pathlib import Path
import unittest
from sg1_face_detection.model import DEFAULT_SCRFD_MODEL, MODULE_ROOT, SCRFD_SHA256

spec = importlib.util.spec_from_file_location('trt_plan', MODULE_ROOT / 'tools/build_scrfd_tensorrt.py')
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)


class TensorRTPlanTests(unittest.TestCase):
    def test_fixed_profile_and_padding(self):
        command = plan.build_command(Path('model.onnx'), Path('model.engine'), 'trtexec', {'input_name': 'input.1'})
        for flag in ('minShapes', 'optShapes', 'maxShapes'):
            self.assertIn(f'--{flag}=input.1:1x3x1088x1920', command)
        self.assertIn('--fp16', command)

    def test_dynamic_profile_and_invalid_dimensions(self):
        command = plan.build_command(Path('a'), Path('b'), 'trtexec', {'input_name': 'input.1'}, dynamic=True, precision='fp32')
        self.assertIn('--maxShapes=input.1:1x3x1920x1920', command)
        self.assertNotIn('--fp16', command)
        with self.assertRaises(ValueError):
            plan.build_command(Path('a'), Path('b'), 'trtexec', {'input_name': 'input.1'}, height=1080)

    def test_real_onnx_is_valid_and_unchanged(self):
        if not DEFAULT_SCRFD_MODEL.exists():
            self.skipTest('Model missing')
        result = plan.inspect_model(DEFAULT_SCRFD_MODEL)
        self.assertEqual(result['model_sha256'], SCRFD_SHA256)
        self.assertEqual(len(result['outputs']), 9)
