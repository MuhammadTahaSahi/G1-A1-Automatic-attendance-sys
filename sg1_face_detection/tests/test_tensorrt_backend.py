"""TensorRT backend logic that can be tested without a GPU (laptop or CI)."""
import unittest
import numpy as np
from sg1_face_detection.model import DEFAULT_SCRFD_MODEL
from sg1_face_detection.scrfd import ScrfdDetector, prepare_input
from sg1_face_detection.tensorrt_backend import PAD_VALUE, EngineShapeError, fit_blob, target_shape


class ShapeTests(unittest.TestCase):
    def test_fixed_engine_pads_smaller_frames_and_rejects_larger(self):
        fixed = (1088, 1920)
        self.assertEqual(target_shape(480, 864, fixed, fixed), fixed)
        self.assertEqual(target_shape(1088, 1920, fixed, fixed), fixed)
        with self.assertRaises(EngineShapeError):
            target_shape(1920, 1088, fixed, fixed)  # portrait 1080p frame

    def test_dynamic_engine_only_pads_below_minimum(self):
        self.assertEqual(target_shape(480, 864, (32, 32), (1920, 1920)), (480, 864))
        self.assertEqual(target_shape(16, 864, (32, 32), (1920, 1920)), (32, 864))

    def test_padding_matches_scrfd_zero_pixel_and_keeps_content(self):
        blob, _, _ = prepare_input(np.full((40, 70, 3), 200, np.uint8), 1920)  # padded to 64x96
        self.assertAlmostEqual(float(blob[0, 0, -1, -1]), float(PAD_VALUE))  # prepare_input's own padding
        padded = fit_blob(blob, 128, 160)
        self.assertEqual(padded.shape, (1, 3, 128, 160))
        self.assertEqual(padded.dtype, np.float32)
        np.testing.assert_array_equal(padded[:, :, :64, :96], blob)
        self.assertTrue(np.all(padded[:, :, 64:, :] == PAD_VALUE) and np.all(padded[:, :, :, 96:] == PAD_VALUE))
        with self.assertRaises(EngineShapeError):
            fit_blob(blob, 32, 160)


class FakeEngine:
    """Records calls; only accepts tensors up to 64x64."""
    min_hw = max_hw = (64, 64)

    def __init__(self):
        self.calls = 0

    def fits(self, height, width):
        return height <= 64 and width <= 64

    def run(self, blob):
        if not self.fits(*blob.shape[2:]):
            raise EngineShapeError("too big")
        self.calls += 1
        sizes = [(64 // s) ** 2 * 2 for s in (8, 16, 32)]
        heads = [np.zeros((n, 1), np.float32) for n in sizes] + [np.ones((n, 4), np.float32) for n in sizes] \
            + [np.zeros((n, 10), np.float32) for n in sizes]
        return heads, 64, 64


@unittest.skipUnless(DEFAULT_SCRFD_MODEL.exists(), "SCRFD model missing")
class BackendSelectionTests(unittest.TestCase):
    def test_default_is_cpu(self):
        detector = ScrfdDetector()
        self.assertEqual(detector.backend_info["active"], "cpu")
        self.assertIsNotNone(detector.session)

    def test_auto_falls_back_to_cpu_and_records_why(self):
        detector = ScrfdDetector(backend="auto", engine=DEFAULT_SCRFD_MODEL.with_name("missing.engine"))
        self.assertEqual(detector.backend_info["active"], "cpu")
        self.assertIn("missing.engine", detector.backend_info["fallback_reason"])
        self.assertEqual(detector.detect(np.zeros((64, 64, 3), np.uint8)), [])
        self.assertEqual(detector.last_stats["cpu_calls"], 1)

    def test_strict_tensorrt_fails_loudly(self):
        with self.assertRaises(RuntimeError):
            ScrfdDetector(backend="tensorrt", engine=DEFAULT_SCRFD_MODEL.with_name("missing.engine"))

    def test_invalid_backend(self):
        with self.assertRaises(ValueError):
            ScrfdDetector(backend="gpu")

    def test_frames_that_do_not_fit_the_engine(self):
        detector = ScrfdDetector()
        detector._trt, detector.session = FakeEngine(), None
        detector.backend_info["requested"] = "auto"
        detector.detect(np.zeros((60, 60, 3), np.uint8))  # fits: GPU
        self.assertEqual((detector.last_stats["tensorrt_calls"], detector.last_stats["cpu_calls"]), (1, 0))
        detector.detect(np.zeros((100, 60, 3), np.uint8))  # too tall: CPU fallback
        self.assertEqual((detector.last_stats["tensorrt_calls"], detector.last_stats["cpu_calls"]), (0, 1))
        detector.backend_info["requested"] = "tensorrt"
        with self.assertRaises(EngineShapeError):
            detector.detect(np.zeros((100, 60, 3), np.uint8))  # strict mode: no silent fallback


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# Plumbing test for TensorRTBackend.run() with fake tensorrt/cuda modules.
# Real memory is copied with ctypes, so buffer sizes, copy directions, output
# ordering and shape handling are exercised without a GPU.
import ctypes
import enum
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock


def fake_modules(engine_hw, output_order):
    memory = {}

    class Err(enum.IntEnum):
        cudaSuccess = 0

    class Kind(enum.IntEnum):
        cudaMemcpyHostToDevice = 1
        cudaMemcpyDeviceToHost = 2

    def malloc(n):
        buffer = ctypes.create_string_buffer(n)
        memory[ctypes.addressof(buffer)] = buffer
        return Err.cudaSuccess, ctypes.addressof(buffer)

    def memcpy(dst, src, n, kind, stream):
        ctypes.memmove(dst, src, n)
        return (Err.cudaSuccess,)

    cudart = types.SimpleNamespace(
        cudaError_t=Err, cudaMemcpyKind=Kind, cudaMalloc=malloc, cudaMemcpyAsync=memcpy,
        cudaFree=lambda p: (memory.pop(p, None), (Err.cudaSuccess,))[1],
        cudaStreamCreate=lambda: (Err.cudaSuccess, 7), cudaStreamDestroy=lambda s: (Err.cudaSuccess,),
        cudaStreamSynchronize=lambda s: (Err.cudaSuccess,), cudaGetErrorString=lambda e: (Err.cudaSuccess, b"err"))

    class Mode(enum.Enum):
        INPUT = 1
        OUTPUT = 2

    widths = {name: (1, 4, 10)[i // 3] for i, name in enumerate(output_order)}
    strides = {name: (8, 16, 32)[i % 3] for i, name in enumerate(output_order)}

    class Context:
        def __init__(self):
            self.shape, self.addresses = None, {}

        def set_input_shape(self, name, shape):
            self.shape = tuple(shape)
            return True

        def get_tensor_shape(self, name):
            h, w = self.shape[2:]
            return ((h // strides[name]) * (w // strides[name]) * 2, widths[name])

        def set_tensor_address(self, name, address):
            self.addresses[name] = address

        def execute_async_v3(self, stream):
            h, w = self.shape[2:]
            first = np.frombuffer(ctypes.string_at(self.addresses["input.1"], 4), np.float32)[0]
            for name in output_order:  # fill each head with (input[0,0,0,0] + head index)
                n, k = self.get_tensor_shape(name)
                values = np.full((n, k), first + output_order.index(name), np.float32)
                ctypes.memmove(self.addresses[name], values.ctypes.data, values.nbytes)
            return True

    io_names = ["input.1"] + list(reversed(output_order))  # engine order differs from ONNX order

    class Engine:
        num_io_tensors = len(io_names)

        def create_execution_context(self):
            return Context()

        def get_tensor_name(self, i):
            return io_names[i]

        def get_tensor_mode(self, name):
            return Mode.INPUT if name == "input.1" else Mode.OUTPUT

        def get_tensor_dtype(self, name):
            return "float32"

        def get_tensor_profile_shape(self, name, profile):
            return [(1, 3, *engine_hw), (1, 3, *engine_hw), (1, 3, *engine_hw)]

    trt = types.SimpleNamespace(
        Logger=type("Logger", (), {"WARNING": 0, "__init__": lambda self, level: None}),
        Runtime=type("Runtime", (), {"__init__": lambda self, logger: None,
                                     "deserialize_cuda_engine": lambda self, data: Engine()}),
        TensorIOMode=Mode, nptype=lambda dtype: np.float32, __version__="fake")
    return trt, cudart


class TensorRTImportTests(unittest.TestCase):
    def test_uses_pip_bindings_when_jetpack_package_is_missing(self):
        from sg1_face_detection import tensorrt_backend as tb
        bindings = types.SimpleNamespace(__version__="fake")
        with mock.patch.dict(sys.modules, {"tensorrt": None, "tensorrt_bindings": bindings}):
            self.assertIs(tb._tensorrt(), bindings)

    def test_prefers_jetpack_package(self):
        from sg1_face_detection import tensorrt_backend as tb
        jetpack = types.SimpleNamespace(__version__="fake")
        with mock.patch.dict(sys.modules, {"tensorrt": jetpack, "tensorrt_bindings": None}):
            self.assertIs(tb._tensorrt(), jetpack)


class TensorRTRunPlumbingTests(unittest.TestCase):
    def test_run_pads_copies_and_returns_heads_in_onnx_order(self):
        from sg1_face_detection import tensorrt_backend as tb
        order = [f"head{i}" for i in range(9)]
        trt, cudart = fake_modules((64, 96), order)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(sys.modules, {"tensorrt": trt}), \
                mock.patch.object(tb, "_cudart", lambda: cudart), \
                mock.patch.object(tb, "onnx_output_names", lambda path: order):
            engine = Path(folder) / "fake.engine"
            engine.write_bytes(b"engine")
            backend = tb.TensorRTBackend(engine, Path(folder) / "model.onnx")
            self.assertTrue(backend.fixed)
            blob = np.full((1, 3, 32, 64), 0.25, np.float32)  # smaller than the 64x96 engine
            heads, h, w = backend.run(blob)
            self.assertEqual((h, w), (64, 96))
            for index, head in enumerate(heads):
                stride, width = (8, 16, 32)[index % 3], (1, 4, 10)[index // 3]
                self.assertEqual(head.shape, ((64 // stride) * (96 // stride) * 2, width))
                np.testing.assert_allclose(head, 0.25 + index)  # ONNX order restored
            with self.assertRaises(EngineShapeError):
                backend.run(np.zeros((1, 3, 128, 64), np.float32))
            self.assertEqual(backend.describe()["shape"], "fixed")
            backend.close()
