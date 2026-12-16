"""SG-1 TensorRT (GPU) runtime for SCRFD, used on the Jetson Orin Nano.

The engine is built on the Jetson itself by tools/build_scrfd_tensorrt.py.
This module only runs that engine. Preprocessing, decoding and NMS stay in
scrfd.py, so the CPU and GPU paths share exactly the same pre/post code.

Fixed-shape engines (the default build is 1x3x1088x1920) receive smaller
frames padded at the bottom/right with the same value scrfd.prepare_input
uses for its own stride padding, so boxes keep their original coordinates.

Needs, on the Jetson only: the JetPack `tensorrt` Python package and
`cuda-python` (see requirements-jetson.txt). Nothing here is imported on
the laptop CPU path.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import numpy as np

# A zero pixel after SCRFD normalisation: (0 - 127.5) / 128.
PAD_VALUE = np.float32(-127.5 / 128.0)


class EngineShapeError(ValueError):
    """The frame's input tensor does not fit the engine's shape profile."""


def target_shape(height, width, minimum, maximum):
    """Return the (H, W) to feed the engine, or raise EngineShapeError.

    minimum/maximum are the engine profile's (H, W) limits; they are equal
    for a fixed-shape engine. Inputs smaller than the minimum are padded up.
    """
    h, w = max(height, minimum[0]), max(width, minimum[1])
    if h > maximum[0] or w > maximum[1]:
        raise EngineShapeError(
            f"input {height}x{width} does not fit the TensorRT engine (max {maximum[0]}x{maximum[1]}). "
            "Lower --input-long-side, rotate portrait frames, or rebuild with build_scrfd_tensorrt.py --dynamic.")
    return h, w


def fit_blob(blob, height, width):
    """Pad an NCHW SCRFD blob at the bottom/right to (height, width)."""
    _, channels, h, w = blob.shape
    if (h, w) == (height, width):
        return np.ascontiguousarray(blob, dtype=np.float32)
    if h > height or w > width:
        raise EngineShapeError(f"cannot shrink input {h}x{w} to {height}x{width}")
    padded = np.full((1, channels, height, width), PAD_VALUE, dtype=np.float32)
    padded[:, :, :h, :w] = blob
    return padded


def onnx_output_names(onnx_path):
    """SCRFD head names in ONNX order: 3 score, 3 box, 3 landmark heads."""
    import onnx
    model = onnx.load(str(onnx_path), load_external_data=False)
    return [output.name for output in model.graph.output]


def _tensorrt():
    """JetPack's package is `tensorrt` (Python 3.12 only). NVIDIA's pip package for
    other Python versions, e.g. our 3.11 venv, is imported as `tensorrt_bindings`."""
    try:
        import tensorrt as trt
    except ImportError:
        import tensorrt_bindings as trt
    return trt


def _cudart():
    try:
        from cuda.bindings import runtime as cudart  # cuda-python >= 12.6
    except ImportError:
        from cuda import cudart  # older cuda-python
    return cudart


class TensorRTBackend:
    """Runs a serialized SCRFD TensorRT engine; returns heads in ONNX order."""

    def __init__(self, engine_path: Path, onnx_path: Path):
        engine_path, onnx_path = Path(engine_path), Path(onnx_path)
        if not engine_path.is_file():
            raise FileNotFoundError(f"TensorRT engine missing: {engine_path}. "
                                    "Build it on the Jetson with tools/build_scrfd_tensorrt.py.")
        try:
            trt = _tensorrt()
        except ImportError as error:
            raise RuntimeError("TensorRT cannot be imported in this Python: pip install -r requirements-jetson.txt "
                               f"({error})") from error
        try:
            cudart = _cudart()
        except ImportError as error:
            raise RuntimeError("cuda-python is not installed: pip install -r requirements-jetson.txt") from error
        self._trt, self._cudart = trt, cudart
        self._buffers = {}
        self._stream = None
        self.engine_path = engine_path
        data = engine_path.read_bytes()
        self.engine_sha256 = hashlib.sha256(data).hexdigest()
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self.engine = self._runtime.deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError("TensorRT could not load the engine. Engines only work on the GPU and TensorRT "
                               "version they were built with: rebuild it on this Jetson.")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("TensorRT could not create an execution context (out of GPU memory?)")

        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outputs = [n for n in names if n not in inputs]
        self.output_names = onnx_output_names(onnx_path)
        if len(inputs) != 1 or len(outputs) != 9 or sorted(outputs) != sorted(self.output_names):
            raise ValueError("Engine does not match the SCRFD ONNX graph (expected 1 input and the same 9 heads)")
        self.input_name = inputs[0]
        if trt.nptype(self.engine.get_tensor_dtype(self.input_name)) != np.float32:
            raise ValueError("Engine input must be float32; rebuild without a reduced-precision input format")
        minimum, _, maximum = self.engine.get_tensor_profile_shape(self.input_name, 0)
        if tuple(minimum[:2]) != (1, 3) or tuple(maximum[:2]) != (1, 3):
            raise ValueError("Engine input must be 1x3xHxW")
        self.min_hw = (int(minimum[2]), int(minimum[3]))
        self.max_hw = (int(maximum[2]), int(maximum[3]))
        self.fixed = self.min_hw == self.max_hw
        self._stream = self._check(cudart.cudaStreamCreate())

    # -- CUDA helpers --------------------------------------------------
    def _check(self, result):
        error, *values = result if isinstance(result, tuple) else (result,)
        if error != self._cudart.cudaError_t.cudaSuccess:
            message = self._cudart.cudaGetErrorString(error)[1]
            raise RuntimeError(f"CUDA error {int(error)}: {message.decode() if isinstance(message, bytes) else message}")
        return values[0] if len(values) == 1 else values or None

    def _device_buffer(self, name, nbytes):
        pointer, size = self._buffers.get(name, (None, 0))
        if size < nbytes:
            if pointer is not None:
                self._check(self._cudart.cudaFree(pointer))
            pointer = self._check(self._cudart.cudaMalloc(nbytes))
            self._buffers[name] = (pointer, nbytes)
        return pointer

    # -- inference -----------------------------------------------------
    def fits(self, height, width):
        try:
            target_shape(height, width, self.min_hw, self.max_hw)
            return True
        except EngineShapeError:
            return False

    def run(self, blob):
        """Run one blob. Returns (nine heads in ONNX order, engine H, engine W)."""
        trt, cudart = self._trt, self._cudart
        height, width = target_shape(blob.shape[2], blob.shape[3], self.min_hw, self.max_hw)
        tensor = fit_blob(blob, height, width)
        if not self.context.set_input_shape(self.input_name, tensor.shape):
            raise RuntimeError(f"TensorRT rejected input shape {tensor.shape}")
        input_pointer = self._device_buffer(self.input_name, tensor.nbytes)
        self.context.set_tensor_address(self.input_name, int(input_pointer))
        host = {}
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            if any(d < 0 for d in shape):
                raise RuntimeError(f"TensorRT could not resolve the shape of output {name}")
            host[name] = np.empty(shape, dtype=trt.nptype(self.engine.get_tensor_dtype(name)))
            pointer = self._device_buffer(name, max(host[name].nbytes, 1))
            self.context.set_tensor_address(name, int(pointer))
        stream = self._stream
        self._check(cudart.cudaMemcpyAsync(input_pointer, tensor.ctypes.data, tensor.nbytes,
                                           cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream))
        if not self.context.execute_async_v3(int(stream)):
            raise RuntimeError("TensorRT inference failed")
        for name, array in host.items():
            if array.nbytes:
                self._check(cudart.cudaMemcpyAsync(array.ctypes.data, self._buffers[name][0], array.nbytes,
                                                   cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream))
        self._check(cudart.cudaStreamSynchronize(stream))
        return [host[name].astype(np.float32, copy=False) for name in self.output_names], height, width

    def describe(self):
        info = {"engine": str(self.engine_path), "engine_sha256": self.engine_sha256,
                "tensorrt_version": getattr(self._trt, "__version__", None),
                "shape": "fixed" if self.fixed else "dynamic",
                "min_input_hw": list(self.min_hw), "max_input_hw": list(self.max_hw), "precision": None}
        report = self.engine_path.with_suffix(".engine.json")
        if report.is_file():  # written by tools/build_scrfd_tensorrt.py
            try:
                info["precision"] = json.loads(report.read_text(encoding="utf-8")).get("precision")
            except (OSError, ValueError):
                pass
        return info

    def close(self):
        cudart = getattr(self, "_cudart", None)
        if cudart is None:
            return
        for pointer, _ in self._buffers.values():
            cudart.cudaFree(pointer)
        self._buffers = {}
        if self._stream is not None:
            cudart.cudaStreamDestroy(self._stream)
            self._stream = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
