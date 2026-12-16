"""Provider selection without GPU hardware or a model download."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import onnxruntime as ort

from sg3_recognition.config import RecognitionConfig
from sg3_recognition.model import MODEL_SHA256, OnnxEmbedder


CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
TRT = "TensorrtExecutionProvider"


class BackendTests(unittest.TestCase):
    def session(self, backend, available, active, fail_first=False):
        session = Mock()
        session.get_inputs.return_value = [SimpleNamespace(name="x", type="tensor(float)", shape=[None, 3, 112, 112])]
        session.get_outputs.return_value = [SimpleNamespace(name="y", type="tensor(float)", shape=[None, 512])]
        session.get_providers.return_value = [active]
        env = {} if backend is None else {"SG3_BACKEND": backend}
        with patch.dict(os.environ, env, clear=True), \
             patch("sg3_recognition.model.digest_file", return_value=MODEL_SHA256), \
             patch.object(ort, "get_available_providers", return_value=available), \
             patch.object(ort, "InferenceSession", side_effect=([RuntimeError("GPU unavailable")] if fail_first else []) + [session]) as create:
            embedder = OnnxEmbedder(Path(__file__))
            self.assertEqual(embedder.requested_backend, RecognitionConfig().backend)
            self.assertEqual(embedder.provider, active)
            return [call.kwargs["providers"] for call in create.call_args_list]

    def test_cpu_forced(self):
        self.assertEqual(self.session("cpu", [CUDA, CPU, TRT], CPU), [[CPU]])

    def test_auto_cpu_only(self):
        self.assertEqual(self.session("auto", ["AzureExecutionProvider", CPU], CPU), [[CPU]])

    def test_auto_cuda(self):
        self.assertEqual(self.session("auto", [CPU, CUDA], CUDA), [[CUDA, CPU]])

    def test_default_tensorrt_priority(self):
        self.assertEqual(self.session(None, [CPU, CUDA, TRT], TRT), [[TRT, CUDA, CPU]])

    def test_explicit_gpu_preferences(self):
        self.assertEqual(self.session("cuda", [TRT, CPU, CUDA], CUDA), [[CUDA, CPU]])
        self.assertEqual(self.session("tensorrt", [TRT, CPU], TRT), [[TRT, CPU]])
        self.assertEqual(self.session("cuda", [CPU], CPU), [[CPU]])

    def test_runtime_selected_cpu(self):
        self.assertEqual(self.session("auto", [CPU, CUDA], CPU), [[CUDA, CPU]])

    def test_failed_gpu_initialization(self):
        with self.assertLogs("sg3_recognition.model", level="WARNING"):
            self.assertEqual(self.session("auto", [CUDA, CPU], CPU, True), [[CUDA, CPU], [CPU]])

    def test_config_override(self):
        with patch.object(Path, "read_text", return_value='{"backend":"cuda"}'), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(RecognitionConfig.load(Path("config.json")).backend, "cuda")
            os.environ["SG3_BACKEND"] = "cpu"
            self.assertEqual(RecognitionConfig.load(Path("config.json")).backend, "cpu")

    def test_invalid_backend(self):
        with patch.dict(os.environ, {"SG3_BACKEND": "typo"}), self.assertRaises(ValueError):
            RecognitionConfig()
