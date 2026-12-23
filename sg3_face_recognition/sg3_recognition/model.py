"""Pinned MobileFaceNet ONNX asset, explicit preprocessing and provider selection."""
import hashlib
import json
import logging
from pathlib import Path
import tempfile
import urllib.request
import zipfile
import numpy as np
from .config import backend_setting

LOG = logging.getLogger(__name__)
PROVIDERS = {"tensorrt": "TensorrtExecutionProvider",
             "cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}

MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = MODULE_ROOT/'assets/mobilefacenet_w600k.onnx'
ARCHIVE_URL = 'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip'
ARCHIVE_SHA256 = '57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72'
RAW_SHA256 = '9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f'
MODEL_SHA256 = '99f07803db1a1467b78a544edd7e4667d0a842cfa36a87a2f8dac8e7cc256363'


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        while block := file.read(1024*1024):
            digest.update(block)
    return digest.hexdigest()


def prepare_model(data):
    if hashlib.sha256(data).hexdigest() != RAW_SHA256:
        raise ValueError('MobileFaceNet raw model checksum mismatch')
    import onnx
    graph = onnx.load_model_from_string(data)
    activations = {name for node in graph.graph.node for name in node.output}
    activations.add(graph.graph.input[0].name)
    for item in list(graph.graph.input)+list(graph.graph.output)+list(graph.graph.value_info):
        dimensions = item.type.tensor_type.shape.dim
        if item.name in activations and len(dimensions) in (2,4) and (dimensions[0].dim_value == 1 or dimensions[0].dim_param):
            dimensions[0].ClearField('dim_value')
            dimensions[0].dim_param = 'batch'
    onnx.checker.check_model(graph)
    result = graph.SerializeToString()
    if hashlib.sha256(result).hexdigest() != MODEL_SHA256:
        raise ValueError('Prepared model checksum mismatch; ONNX serialization may have changed')
    return result


def download_model(destination=DEFAULT_MODEL):
    destination = Path(destination).resolve()
    if destination.exists() and digest_file(destination) == MODEL_SHA256:
        write_source(destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as archive:
        digest, size = hashlib.sha256(), 0
        request = urllib.request.Request(ARCHIVE_URL, headers={'User-Agent': 'attendance-sg3/0.1'})
        with urllib.request.urlopen(request, timeout=60) as response:
            while block := response.read(1024*1024):
                size += len(block)
                if size > 40_000_000:
                    raise RuntimeError('Recognition archive too large')
                archive.write(block)
                digest.update(block)
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise RuntimeError('Recognition archive checksum mismatch')
        archive.seek(0)
        with zipfile.ZipFile(archive) as package:
            if package.getinfo('w600k_mbf.onnx').file_size > 20_000_000:
                raise RuntimeError('Recognition model too large')
            data = prepare_model(package.read('w600k_mbf.onnx'))
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, suffix='.download') as file:
        temporary = Path(file.name)
        file.write(data)
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    write_source(destination)
    return destination


def write_source(destination):
    destination.with_suffix('.source.json').write_text(json.dumps({
        'url': ARCHIVE_URL, 'archive_sha256': ARCHIVE_SHA256, 'member': 'w600k_mbf.onnx',
        'raw_sha256': RAW_SHA256, 'sha256': MODEL_SHA256,
        'transformation': 'Input/output/intermediate batch metadata only; graph operations and weights unchanged',
        'license': 'Non-commercial research only',
        'license_url': 'https://github.com/deepinsight/insightface/blob/master/python-package/README.md#license'
    }, indent=2)+'\n', encoding='utf-8')


# Stronger optional recognizer (16 Dec 2026). MobileFaceNet never reached its
# 0.65 threshold on ~30-70 px CR28 classroom faces; ArcFace ResNet-50 from the
# same InsightFace release uses the identical 112x112 RGB input, 5-point
# alignment and normalization, so SG1/SG2 and the SG3 output contract are unchanged.
R50_ARCHIVE_URL = 'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip'
R50_SHA256 = '4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43'
R50_MODEL = MODULE_ROOT/'assets/buffalo_l/w600k_r50.onnx'
MOBILEFACENET, ARCFACE_R50 = 'mobilefacenet_w600k', 'arcface_r50_w600k'
MODEL_FILES = {MOBILEFACENET: DEFAULT_MODEL, ARCFACE_R50: R50_MODEL}
MODEL_HASHES = {MOBILEFACENET: MODEL_SHA256, ARCFACE_R50: R50_SHA256}


def model_path(profile):
    """Installed weights for a named profile (an explicit path still overrides)."""
    return MODEL_FILES.get(profile['name'], DEFAULT_MODEL)


def download_r50(destination=R50_MODEL):
    """Fetch buffalo_l and keep only the checksum-verified ResNet-50 recognizer."""
    import io
    destination = Path(destination).resolve()
    if destination.exists() and digest_file(destination) == R50_SHA256:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(R50_ARCHIVE_URL, headers={'User-Agent': 'attendance-sg3/0.2'})
    buffer = io.BytesIO()
    with urllib.request.urlopen(request, timeout=120) as response:
        while block := response.read(1024*1024):
            buffer.write(block)
            if buffer.tell() > 400_000_000:
                raise RuntimeError('Recognition archive too large')
    with zipfile.ZipFile(buffer) as package:
        member = next(m for m in package.namelist() if m.endswith('w600k_r50.onnx'))
        data = package.read(member)
    if hashlib.sha256(data).hexdigest() != R50_SHA256:
        raise RuntimeError('ResNet-50 recognizer checksum mismatch')
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, suffix='.download') as file:
        temporary = Path(file.name)
        file.write(data)
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    destination.with_suffix('.source.json').write_text(json.dumps({
        'url': R50_ARCHIVE_URL, 'member': 'w600k_r50.onnx', 'sha256': R50_SHA256,
        'transformation': 'none', 'license': 'Non-commercial research only',
        'license_url': 'https://github.com/deepinsight/insightface/blob/master/python-package/README.md#license'
    }, indent=2)+'\n', encoding='utf-8')
    return destination


def default_profile(name=MOBILEFACENET):
    if name not in MODEL_HASHES:
        raise ValueError('Unknown recognition model '+repr(name))
    return {'name': name, 'sha256': MODEL_HASHES[name], 'dimension': 512,
            'size': 112, 'color_space': 'RGB', 'layout': 'CHW', 'dtype': 'float32',
            'mean': [127.5]*3, 'std': [127.5]*3, 'alignment': 'arcface_5point_scaled112'}


def validate_profile(profile):
    expected = set(default_profile())
    if set(profile) != expected or not isinstance(profile['name'], str) or not profile['name']:
        raise ValueError('Incomplete model profile')
    sha = profile['sha256']
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
        raise ValueError('Invalid model hash')
    if type(profile['dimension']) is not int or not 16 <= profile['dimension'] <= 4096 or type(profile['size']) is not int or not 32 <= profile['size'] <= 512:
        raise ValueError('Invalid model dimensions')
    if (profile['color_space'], profile['layout'], profile['dtype'], profile['alignment']) != ('RGB', 'CHW', 'float32', 'arcface_5point_scaled112'):
        raise ValueError('Unsupported preprocessing profile')
    for key in ('mean', 'std'):
        vector = np.asarray(profile[key])
        if vector.shape != (3,) or not np.issubdtype(vector.dtype, np.number) or not np.isfinite(vector).all():
            raise ValueError('Invalid preprocessing vectors')
    if min(profile['std']) <= 0:
        raise ValueError('Preprocessing standard deviations must be positive')
    return profile


def normalized_rows(vectors, dimension=None):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or (dimension is not None and vectors.shape[1] != dimension) or not np.isfinite(vectors).all():
        raise ValueError('Invalid embedding matrix')
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
    if (norms <= 1e-8).any():
        raise ValueError('Zero embedding cannot be matched')
    return np.ascontiguousarray(vectors/norms, dtype=np.float32)


def rgb_tensor(rgb, profile):
    size = profile['size']
    if rgb.dtype != np.uint8 or rgb.shape != (size, size, 3):
        raise ValueError('Enrollment must be an already aligned uint8 RGB square')
    return np.ascontiguousarray(((rgb.astype(np.float32)-profile['mean'])/profile['std']).transpose(2, 0, 1), dtype=np.float32)


class OnnxEmbedder:
    def __init__(self, path=None, profile=None, threads=2, backend=None):
        import onnxruntime as ort
        self.profile = validate_profile(profile or default_profile())
        path = Path(path) if path is not None else model_path(self.profile)
        if not path.is_file():
            raise ValueError('Recognition model missing; run sg3 download-model')
        if digest_file(path) != self.profile['sha256']:
            raise ValueError('Model checksum differs from its preprocessing profile')
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3  # R50 declares output batch 1 but runs batched
        self.requested_backend = backend_setting(backend)
        available = set(ort.get_available_providers())
        order = {"auto": ("tensorrt", "cuda", "cpu"), "tensorrt": ("tensorrt", "cuda", "cpu"),
                 "cuda": ("cuda", "cpu"), "cpu": ("cpu",)}[self.requested_backend]
        providers = [PROVIDERS[name] for name in order if PROVIDERS[name] in available]
        if not providers:
            raise RuntimeError(f"No compatible SG-3 ONNX Runtime provider for {self.requested_backend}")
        # An installed GPU provider can still fail to load its native libraries.
        while True:
            try:
                self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
                break
            except Exception:
                # ORT builds use different native exception classes. Never
                # suppress the final provider's error (e.g. an invalid model).
                if len(providers) == 1:
                    raise
                LOG.warning("SG-3 session initialization failed with %s first, retrying with %s",
                            providers[0], providers[1])
                providers = providers[1:]
        LOG.info("SG-3 requested=%s provider=%s", self.requested_backend, self.provider)
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1 or inputs[0].type != 'tensor(float)' or outputs[0].type != 'tensor(float)':
            raise ValueError('Expected one FP32 input and embedding output')
        shape, out = inputs[0].shape, outputs[0].shape
        if len(shape) != 4 or shape[1:] != [3, self.profile['size'], self.profile['size']] or len(out) != 2 or out[1] != self.profile['dimension']:
            raise ValueError('Model shapes differ from profile')
        self.fixed_batch = shape[0] if isinstance(shape[0], int) else None
        if self.fixed_batch not in (None, 1):
            raise ValueError('Fixed models must use batch one')
        self.input_name, self.output_name = inputs[0].name, outputs[0].name

    @property
    def provider(self):
        # Read live session state, including any ORT-managed runtime fallback.
        return self.session.get_providers()[0]

    @property
    def backend(self):
        return 'onnxruntime_' + self.provider.removesuffix('ExecutionProvider').lower()

    def embed(self, tensors):
        tensors = np.asarray(tensors)
        size = self.profile['size']
        if tensors.dtype != np.float32 or tensors.ndim != 4 or tensors.shape[1:] != (3, size, size) or not np.isfinite(tensors).all():
            raise ValueError('Invalid recognition input batch')
        if len(tensors) == 0:
            return np.empty((0, self.profile['dimension']), np.float32)
        if self.fixed_batch == 1 and len(tensors) > 1:
            return np.concatenate([self.embed(t[None]) for t in tensors])
        output = self.session.run([self.output_name], {self.input_name: np.ascontiguousarray(tensors)})[0]
        if output.shape != (len(tensors), self.profile['dimension']):
            raise ValueError('Recognition output batch shape changed')
        return normalized_rows(output, self.profile['dimension'])
