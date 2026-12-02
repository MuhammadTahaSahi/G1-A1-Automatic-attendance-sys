"""Pinned, checksum verified pretrained YuNet model download."""
from __future__ import annotations
import hashlib
from pathlib import Path
import urllib.request
import tempfile
import zipfile
import json

MODULE_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "face_detection_yunet_2023mar.onnx"
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
MODEL_COMMIT = "f12e12798e8314f7c074a6656816c048dcc95b7a"
MODEL_URL = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{MODEL_COMMIT}/models/face_detection_yunet/{MODEL_NAME}"
DEFAULT_MODEL = MODULE_ROOT / "assets" / MODEL_NAME
DEFAULT_SCRFD_MODEL = MODULE_ROOT / "assets" / "scrfd_2.5g_dynamic.onnx"
# Built on the Jetson by tools/build_scrfd_tensorrt.py (same default path).
DEFAULT_SCRFD_ENGINE = MODULE_ROOT / "assets" / "scrfd_2.5g_fp16.engine"
SCRFD_ARCHIVE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip"
SCRFD_ARCHIVE_SHA256 = "d98264bd8f2dc75cbc2ddce2a14e636e02bb857b3051c234b737bf3b614edca9"
SCRFD_RAW_SHA256 = "041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9"
SCRFD_SHA256 = "bf228ee587ee4ef9aa183801878d9aa72b6549dfaf740372c209afed2ae0db81"


def download_model(destination: Path = DEFAULT_MODEL) -> Path:
    destination = destination.resolve()
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == MODEL_SHA256:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "attendance-sg1/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(1_000_001)
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("YuNet download checksum mismatch; model was not installed")
    temporary = destination.with_suffix(".download")
    temporary.write_bytes(data)
    temporary.replace(destination)
    return destination


def prepare_scrfd_model(data: bytes) -> bytes:
    """Repair dynamic output shape annotations without changing any neural weights."""
    if hashlib.sha256(data).hexdigest() != SCRFD_RAW_SHA256:
        raise RuntimeError("SCRFD weights checksum mismatch")
    import onnx
    graph = onnx.load_model_from_string(data)
    for index, output in enumerate(graph.graph.output):
        dimension = output.type.tensor_type.shape.dim[0]
        dimension.ClearField("dim_value")
        dimension.dim_param = f"anchors_stride{(8, 16, 32)[index % 3]}"
    prepared = graph.SerializeToString()
    if hashlib.sha256(prepared).hexdigest() != SCRFD_SHA256:
        raise RuntimeError("Prepared SCRFD graph checksum mismatch")
    return prepared


def download_scrfd_model(destination: Path = DEFAULT_SCRFD_MODEL) -> Path:
    """Fetch the official pack; extract only detection weights, never identity models.

    The upstream pretrained weights permit non-commercial research only. See
    scrfd.NOTICE and the official model zoo. The public archive is ~276 MB;
    the installed detection graph is only ~3.3 MB.
    """
    destination = destination.resolve()
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == SCRFD_SHA256:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(SCRFD_ARCHIVE_URL, headers={"User-Agent": "attendance-sg1/0.2"})
    with tempfile.TemporaryFile() as archive:
        digest, size = hashlib.sha256(), 0
        with urllib.request.urlopen(request, timeout=60) as response:
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > 280_000_000:
                    raise RuntimeError("SCRFD archive exceeded its size limit")
                digest.update(block)
                archive.write(block)
        if digest.hexdigest() != SCRFD_ARCHIVE_SHA256:
            raise RuntimeError("SCRFD archive checksum mismatch; model was not installed")
        archive.seek(0)
        with zipfile.ZipFile(archive) as package:
            data = package.read("buffalo_m/det_2.5g.onnx")
    prepared = prepare_scrfd_model(data)
    temporary = destination.with_suffix(".download")
    temporary.write_bytes(prepared)
    temporary.replace(destination)
    destination.with_suffix(".source.json").write_text(json.dumps({
        "url": SCRFD_ARCHIVE_URL, "archive_sha256": SCRFD_ARCHIVE_SHA256,
        "member": "buffalo_m/det_2.5g.onnx", "parent_sha256": SCRFD_RAW_SHA256,
        "sha256": SCRFD_SHA256,
        "transformation": "Only first-axis output metadata changed to symbolic anchor counts; neural weights unchanged",
        "bytes": len(prepared),
        "license": "Non-commercial research only",
        "license_url": "https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md"
    }, indent=2) + "\n", encoding="utf-8")
    return destination
