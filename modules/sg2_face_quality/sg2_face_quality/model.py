"""SG-2 owns its pinned lightweight landmark model; no SG-1 imports."""
import hashlib
from pathlib import Path
import urllib.request

MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = MODULE_ROOT / 'assets/face_landmarks_yunet_2023mar.onnx'
MODEL_SHA256 = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
MODEL_URL = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'


def download_model(destination=DEFAULT_MODEL):
    destination = Path(destination).resolve()
    if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == MODEL_SHA256:
        return destination
    request = urllib.request.Request(MODEL_URL, headers={'User-Agent': 'attendance-sg2/0.1'})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(1_000_001)
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError('SG-2 landmark model checksum mismatch')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.download')
    temporary.write_bytes(data)
    temporary.replace(destination)
    return destination
