"""App detector profiles; standalone SG1 implementations remain unchanged."""
import hashlib
import os
from dataclasses import asdict

DEFAULT_DETECTOR = 'yunet'
SG1_BACKENDS = ('auto', 'cpu', 'tensorrt')


def sg1_backend():
    """SG1_BACKEND env var: auto (default) = TensorRT if it loads, else CPU; cpu; tensorrt (fail loudly)."""
    value = os.environ.get('SG1_BACKEND', 'auto').strip().lower() or 'auto'
    if value not in SG1_BACKENDS:
        raise ValueError(f'SG1_BACKEND must be one of {SG1_BACKENDS}, got {value!r}')
    return value


def validate_detector(name):
    if not isinstance(name, str) or name not in ('yunet', 'yunet_classroom', 'scrfd'):
        raise ValueError('Choose YuNet, YuNet classroom detail or SCRFD for face detection')
    return name


def create_detector(name):
    validate_detector(name)
    from sg1_face_detection.model import DEFAULT_MODEL, DEFAULT_SCRFD_MODEL
    if name in ('yunet', 'yunet_classroom'):
        from sg1_face_detection.detector import YuNetDetector, DetectorConfig
        model = DEFAULT_MODEL
        config = DetectorConfig(max_input_width=960 if name=='yunet_classroom' else 640, max_faces=256)
        detector = YuNetDetector(model, config)
    else:
        from sg1_face_detection.scrfd import ScrfdDetector, ScrfdConfig
        model = DEFAULT_SCRFD_MODEL
        config = ScrfdConfig(max_faces=256)
        detector = ScrfdDetector(model, config, backend=sg1_backend())
    # Keep SG1's strict public contract; profile parameters live in app provenance.
    provenance = dict(name='yunet' if name=='yunet_classroom' else name, model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                      score_threshold=config.score_threshold)
    detector_config = asdict(config)
    if name == 'scrfd':
        # Records what actually ran (tensorrt or cpu, and why it fell back) in every run's provenance.
        # Kept out of `provenance`: that dict is the SG1 wire `detector` object, whose schema
        # forbids extra keys, so adding `backend` there rejected every SCRFD frame.
        detector_config['backend'] = detector.backend_info
    return detector, provenance, detector_config