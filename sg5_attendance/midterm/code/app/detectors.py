"""App detector profiles; standalone SG1 implementations remain unchanged."""
import hashlib
from dataclasses import asdict

DEFAULT_DETECTOR = 'yunet'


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
        detector = ScrfdDetector(model, config)
    # Keep SG1's strict public contract; profile parameters live in app provenance.
    provenance = dict(name='yunet' if name=='yunet_classroom' else name, model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                      score_threshold=config.score_threshold)
    return detector, provenance, asdict(config)
