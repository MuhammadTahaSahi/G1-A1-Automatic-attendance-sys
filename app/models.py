"""Only integration code knows adjacent modules. Their production code remains isolated."""
import json
from .detectors import create_detector

# ArcFace ResNet-50 replaced MobileFaceNet for new imports on 16 Dec 2026:
# MobileFaceNet never reached its 0.65 threshold on ~30-70 px classroom faces.
DEFAULT_RECOGNIZER = 'arcface_r50_w600k'
MOBILEFACENET = 'mobilefacenet_w600k'
# On the CR28 excerpt (PROJECT_RECORD R22) R50 votes at cosine >=0.30 / margin
# >=0.06 never disagreed with their track's identity; 0.32 adds headroom.
R50_MATCH = dict(threshold=.32, margin=.06)


def gallery_profile(path):
    """Recognition profile stored in a gallery's contract (read-only)."""
    from sg3_recognition.gallery import connect
    connection = connect(path, readonly=True)
    try:
        row = connection.execute("SELECT value FROM metadata WHERE key='contract'").fetchone()
    finally:
        connection.close()
    if row is None:
        raise ValueError('Gallery has no recognition contract; import photos again')
    return json.loads(row[0])['profile']


def recognizer_of(library):
    """Recognizer of an active library record; older records are MobileFaceNet."""
    return (library or {}).get('recognizer', MOBILEFACENET)


def recognition_settings(recognizer):
    """Match thresholds for a recognizer; MobileFaceNet keeps SG3's defaults."""
    return dict(R50_MATCH) if recognizer == DEFAULT_RECOGNIZER else {}


def tracker_for_recognizer(config, recognizer):
    """SG4 identity votes must accept what SG3 accepts, or matches never vote."""
    settings = recognition_settings(recognizer)
    if settings and 'min_vote_similarity' in config:
        config = dict(config, min_vote_similarity=settings['threshold'])
    return config


def ensure_recognizer(profile):
    from sg3_recognition.model import ARCFACE_R50, model_path, download_r50
    if profile['name'] == ARCFACE_R50 and not model_path(profile).is_file():
        download_r50()


class Models:
    def __init__(self, workspace, gallery=None, *, detector='scrfd', quality_config=None, recognizer=None):
        from sg1_face_detection.frames import FrameStore
        from sg2_face_quality.quality import QualityProcessor
        from sg2_face_quality.storage import ArtifactStore
        from sg2_face_quality.pipeline import Pipeline as QualityPipeline
        from sg3_recognition.model import OnnxEmbedder, default_profile
        from sg3_recognition.config import RecognitionConfig
        # A gallery fixes its own recognizer, so old MobileFaceNet galleries keep
        # working; new photo imports use the requested/default recognizer.
        profile = gallery_profile(gallery) if gallery else default_profile(recognizer or DEFAULT_RECOGNIZER)
        ensure_recognizer(profile)
        recognition_config = RecognitionConfig(**recognition_settings(profile['name']))
        self.detector, self.provenance, self.detector_config = create_detector(detector)
        # Same-process consumers finish before leases expire. No lecture-length archives.
        self.frames = FrameStore(workspace/'frames', max_frames=128, max_bytes=128*1024*1024, retention_seconds=2.)
        self.faces = ArtifactStore(workspace/'faces', max_files=4096, max_bytes=64*1024*1024)
        from sg2_face_quality.config import QualityConfig
        self.quality = QualityPipeline(QualityProcessor(quality_config or QualityConfig()), self.faces, self.frames.root)
        self.recognition_config = recognition_config
        self.embedder = OnnxEmbedder(profile=profile, threads=recognition_config.threads, backend=recognition_config.backend)
        self.recognition = None
        if gallery:
            from sg3_recognition.gallery import Gallery
            from sg3_recognition.pipeline import Pipeline as RecognitionPipeline
            self.gallery = Gallery.load(gallery, self.embedder.profile)
            self.recognition = RecognitionPipeline(self.embedder, self.gallery, recognition_config, self.faces.root)

    def detect_and_filter(self, image, frame_id, timestamp_ms, stream):
        import time
        from sg1_face_detection.protocol import make_message
        start = time.perf_counter()
        faces = self.detector.detect(image)
        elapsed = (time.perf_counter()-start)*1000
        descriptor, _ = self.frames.wait_for_capacity(image, frame_id)
        sg1 = make_message(stream_id=stream, frame_id=frame_id, timestamp_ms=timestamp_ms,
                           frame=descriptor, faces=faces, detector=self.provenance, inference_ms=elapsed)
        return sg1, self.quality.process(sg1)

    def close(self):
        self.frames.close(wait_seconds=2.05)
        self.faces.close(wait_seconds=2.05)
