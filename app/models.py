"""Only integration code knows adjacent modules. Their production code remains isolated."""
from .detectors import create_detector


class Models:
    def __init__(self, workspace, gallery=None, *, detector='scrfd', quality_config=None):
        from sg1_face_detection.frames import FrameStore
        from sg2_face_quality.quality import QualityProcessor
        from sg2_face_quality.storage import ArtifactStore
        from sg2_face_quality.pipeline import Pipeline as QualityPipeline
        from sg3_recognition.model import OnnxEmbedder
        from sg3_recognition.config import RecognitionConfig
        recognition_config = RecognitionConfig()
        self.detector, self.provenance, self.detector_config = create_detector(detector)
        # Same-process consumers finish before leases expire. No lecture-length archives.
        self.frames = FrameStore(workspace/'frames', max_frames=128, max_bytes=128*1024*1024, retention_seconds=2.)
        self.faces = ArtifactStore(workspace/'faces', max_files=4096, max_bytes=64*1024*1024)
        from sg2_face_quality.config import QualityConfig
        self.quality = QualityPipeline(QualityProcessor(quality_config or QualityConfig()), self.faces, self.frames.root)
        self.embedder = OnnxEmbedder(threads=recognition_config.threads, backend=recognition_config.backend)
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
