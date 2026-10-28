"""Pretrained face detector. Quality assessment and recognition belong downstream."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import cv2
import numpy as np
from .model import DEFAULT_MODEL


@dataclass(frozen=True)
class Face:
    bbox: tuple[float, float, float, float]
    confidence: float

    def to_dict(self):
        return {"bbox": list(self.bbox), "confidence": self.confidence}


@dataclass(frozen=True)
class DetectorConfig:
    score_threshold: float = 0.6
    nms_threshold: float = 0.3
    max_input_width: int = 1280  # 0 preserves original resolution.
    tile_size: int = 0  # Optional overlapping original-resolution crops for small faces.
    tile_overlap: float = 0.2
    top_k: int = 5000
    max_faces: int = 1000

    def validate(self):
        if not 0 < self.score_threshold <= 1 or not 0 <= self.nms_threshold <= 1:
            raise ValueError("score_threshold must be in (0,1]; nms_threshold must be in [0,1]")
        if self.max_input_width != 0 and self.max_input_width < 32:
            raise ValueError("max_input_width must be 0 or at least 32")
        if self.tile_size != 0 and self.tile_size < 64:
            raise ValueError("tile_size must be 0 or at least 64")
        if not math.isfinite(self.tile_overlap) or not 0 <= self.tile_overlap < 0.8:
            raise ValueError("tile_overlap must be in [0,0.8)")
        if not 1 <= self.max_faces <= 4096 or not 1 <= self.top_k <= 100000:
            raise ValueError("invalid face/top_k limit")


def validate_image(image: np.ndarray):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected uint8 BGR image with shape HxWx3")
    if image.shape[0] < 1 or image.shape[1] < 1 or image.nbytes > 64 * 1024 * 1024:
        raise ValueError("empty image or frame larger than 64 MiB")


def tile_origins(length: int, size: int, overlap: float) -> list[int]:
    if length <= size:
        return [0]
    step = max(1, round(size * (1 - overlap)))
    positions = list(range(0, length - size + 1, step))
    if positions[-1] != length - size:
        positions.append(length - size)
    return positions


class YuNetDetector:
    def __init__(self, model: Path = DEFAULT_MODEL, config: DetectorConfig = DetectorConfig()):
        config.validate()
        if not Path(model).is_file():
            raise FileNotFoundError(f"Model missing: {model}. Run sg1 download-model first.")
        self.config = config
        self.model = str(Path(model).resolve())
        self._detector = cv2.FaceDetectorYN_create(self.model, "", (320, 320), config.score_threshold,
                                                 config.nms_threshold, config.top_k,
                                                 cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)

    def _detect_crop(self, image: np.ndarray, offset_x: int = 0, offset_y: int = 0) -> list[Face]:
        height, width = image.shape[:2]
        if self.config.max_input_width and width > self.config.max_input_width:
            new_width = self.config.max_input_width
            new_height = max(1, round(height * new_width / width))
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        input_height, input_width = image.shape[:2]
        self._detector.setInputSize((input_width, input_height))
        _, rows = self._detector.detect(np.ascontiguousarray(image))
        if rows is None:
            return []
        sx, sy = width / input_width, height / input_height
        faces = []
        for row in rows:
            x, y, w, h = [float(v) for v in row[:4]]
            score = float(row[-1])
            if not all(math.isfinite(v) for v in (x, y, w, h, score)):
                continue
            x1, y1 = max(0.0, x * sx), max(0.0, y * sy)
            x2, y2 = min(float(width), (x + w) * sx), min(float(height), (y + h) * sy)
            if x2 > x1 and y2 > y1:
                faces.append(Face((x1 + offset_x, y1 + offset_y, x2 - x1, y2 - y1), max(0.0, min(score, 1.0))))
        return faces

    def detect(self, image: np.ndarray) -> list[Face]:
        validate_image(image)
        height, width = image.shape[:2]
        faces = self._detect_crop(image)
        tile = self.config.tile_size
        if tile and (width > tile or height > tile):
            for y in tile_origins(height, tile, self.config.tile_overlap):
                for x in tile_origins(width, tile, self.config.tile_overlap):
                    faces.extend(self._detect_crop(image[y:y + tile, x:x + tile], x, y))
        if not faces:
            return []
        # Global NMS removes detections duplicated across overlapping tiles.
        indices = cv2.dnn.NMSBoxes([list(f.bbox) for f in faces], [f.confidence for f in faces],
                                   self.config.score_threshold, self.config.nms_threshold, top_k=self.config.top_k)
        kept = [faces[int(i)] for i in np.asarray(indices).reshape(-1)]
        return sorted(kept, key=lambda f: (-f.confidence, f.bbox))[:self.config.max_faces]


class MockDetector:
    """Deliberately fake fixed boxes for interface work. Message provenance marks it mock."""
    def __init__(self, boxes: list[Face] | None = None):
        self.boxes = boxes

    def detect(self, image: np.ndarray) -> list[Face]:
        validate_image(image)
        h, w = image.shape[:2]
        if self.boxes is not None:
            for face in self.boxes:
                x, y, width, height = face.bbox
                if not all(math.isfinite(v) for v in (*face.bbox, face.confidence)) or min(x, y) < 0 or min(width, height) <= 0 or x + width > w or y + height > h or not 0 <= face.confidence <= 1:
                    raise ValueError("mock boxes must be inside the frame with confidence in [0,1]")
            return list(self.boxes)
        # Stable hardcoded normalized locations, mapped to this frame's pixel size.
        return [Face((w * .15, h * .2, w * .12, h * .22), .95),
                Face((w * .55, h * .25, w * .1, h * .2), .85)]
