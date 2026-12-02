"""SG-1 SCRFD inference: aspect-preserving input, vectorized decoding, global NMS.

The neural weights are pretrained InsightFace SCRFD; this module owns the
preprocessing, scale selection, coordinate mapping and detection-only interface.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import cv2
import numpy as np
from .detector import Face, tile_origins, validate_image
from .model import DEFAULT_SCRFD_MODEL


@dataclass(frozen=True)
class ScrfdConfig:
    score_threshold: float = .5
    nms_threshold: float = .4
    input_long_side: int = 1920
    threads: int = 4
    tile_size: int = 0
    tile_overlap: float = .2
    max_faces: int = 1000
    top_k: int = 5000
    refine_small_faces: bool = False
    proposal_threshold: float = .2
    small_face_pixels: int = 48
    max_refinements: int = 32
    large_face_fallback_side: int = 640  # One smaller pass when the first pass finds no face.

    def validate(self):
        if not math.isfinite(self.score_threshold) or not 0 < self.score_threshold <= 1:
            raise ValueError("score_threshold must be in (0,1]")
        if not math.isfinite(self.nms_threshold) or not 0 <= self.nms_threshold <= 1:
            raise ValueError("nms_threshold must be in [0,1]")
        if not 320 <= self.input_long_side <= 2560 or self.input_long_side % 32:
            raise ValueError("input_long_side must be a multiple of 32 between 320 and 2560")
        if type(self.large_face_fallback_side) is not int or self.large_face_fallback_side != 0 and (
                not 320 <= self.large_face_fallback_side <= 2560 or self.large_face_fallback_side % 32):
            raise ValueError("large_face_fallback_side must be 0 or a multiple of 32 between 320 and 2560")
        if not 1 <= self.threads <= 16 or not 1 <= self.max_faces <= 4096 or not 1 <= self.top_k <= 100000:
            raise ValueError("invalid thread/face/top-k limits")
        if self.tile_size != 0 and self.tile_size < 64:
            raise ValueError("tile_size must be 0 or at least 64")
        if not math.isfinite(self.tile_overlap) or not 0 <= self.tile_overlap < .8:
            raise ValueError("tile_overlap must be in [0,0.8)")
        if not math.isfinite(self.proposal_threshold) or not 0 < self.proposal_threshold <= 1:
            raise ValueError("proposal_threshold must be in (0,1]")
        if not 8 <= self.small_face_pixels <= 128 or not 0 <= self.max_refinements <= 128:
            raise ValueError("invalid small-face refinement limits")


def prepare_input(image, long_side):
    """Cap both axes; pad at bottom/right to stride 32 without stretching."""
    height, width = image.shape[:2]
    scale = min(1.0, long_side / max(width, height))
    resized_width, resized_height = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA) if scale < 1 else image
    padded_width, padded_height = math.ceil(resized_width / 32) * 32, math.ceil(resized_height / 32) * 32
    padded = np.zeros((padded_height, padded_width, 3), dtype=np.uint8)
    padded[:resized_height, :resized_width] = resized
    # SCRFD expects RGB, (pixel - 127.5) / 128, NCHW float32.
    blob = cv2.dnn.blobFromImage(padded, 1 / 128.0, (padded_width, padded_height), (127.5, 127.5, 127.5), swapRB=True)
    return blob, width / resized_width, height / resized_height


def decode_heads(outputs, height, width, threshold, anchor_cache):
    """Decode three score/distance heads with two anchors and strides 8/16/32."""
    if len(outputs) != 9:
        raise RuntimeError("Expected SCRFD's three scores, three box and three landmark heads")
    candidates = []
    for level, stride in enumerate((8, 16, 32)):
        scores = np.asarray(outputs[level]).reshape(-1)
        distances = np.asarray(outputs[level + 3]).reshape(-1, 4)
        expected = (height // stride) * (width // stride) * 2
        if scores.size != expected or distances.shape[0] != expected:
            raise RuntimeError("SCRFD output dimensions differ from the padded input grid")
        selected = np.flatnonzero(np.isfinite(scores) & (scores >= threshold) & (scores <= 1))
        if selected.size == 0:
            continue
        key = (height, width, stride)
        if key not in anchor_cache:
            yy, xx = np.mgrid[:height // stride, :width // stride]
            centers = np.stack((xx, yy), axis=-1).reshape(-1, 2).astype(np.float32) * stride
            # At most a few shapes are needed for full-frame/tile inference.
            if len(anchor_cache) >= 12:
                anchor_cache.clear()
            anchor_cache[key] = np.repeat(centers, 2, axis=0)
        centers = anchor_cache[key][selected]
        d = distances[selected] * stride
        valid = np.all(np.isfinite(d) & (d >= 0), axis=1)
        centers, d, selected = centers[valid], d[valid], selected[valid]
        boxes = np.column_stack((centers[:, 0] - d[:, 0], centers[:, 1] - d[:, 1],
                                 centers[:, 0] + d[:, 2], centers[:, 1] + d[:, 3], scores[selected]))
        candidates.append(boxes)
    return np.concatenate(candidates) if candidates else np.empty((0, 5), dtype=np.float32)


class ScrfdDetector:
    def __init__(self, model: Path = DEFAULT_SCRFD_MODEL, config: ScrfdConfig = ScrfdConfig()):
        config.validate()
        if not Path(model).is_file():
            raise FileNotFoundError(f"SCRFD model missing: {model}. Run sg1 download-model --detector scrfd.")
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = config.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or len(self.session.get_outputs()) != 9 or len(inputs[0].shape) != 4 or inputs[0].shape[:2] != [1, 3] or inputs[0].type != "tensor(float)":
            raise ValueError("Unsupported SCRFD graph: expected dynamic 1x3xHxW and nine heads")
        if isinstance(inputs[0].shape[2], int) or isinstance(inputs[0].shape[3], int):
            raise ValueError("This adapter requires dynamic spatial dimensions")
        if any(isinstance(output.shape[0], int) for output in self.session.get_outputs()):
            raise ValueError("SCRFD output metadata must be dynamic. Run sg1 download-model --detector scrfd.")
        self.input_name = inputs[0].name
        self.config = config
        self._anchors = {}

    def _crop(self, image, offset_x=0, offset_y=0, threshold=None, *, long_side=None):
        height, width = image.shape[:2]
        blob, sx, sy = prepare_input(image, self.config.input_long_side if long_side is None else long_side)
        outputs = self.session.run(None, {self.input_name: blob})
        rows = decode_heads(outputs, blob.shape[2], blob.shape[3],
                            self.config.score_threshold if threshold is None else threshold, self._anchors)
        faces = []
        for x1, y1, x2, y2, score in rows:
            # Discard anchors wholly in padding; clip edge faces to source bounds.
            x1, x2 = max(0.0, float(x1) * sx), min(float(width), float(x2) * sx)
            y1, y2 = max(0.0, float(y1) * sy), min(float(height), float(y2) * sy)
            if x2 > x1 and y2 > y1:
                faces.append(Face((x1 + offset_x, y1 + offset_y, x2 - x1, y2 - y1), float(score)))
        return faces

    def _nms(self, faces, threshold):
        faces = [face for face in faces if face.confidence >= threshold]
        if not faces:
            return []
        keep = cv2.dnn.NMSBoxes([list(face.bbox) for face in faces], [face.confidence for face in faces],
                                0.0, self.config.nms_threshold, top_k=self.config.top_k)
        return sorted((faces[int(i)] for i in np.asarray(keep).reshape(-1)),
                      key=lambda face: (-face.confidence, face.bbox))

    def _refine(self, image, proposal):
        """Reclassify an uncertain small candidate in a 2x, contextual crop.

        Only a face overlapping the proposal can be rescued. Other crop faces
        cannot create unrelated detections, and the original pixels are untouched.
        """
        height, width = image.shape[:2]
        px, py, pw, ph = proposal.bbox
        crop_width, crop_height = min(width, 192), min(height, 192)
        x = min(max(0, round(px + pw / 2 - crop_width / 2)), width - crop_width)
        y = min(max(0, round(py + ph / 2 - crop_height / 2)), height - crop_height)
        crop = image[y:y + crop_height, x:x + crop_width]
        enlarged = cv2.resize(crop, (crop_width * 2, crop_height * 2), interpolation=cv2.INTER_LINEAR)
        result = []
        for face in self._crop(enlarged):
            bx, by, bw, bh = face.bbox
            bx, by, bw, bh = bx / 2 + x, by / 2 + y, bw / 2, bh / 2
            intersection = max(0, min(px + pw, bx + bw) - max(px, bx)) * max(0, min(py + ph, by + bh) - max(py, by))
            union = pw * ph + bw * bh - intersection
            if union > 0 and intersection / union >= .2:
                result.append(Face((bx, by, bw, bh), face.confidence))
        return result

    def detect(self, image):
        validate_image(image)
        refine = self.config.refine_small_faces and self.config.max_refinements > 0
        proposal_threshold = min(self.config.score_threshold, self.config.proposal_threshold) if refine else self.config.score_threshold
        faces = self._crop(image, threshold=proposal_threshold)
        height, width = image.shape[:2]
        tile = self.config.tile_size
        if tile and (height > tile or width > tile):
            for y in tile_origins(height, tile, self.config.tile_overlap):
                for x in tile_origins(width, tile, self.config.tile_overlap):
                    faces.extend(self._crop(image[y:y + tile, x:x + tile], x, y, proposal_threshold))
        candidates = self._nms(faces, proposal_threshold)
        accepted = [face for face in candidates if face.confidence >= self.config.score_threshold]
        small = [face for face in candidates if face.confidence < self.config.score_threshold
                 and max(face.bbox[2:]) <= self.config.small_face_pixels] if refine else []
        selected = small[:self.config.max_refinements]
        for face in selected:
            accepted.extend(self._refine(image, face))
        fallback = self.config.large_face_fallback_side
        fallback_calls = 0
        if not accepted and fallback and min(self.config.input_long_side,max(height,width)) > fallback:
            # Oversized close-up faces can exceed the learned receptive scale.
            # Keep the original-resolution pass for distant faces and perform
            # at most one lower-resolution rescue. Source coordinates/pixels
            # and score thresholds are preserved; no SG2/SG3 work happens here.
            accepted.extend(self._crop(image,long_side=fallback))
            fallback_calls = 1
        self.last_stats = {"candidates": len(candidates), "refinement_candidates": len(small),
                           "refinement_calls": len(selected), "refinement_limit_hit": len(small) > len(selected),
                           "large_face_fallback_calls": fallback_calls}
        return self._nms(accepted, self.config.score_threshold)[:self.config.max_faces]
