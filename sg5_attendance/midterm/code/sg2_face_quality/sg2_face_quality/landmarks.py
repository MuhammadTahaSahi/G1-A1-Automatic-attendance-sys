import cv2
import hashlib
import numpy as np
from .geometry import box_iou
from .model import DEFAULT_MODEL


class YuNetLandmarks:
    """Re-estimate five landmarks inside a contextual SG-1 face region on CPU.

    The landmark detection must overlap the supplied face, preventing a neighboring
    face from being substituted when the intended ROI is occluded.
    """
    def __init__(self, config, model=DEFAULT_MODEL):
        if not model.is_file():
            raise FileNotFoundError('Run python -m sg2_face_quality download-model first')
        self.config = config
        self.model_name = 'yunet5'
        self.model_sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
        self.detector = cv2.FaceDetectorYN.create(str(model), '', (320, 320),
                                                config.landmark_score_threshold, .3, 1000)

    def extract(self, image, bbox):
        height, width = image.shape[:2]
        x, y, w, h = bbox
        margin = self.config.landmark_context
        x0, y0 = max(0, int(np.floor(x-w*margin))), max(0, int(np.floor(y-h*margin)))
        x1, y1 = min(width, int(np.ceil(x+w*(1+margin)))), min(height, int(np.ceil(y+h*(1+margin))))
        crop = image[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        scale = min(1., self.config.max_landmark_side/max(ch, cw))
        resized = cv2.resize(crop, (max(1, round(cw*scale)), max(1, round(ch*scale))), interpolation=cv2.INTER_AREA) if scale < 1 else crop
        rh, rw = resized.shape[:2]
        sx, sy = cw/rw, ch/rh
        self.detector.setInputSize((rw, rh))
        rows = self.detector.detect(resized)[1]
        if rows is None:
            return None
        choices = []
        for row in rows:
            box = [float(row[0])*sx+x0, float(row[1])*sy+y0, float(row[2])*sx, float(row[3])*sy]
            overlap = box_iou(box, bbox)
            points = row[4:14].reshape(5, 2).astype(np.float64) * [sx, sy] + [x0, y0]
            if overlap >= self.config.min_landmark_box_iou and np.isfinite(points).all() and np.all(points >= [0, 0]) and np.all(points < [width, height]):
                choices.append((overlap, float(row[14]), points))
        return max(choices, key=lambda item: (item[0], item[1]))[2] if choices else None
