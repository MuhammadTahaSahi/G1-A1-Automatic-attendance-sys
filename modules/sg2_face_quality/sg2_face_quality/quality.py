"""Cheap rejection before landmark inference; actual quality never uses identity."""
import math
import cv2
import numpy as np
from .config import QualityConfig
from .geometry import align_and_normalize, estimate_pose, roi_bounds


def basic_metrics(roi, max_blur_side=256):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Laplacian variance is resolution dependent. Evaluate large portrait ROIs
    # at a bounded scale, retaining native pixels for small surveillance faces.
    # Never upscale a tiny face or change size/exposure evidence or alignment.
    blur_gray = gray
    if max_blur_side and max(gray.shape) > max_blur_side:
        scale = max_blur_side / max(gray.shape)
        blur_gray = cv2.resize(gray, (max(1, round(gray.shape[1]*scale)), max(1, round(gray.shape[0]*scale))),
                               interpolation=cv2.INTER_AREA)
    return {'blur_variance': float(cv2.Laplacian(blur_gray, cv2.CV_64F).var()),
            'mean_intensity': float(gray.mean()), 'dark_fraction': float(np.mean(gray <= 10)),
            'bright_fraction': float(np.mean(gray >= 245)), 'width': roi.shape[1], 'height': roi.shape[0]}


def hard_reasons(metrics, bbox, config):
    reasons = []
    if bbox[2] < config.min_width or bbox[3] < config.min_height:
        reasons.append('too_small')
    if metrics['blur_variance'] < config.min_blur_variance:
        reasons.append('blur')
    if metrics['mean_intensity'] < config.min_mean_intensity or metrics['dark_fraction'] > config.max_dark_fraction:
        reasons.append('underexposed')
    if metrics['mean_intensity'] > config.max_mean_intensity or metrics['bright_fraction'] > config.max_bright_fraction:
        reasons.append('overexposed')
    return reasons


def quality_score(metrics, pose, bbox, config):
    blur = min(1., math.sqrt(metrics['blur_variance']/config.target_blur_variance))
    illumination = max(0., 1-abs(metrics['mean_intensity']-127.5)/127.5)
    size = min(1., min(bbox[2]/config.min_width, bbox[3]/config.min_height)/2)
    pose_score = (max(0., math.cos(math.radians(pose['yaw_deg']))) *
                  max(0., math.cos(math.radians(pose['pitch_deg']))) *
                  max(0., math.cos(math.radians(pose['roll_deg'])))) if pose else 0.
    components = {'blur': blur, 'illumination': illumination, 'pose': pose_score, 'size': size}
    weights = {'blur': .35, 'illumination': .25, 'pose': .25, 'size': .15}
    score = math.prod(components[name] ** weight for name, weight in weights.items())
    return float(np.clip(score, 0, 1)), components


def mock_aligned(size):
    image = np.full((size, size, 3), 110, np.uint8)
    cv2.ellipse(image, (size//2, size//2), (int(size*.32), int(size*.43)), 0, 0, 360, (205, 170, 130), -1)
    for x in (.34, .66):
        cv2.circle(image, (int(size*x), int(size*.4)), max(1, size//25), (25, 25, 25), -1)
    cv2.line(image, (size//2, int(size*.48)), (size//2, int(size*.62)), (90, 90, 90), 2)
    cv2.line(image, (int(size*.38), int(size*.75)), (int(size*.62), int(size*.75)), (90, 40, 40), 2)
    return image  # Explicit mock RGB image, not biometric evidence.


class QualityProcessor:
    def __init__(self, config=QualityConfig(), landmarker=None, mode='quality'):
        self.config = config.validate()
        if mode not in ('quality', 'mock'):
            raise ValueError('Unknown quality mode')
        self.mode, self.landmarker = mode, landmarker
        if mode == 'quality' and landmarker is None:
            from .landmarks import YuNetLandmarks
            self.landmarker = YuNetLandmarks(config)

    def process_face(self, image, face, index):
        config = self.config
        bbox = face['bbox']
        bounds = roi_bounds(bbox, image.shape[1], image.shape[0])
        x, y, w, h = bounds
        roi = image[y:y+h, x:x+w]
        result = {'face_index': index, 'bbox': list(bbox), 'roi_bbox': list(bounds),
                  'detection_confidence': face['confidence'], 'quality': 0., 'accepted': False,
                  'rejection_reasons': [], 'metrics': None, 'score_components': None,
                  'pose': None, 'landmarks': None, 'alignment': None, 'aligned_face': None, 'tensor': None}
        if self.mode == 'mock':
            rgb = mock_aligned(config.output_size)
            tensor = np.ascontiguousarray(((rgb.astype(np.float32)-config.tensor_mean)/config.tensor_std).transpose(2, 0, 1), dtype=np.float32)
            result.update(quality=.9, accepted=True)
            return result, (rgb, tensor), roi
        metrics = basic_metrics(roi, config.max_blur_side)
        result['metrics'] = metrics
        reasons = hard_reasons(metrics, bbox, config)
        points = None
        if not reasons:
            points = self.landmarker.extract(image, bbox)
            if points is None:
                reasons.append('landmarks_unavailable')
            else:
                try:
                    points = np.asarray(points, np.float64)
                    if points.shape != (5, 2) or not np.isfinite(points).all():
                        raise ValueError('Invalid landmark output')
                    result['landmarks'] = points.tolist()
                    pose = estimate_pose(points, image.shape[1], image.shape[0], config.camera_matrix)
                    result['pose'] = pose
                    if pose['reprojection_error_ratio'] > config.max_pose_error_ratio:
                        reasons.append('pose_unreliable')
                    for axis in ('yaw', 'pitch', 'roll'):
                        if abs(pose[f'{axis}_deg']) > getattr(config, f'max_{axis}_deg'):
                            reasons.append(f'pose_{axis}')
                except (ValueError, cv2.error):
                    reasons.append('pose_unreliable')
        score, components = quality_score(metrics, result['pose'], bbox, config)
        result.update(quality=score, score_components=components)
        if not reasons and score < config.min_quality:
            reasons.append('low_quality_score')
        artifacts = None
        if not reasons:
            try:
                rgb, tensor, alignment = align_and_normalize(image, points, config)
                result['alignment'] = alignment
                artifacts = (rgb, tensor)
                result['accepted'] = True
            except (ValueError, cv2.error):
                reasons.append('alignment_unreliable')
        result['rejection_reasons'] = reasons
        return result, artifacts, roi
