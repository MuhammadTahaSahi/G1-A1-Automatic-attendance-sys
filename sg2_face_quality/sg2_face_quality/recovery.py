"""Opt-in SG02 recovery for a fixed classroom view; never invent facial detail.

The standard QualityProcessor is unchanged. This processor preserves V1 shapes
and fields. Its last_diagnostics sidecar describes retries and gamma correction;
last_preview is diagnostic only and must never be emitted for a rejected face.
Pose limits are provisional engineering limits, not a calibrated accuracy claim.
"""
from dataclasses import replace
import math

import cv2
import numpy as np

from .config import QualityConfig
from .geometry import align_and_normalize, box_iou, estimate_pose, roi_bounds
from .landmarks import YuNetLandmarks
from .quality import basic_metrics, hard_reasons, quality_score

RECOVERY_VERSION = 'classroom-recovery-v1'


def classroom_config():
    # Roll is removable by the similarity warp. Moderate yaw/pitch are tolerated,
    # not frontalized; the far cheek/eye is never synthesized or mirrored.
    return replace(QualityConfig(), max_yaw_deg=60., max_pitch_deg=50., max_roll_deg=85.)


def gamma_lut(gamma):
    if not math.isfinite(gamma) or not .6 <= gamma <= 1.6:
        raise ValueError('Gamma must be in [0.6,1.6]')
    # Lookup table: output=255*(input/255)^gamma. Gamma<1 brightens; gamma>1
    # darkens. Bounds limit the correction and preserve intensity ordering.
    return np.clip(np.rint(255 * (np.arange(256) / 255.) ** gamma), 0, 255).astype(np.uint8)


def exposure_gamma(roi, metrics, config):
    """Monotone bounded correction of recoverable exposure, never clipped detail."""
    mean = metrics['mean_intensity']
    if config.min_mean_intensity <= mean <= config.max_mean_intensity:
        return 1.
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Exposure correction needs remaining contrast/detail. Do not brighten
    # near-black, darken near-white or try to recover heavily clipped pixels.
    if (mean < 25 or mean > 230 or gray.std() < 8 or
            metrics['dark_fraction'] > config.max_dark_fraction or
            metrics['bright_fraction'] > config.max_bright_fraction):
        return 1.
    # Aim toward mean 90 for a dark crop or 170 for a bright crop. Solving
    # (mean/255)^gamma=target/255 gives the logarithm ratio, clipped to 0.6..1.6.
    target = 90. if mean < config.min_mean_intensity else 170.
    return float(np.clip(math.log(target / 255.) / math.log(mean / 255.), .6, 1.6))


def plausible_landmarks(points, bbox, image_shape):
    """Reject collapsed/swapped/off-face points before fitting a warp."""
    p = np.asarray(points, np.float64)
    if p.shape != (5, 2) or not np.isfinite(p).all():
        return False
    height, width = image_shape[:2]
    if np.any(p < 0) or np.any(p >= [width, height]):
        return False
    x, y, w, h = bbox
    if np.any(p < [x - .2*w, y - .2*h]) or np.any(p > [x + 1.2*w, y + 1.2*h]):
        return False
    # Check eye separation and use the eye line as a local coordinate frame.
    # Relative nose/mouth placement below rejects swapped/off-face points
    # while allowing moderate roll; this is a geometry check, not recognition.
    eye_vector = p[1] - p[0]
    eye_distance = np.linalg.norm(eye_vector)
    if eye_distance < max(3., .15*min(w, h)) or eye_distance > 1.1*max(w, h):
        return False
    horizontal = eye_vector / eye_distance
    vertical = np.array([-horizontal[1], horizontal[0]])
    # Ordering is image-left to image-right, including moderate camera roll.
    if horizontal[0] <= 0:
        return False
    eyes = (p[0] + p[1]) / 2
    mouth = (p[3] + p[4]) / 2
    mouth_height = float((mouth-eyes) @ vertical) / eye_distance
    nose_height = float((p[2]-eyes) @ vertical) / eye_distance
    return (.3 <= mouth_height <= 4. and -.25 <= nose_height <= mouth_height + .25
            and .15 <= np.linalg.norm(p[4]-p[3]) / eye_distance <= 1.8
            and (p[4]-p[3]) @ horizontal > 0)


class RetryLandmarks(YuNetLandmarks):
    """Retry contextual YuNet with interpolation, CLAHE and +/-30 degree views.

    All points and boxes are mapped back to the ORIGINAL frame. IoU association
    prevents selecting a neighboring face. Upsampling assists inference only;
    size, blur and clipping gates always use native source pixels.
    """
    def __init__(self, config):
        super().__init__(config)
        self.last_attempt = 'none'

    def extract(self, image, bbox):
        points = super().extract(image, bbox)
        if points is not None and plausible_landmarks(points, bbox, image.shape):
            self.last_attempt = 'native_context'
            return points
        height, width = image.shape[:2]
        x, y, w, h = bbox
        # Retry with 65% context when the standard search failed. Enlarging
        # this search may help YuNet, but never changes the native size gate.
        x0, y0 = max(0, int(x-.65*w)), max(0, int(y-.65*h))
        x1, y1 = min(width, int(np.ceil(x+1.65*w))), min(height, int(np.ceil(y+1.65*h)))
        crop = image[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        side = max(cw, ch)
        scale = min(4., max(1., 192./side))
        rw, rh = max(1, round(cw*scale)), max(1, round(ch*scale))
        # Bicubic enlargement helps landmark inference only (at most 4x,
        # toward side 192). It does not create new source facial detail.
        enlarged = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_CUBIC)
        sx, sy = rw/cw, rh/ch
        # CLAHE enhances local contrast on Lab luminance (clip=2, tiles=4x4)
        # for landmark detection. The accepted output is still warped from
        # original pixels, with only an eligible gamma correction afterward.
        lab = cv2.cvtColor(enlarged, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2., tileGridSize=(4, 4)).apply(lab[:, :, 0])
        contrast = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        # Try unchanged enlargement, contrast enhancement, then +/-30-degree
        # views to help locate tilted faces. These are temporary search views.
        attempts = [('enlarged_context', enlarged, 0), ('clahe_context', contrast, 0),
                    ('roll_plus30', contrast, 30), ('roll_minus30', contrast, -30)]
        for name, source, angle in attempts:
            transform = cv2.getRotationMatrix2D((rw/2, rh/2), angle, 1.)
            trial = cv2.warpAffine(source, transform, (rw, rh), borderMode=cv2.BORDER_REFLECT_101) if angle else source
            self.detector.setInputSize((rw, rh))
            rows = self.detector.detect(trial)[1]
            # Invert the trial rotation, undo enlargement and add crop offsets
            # before using any boxes/landmarks. The final warp must be fitted
            # to original-frame coordinates, not coordinates of a retry view.
            inverse = cv2.invertAffineTransform(transform)
            choices = []
            for row in rows if rows is not None else []:
                a, b, c, d = [float(v) for v in row[:4]]
                corners = np.array([[a,b], [a+c,b], [a,b+d], [a+c,b+d]])
                corners = (corners @ inverse[:, :2].T + inverse[:, 2]) / [sx,sy] + [x0,y0]
                low, high = corners.min(axis=0), corners.max(axis=0)
                mapped_box = [*low, *(high-low)]
                overlap = box_iou(mapped_box, bbox)
                p = row[4:14].reshape(5,2).astype(np.float64)
                p = (p @ inverse[:, :2].T + inverse[:, 2]) / [sx,sy] + [x0,y0]
                if overlap >= self.config.min_landmark_box_iou and plausible_landmarks(p, bbox, image.shape):
                    choices.append((overlap, float(row[14]), p))
            if choices:
                self.last_attempt = name
                return max(choices, key=lambda item:(item[0],item[1]))[2]
        self.last_attempt = 'all_retries_failed'
        return None


class RecoveryProcessor:
    """Align first, validate visible geometry, then decide whether to emit SG03 input."""
    def __init__(self, config=None, landmarker=None):
        self.config = (config or classroom_config()).validate()
        self.landmarker = landmarker or RetryLandmarks(self.config)
        self.mode = 'quality'
        self.last_diagnostics = {}
        self.last_preview = None

    def process_face(self, image, face, index, *, detector_points=None):
        config = self.config
        bbox = face['bbox']
        bounds = roi_bounds(bbox, image.shape[1], image.shape[0])
        x,y,w,h = bounds
        roi = image[y:y+h, x:x+w]
        # Preserve original metrics as evidence. Only recoverable mean exposure
        # can be corrected; native blur, dimensions and clipping remain gates.
        original = basic_metrics(roi, config.max_blur_side)
        gamma = exposure_gamma(roi, original, config)
        corrected = cv2.LUT(roi, gamma_lut(gamma)) if gamma != 1 else roi
        exposure = basic_metrics(corrected, config.max_blur_side)
        reasons = hard_reasons(original, bbox, config)
        # Correction may clear only mean-exposure failure. Native clipping and
        # blur remain decisive even when the enhanced image looks sharper.
        for reason, fraction in [('underexposed','dark_fraction'),('overexposed','bright_fraction')]:
            if reason in reasons and gamma != 1 and reason not in hard_reasons(exposure, bbox, config):
                reasons.remove(reason)
        result = {'face_index':index, 'bbox':list(bbox), 'roi_bbox':list(bounds),
                  'detection_confidence':face['confidence'], 'quality':0., 'accepted':False,
                  'rejection_reasons':[], 'metrics':original, 'score_components':None,
                  'pose':None, 'landmarks':None, 'alignment':None, 'aligned_face':None, 'tensor':None}
        self.last_preview = None
        self.last_diagnostics = {'version':RECOVERY_VERSION, 'gamma':gamma,
            'original_metrics':original, 'corrected_exposure_metrics':exposure,
            'landmark_method':'not_attempted', 'alignment_attempted':False,
            'preview_only':False, 'warnings':[], 'scope':'Provisional quality decisions; no identity inference.'}
        # Very small/blurred/clipped faces are not rescued by interpolation.
        # A provided detector landmark set still permits a diagnostic preview.
        points = None
        if detector_points is not None and plausible_landmarks(detector_points, bbox, image.shape):
            points = np.asarray(detector_points, np.float64)
            self.last_diagnostics['landmark_method'] = 'original_frame_detector'
        elif not reasons:
            points = self.landmarker.extract(image, bbox)
            self.last_diagnostics['landmark_method'] = getattr(self.landmarker, 'last_attempt', 'custom')
        if points is None and not reasons:
            reasons.append('landmarks_unavailable')
        pair = None
        if points is not None:
            if not plausible_landmarks(points, bbox, image.shape):
                reasons.append('alignment_unreliable')
            else:
                result['landmarks'] = np.asarray(points).tolist()
                try:
                    self.last_diagnostics['alignment_attempted'] = True
                    # Recovery fits the SAME SVD similarity alignment as Standard,
                    # but attempts it before the final pose/score decision. This
                    # corrects in-plane roll; it does not frontalize yaw or pitch.
                    rgb, tensor, alignment = align_and_normalize(image, points, config)
                    result['alignment'] = alignment
                    if gamma != 1:
                        rgb = cv2.LUT(rgb, gamma_lut(gamma))
                        tensor = np.ascontiguousarray(((rgb.astype(np.float32)-np.asarray(config.tensor_mean,np.float32)) /
                            np.asarray(config.tensor_std,np.float32)).transpose(2,0,1),dtype=np.float32)
                    # Require the eye/nose/mouth area to map to real source
                    # pixels; black border padding must not replace the face.
                    # Nearest-neighbour mask warping keeps coverage binary. At
                    # least 98% of the central facial region must be supported
                    # by original image pixels rather than border padding.
                    mask = cv2.warpAffine(np.full(image.shape[:2],255,np.uint8),
                        np.asarray(alignment['matrix']), (config.output_size,config.output_size), flags=cv2.INTER_NEAREST)
                    s = config.output_size/112
                    central = mask[round(40*s):round(99*s),round(23*s):round(89*s)]
                    if np.mean(central > 0) < .98:
                        raise ValueError('Facial region outside original frame')
                    self.last_preview = rgb
                    pair = (rgb,tensor)
                except (ValueError,cv2.error):
                    reasons.append('alignment_unreliable')
                try:
                    pose = estimate_pose(points,image.shape[1],image.shape[0],config.camera_matrix)
                    result['pose'] = pose
                    if pose['reprojection_error_ratio'] > config.max_pose_error_ratio:
                        reasons.append('pose_unreliable')
                    for axis in ('yaw','pitch','roll'):
                        if abs(pose[axis+'_deg']) > getattr(config,'max_'+axis+'_deg'):
                            reasons.append('pose_'+axis)
                    if abs(pose['yaw_deg']) > 45 or abs(pose['pitch_deg']) > 35:
                        self.last_diagnostics['warnings'].append('Moderate out-of-plane pose retained; no 3D frontalization or hidden-detail recovery.')
                except (ValueError,cv2.error):
                    reasons.append('pose_unreliable')
        score_metrics = dict(original, mean_intensity=exposure['mean_intensity'])
        # Score illumination after eligible gamma, but retain original blur
        # and size. Treat roll as removed by alignment; retain measured yaw
        # and pitch. Wider recovery pose limits are a policy, not restored detail.
        aligned_pose = dict(result['pose'],roll_deg=0.) if result['pose'] else None
        score, components = quality_score(score_metrics,aligned_pose,bbox,config)
        result.update(quality=score,score_components=components)
        if not reasons and score < config.min_quality:
            reasons.append('low_quality_score')
        result['rejection_reasons'] = list(dict.fromkeys(reasons))
        result['accepted'] = not reasons and pair is not None
        # A useful-looking diagnostic preview must never become an accepted
        # downstream artifact when ANY rejection reason remains.
        if not result['accepted']:
            pair = None
        self.last_diagnostics['preview_only'] = self.last_preview is not None and not result['accepted']
        return result,pair,roi
