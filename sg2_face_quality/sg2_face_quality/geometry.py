"""CPU OpenCV/NumPy geometry; fixed five-point template, no student identities."""
import math
import cv2
import numpy as np

TEMPLATE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                         [41.5493, 92.3655], [70.7299, 92.2041]], np.float64)
# Image-left eye, image-right eye, nose, image-left mouth, image-right mouth.
# Generic face geometry in arbitrary units. Nose is closer to the camera.
POSE_POINTS = np.array([[-30, -35, 20], [30, -35, 20], [0, 0, 0],
                        [-25, 35, 15], [25, 35, 15]], np.float64)


def roi_bounds(bbox, width, height):
    if len(bbox) != 4 or not all(math.isfinite(v) for v in bbox):
        raise ValueError('ROI coordinates must be four finite values')
    x, y, w, h = bbox
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width + 1e-5 or y + h > height + 1e-5:
        raise ValueError('Face box outside source frame')
    x0, y0 = max(0, math.floor(x)), max(0, math.floor(y))
    x1, y1 = min(width, math.ceil(x + w)), min(height, math.ceil(y + h))
    if x1 <= x0 or y1 <= y0:
        raise ValueError('Empty face ROI')
    return x0, y0, x1 - x0, y1 - y0


def box_iou(first, second):
    x, y, w, h = first
    a, b, c, d = second
    intersection = max(0, min(x+w, a+c)-max(x, a)) * max(0, min(y+h, b+d)-max(y, b))
    union = w*h+c*d-intersection
    return intersection/union if union > 0 else 0


def estimate_pose(points, width, height, camera_matrix=None):
    points = np.asarray(points, np.float64)
    if points.shape != (5, 2) or not np.isfinite(points).all() or np.linalg.norm(points[1]-points[0]) < 3:
        raise ValueError('Invalid facial landmarks')
    focal = max(width, height)
    matrix = np.array([[focal, 0, width/2], [0, focal, height/2], [0, 0, 1]], np.float64) if camera_matrix is None else np.asarray(camera_matrix, np.float64)
    ok, rvec, tvec = cv2.solvePnP(POSE_POINTS, points, matrix, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
        raise ValueError('Pose estimation failed')
    rotation = cv2.Rodrigues(rvec)[0]
    depths = (POSE_POINTS @ rotation.T + tvec.reshape(1, 3))[:, 2]
    if np.any(depths <= 0) or rotation[2, 2] <= 0:
        raise ValueError('Ambiguous or backward-facing pose')
    projected = cv2.projectPoints(POSE_POINTS, rvec, tvec, matrix, None)[0].reshape(-1, 2)
    error = float(np.sqrt(np.mean(np.sum((projected-points)**2, axis=1))))
    angles = np.rad2deg([np.arctan2(rotation[2, 1], rotation[2, 2]),
                        np.arctan2(-rotation[2, 0], np.hypot(rotation[0, 0], rotation[1, 0])),
                        np.arctan2(rotation[1, 0], rotation[0, 0])])
    return {'pitch_deg': float(angles[0]), 'yaw_deg': float(angles[1]), 'roll_deg': float(angles[2]),
            'reprojection_error_ratio': error / float(np.linalg.norm(points[1]-points[0])),
            'intrinsics_source': 'configured' if camera_matrix is not None else 'assumed',
            'method': 'generic_5point_sqpnp'}


def similarity_transform(points, size=112):
    source = np.asarray(points, np.float64)
    target = TEMPLATE_112 * (size / 112)
    if source.shape != (5, 2) or not np.isfinite(source).all():
        raise ValueError('Invalid alignment landmarks')
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    x, y = source-source_mean, target-target_mean
    variance = float(np.sum(x*x)/len(x))
    if variance < 1e-6:
        raise ValueError('Degenerate alignment landmarks')
    u, singular, vt = np.linalg.svd(x.T @ y / len(x))
    correction = np.diag([1., np.sign(np.linalg.det(vt.T @ u.T))])
    rotation = vt.T @ correction @ u.T
    scale = float(np.sum(singular * np.diag(correction))/variance)
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError('Invalid alignment scale')
    affine = np.column_stack((scale*rotation, target_mean-scale*rotation@source_mean))
    fitted = source @ affine[:, :2].T + affine[:, 2]
    error = float(np.sqrt(np.mean(np.sum((fitted-target)**2, axis=1))))
    return affine, error


def align_and_normalize(image, points, config):
    affine, error = similarity_transform(points, config.output_size)
    if error > config.max_alignment_error_px * config.output_size / 112:
        raise ValueError('Alignment landmark residual too large')
    aligned_bgr = cv2.warpAffine(image, affine, (config.output_size, config.output_size),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
    tensor = ((rgb.astype(np.float32)-np.asarray(config.tensor_mean, np.float32)) /
              np.asarray(config.tensor_std, np.float32)).transpose(2, 0, 1)
    tensor = np.ascontiguousarray(tensor, dtype=np.float32)
    return rgb, tensor, {'matrix': affine.tolist(), 'rms_error_px': error, 'template': 'arcface_5point_scaled112'}
