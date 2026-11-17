from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class QualityConfig:
    min_width: int = 32
    min_height: int = 32
    min_blur_variance: float = 80.0
    target_blur_variance: float = 300.0
    max_blur_side: int = 256  # Downsample large ROIs only; 0 replays legacy pixel scale.
    min_mean_intensity: float = 45.0
    max_mean_intensity: float = 210.0
    max_dark_fraction: float = .65
    max_bright_fraction: float = .5
    max_yaw_deg: float = 45.0
    max_pitch_deg: float = 35.0
    max_roll_deg: float = 30.0
    max_pose_error_ratio: float = .12
    min_quality: float = .45
    landmark_score_threshold: float = .6
    min_landmark_box_iou: float = .3
    landmark_context: float = .35
    max_landmark_side: int = 320
    output_size: int = 112
    max_alignment_error_px: float = 12.0
    tensor_mean: tuple = (127.5, 127.5, 127.5)
    tensor_std: tuple = (127.5, 127.5, 127.5)
    camera_matrix: tuple | None = None

    def validate(self):
        for name, value in asdict(self).items():
            if isinstance(value, (float, int)) and (isinstance(value, bool) or not math.isfinite(value)):
                raise ValueError(f'Invalid finite configuration value: {name}')
        for name in ('min_width', 'min_height', 'max_landmark_side', 'output_size'):
            value = getattr(self, name)
            if type(value) is not int or not 16 <= value <= 1024:
                raise ValueError(f'{name} must be an integer in [16,1024]')
        if type(self.max_blur_side) is not int or self.max_blur_side != 0 and not 32 <= self.max_blur_side <= 1024:
            raise ValueError('max_blur_side must be 0 or an integer in [32,1024]')
        if not 0 <= self.min_blur_variance < self.target_blur_variance:
            raise ValueError('Blur target must exceed a nonnegative rejection threshold')
        if not 0 <= self.min_mean_intensity < self.max_mean_intensity <= 255:
            raise ValueError('Invalid illumination band')
        for name in ('max_dark_fraction', 'max_bright_fraction', 'max_pose_error_ratio',
                     'min_quality', 'landmark_score_threshold', 'min_landmark_box_iou'):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in (0,1]')
        for name in ('max_yaw_deg', 'max_pitch_deg', 'max_roll_deg'):
            if not 0 < getattr(self, name) < 90:
                raise ValueError(f'{name} must be in (0,90)')
        if not 0 <= self.landmark_context <= 1 or not 0 < self.max_alignment_error_px <= 32:
            raise ValueError('Invalid landmark context/alignment error limits')
        for name in ('tensor_mean', 'tensor_std'):
            value = getattr(self, name)
            if len(value) != 3 or not all(math.isfinite(v) for v in value):
                raise ValueError(f'{name} must contain three finite RGB values')
        if any(v <= 0 for v in self.tensor_std):
            raise ValueError('Normalization standard deviations must be positive')
        if self.camera_matrix is not None:
            import numpy as np
            matrix = np.asarray(self.camera_matrix, dtype=float)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or not np.allclose(matrix[2], [0, 0, 1]):
                raise ValueError('camera_matrix must be a valid 3x3 pinhole intrinsic matrix')
        return self

    @classmethod
    def load(cls, path: Path | None):
        try:
            return cls(**json.loads(path.read_text(encoding='utf-8'))).validate() if path else cls().validate()
        except TypeError as error:
            raise ValueError(f'Invalid quality configuration: {error}') from error
