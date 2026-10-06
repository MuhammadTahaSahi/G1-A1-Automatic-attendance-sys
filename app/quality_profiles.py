"""Session quality profiles; enrollment and standalone SG2 keep their defaults."""
from dataclasses import asdict, replace
from sg2_face_quality.config import QualityConfig

DEFAULT_QUALITY_PROFILE = 'standard'


def quality_config(profile=DEFAULT_QUALITY_PROFILE):
    if not isinstance(profile, str) or profile not in ('standard', 'camera_tolerant'):
        raise ValueError('Choose Standard or Camera tolerant face quality')
    config = QualityConfig()
    if profile == 'camera_tolerant':
        config = replace(config, min_blur_variance=30.)
    return asdict(config.validate())


def resolve_quality(config):
    """Reproduce a frozen session configuration, including pre-profile sessions."""
    profile = config.get('quality_profile', DEFAULT_QUALITY_PROFILE)
    defaults = quality_config(profile)
    return QualityConfig(**config.get('quality_config', defaults)).validate()
