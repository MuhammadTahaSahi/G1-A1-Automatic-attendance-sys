"""Provisional matching policy; scores are cosine similarities, not probabilities."""
from dataclasses import dataclass, asdict, field
import json
import math
import os


def backend_setting(value=None):
    if value is None:
        value = os.getenv("SG3_BACKEND", "auto")
    if not isinstance(value, str) or value.strip().lower() not in ("auto", "tensorrt", "cuda", "cpu"):
        raise ValueError("SG3_BACKEND must be auto, tensorrt, cuda or cpu")
    return value.strip().lower()


@dataclass(frozen=True)
class RecognitionConfig:
    threshold: float = .65
    margin: float = .08
    batch_size: int = 8
    threads: int = 2
    max_tensor_mb: int = 128
    max_detections: int = 256
    emit_appearance: bool = True
    allow_mock_input: bool = False
    backend: str = field(default_factory=backend_setting)

    def __post_init__(self):
        object.__setattr__(self, "backend", backend_setting(self.backend))
        for name in ('threshold', 'margin'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'Invalid {name}')
        for name, upper in (('batch_size', 64), ('threads', 16), ('max_tensor_mb', 1024),('max_detections',4096)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f'Invalid {name}')
        if type(self.emit_appearance) is not bool or type(self.allow_mock_input) is not bool:
            raise ValueError('Recognition switches must be booleans')

    @classmethod
    def load(cls, path=None):
        if path is None:
            return cls()
        try:
            settings = json.loads(path.read_text(encoding='utf-8'))
            if 'SG3_BACKEND' in os.environ:
                settings['backend'] = backend_setting()
            return cls(**settings)
        except TypeError as error:
            raise ValueError('Unknown or invalid recognition configuration') from error

    def as_dict(self):
        return asdict(self)
