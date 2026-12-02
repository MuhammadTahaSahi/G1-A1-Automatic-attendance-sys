"""Repository-root import bridge for the SG2 package."""
from pathlib import Path as _Path

__path__ = [str(_Path(__file__).resolve().parent / "sg2_face_quality")]
