"""Repository-root import bridge for the SG5 package."""
from pathlib import Path as _Path

__path__ = [str(_Path(__file__).resolve().parent / "sg5_attendance")]

from .engine import AttendanceEngine, Policy

__all__ = ["AttendanceEngine", "Policy"]
