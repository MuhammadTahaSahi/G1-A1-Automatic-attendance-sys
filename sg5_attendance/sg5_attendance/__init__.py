"""Independent CPU-only attendance decisions from the SG-4 JSON contract."""
from .engine import AttendanceEngine, Policy

__all__ = ["AttendanceEngine", "Policy"]
