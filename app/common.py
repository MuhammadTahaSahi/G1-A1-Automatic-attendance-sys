import json
import os
from pathlib import Path
from sg5_attendance.files import atomic_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'app/data'
PHOTO_ROOT = DATA/'demo_students'
DEMO_VIDEO = DATA/'demo_session.mp4'
TRACKER = ROOT/('build/attendance_tracker.exe' if os.name == 'nt' else 'build/attendance_tracker')


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return default
