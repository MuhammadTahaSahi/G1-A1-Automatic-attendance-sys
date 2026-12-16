"""Re-enroll the active student photo folder with ArcFace R50 and make it the app's gallery.

Run from the repository root with the app stopped:
    .venv\\Scripts\\python.exe integration\\activate_r50_gallery.py

The old MobileFaceNet library record is kept as active_library.mobilefacenet.json,
so it can be restored by copying it back over active_library.json.
"""
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for module in ('sg1_face_detection', 'sg2_face_quality', 'sg3_face_recognition', 'sg5_attendance'):
    for parent in (ROOT, ROOT / 'modules'):  # root layout; older checkouts used modules/
        if (parent / module).is_dir():
            sys.path.insert(0, str(parent / module))

from app.common import atomic_json  # noqa: E402
from app.enrollment import import_folder  # noqa: E402

DATA = ROOT / 'app' / 'data'


def main():
    active = DATA / 'active_library.json'
    current = json.loads(active.read_text(encoding='utf-8')) if active.exists() else {}
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(current.get('source_folder') or DATA / 'student_photos')
    print('Enrolling', folder, 'with ArcFace R50 ...', flush=True)
    workspace = DATA / 'galleries' / f"r50_{datetime.now():%Y%m%d_%H%M%S}"
    library = import_folder(folder, workspace, detector='scrfd')
    if current and current.get('recognizer', 'mobilefacenet_w600k') != library['recognizer']:
        shutil.copyfile(active, DATA / 'active_library.mobilefacenet.json')
    atomic_json(active, library)
    settings_path = DATA / 'settings.json'
    if settings_path.exists():
        settings = json.loads(settings_path.read_text(encoding='utf-8'))
        settings.update(photo_folder=str(Path(folder).resolve()), detector='scrfd')
        atomic_json(settings_path, settings)
    print(f"Active gallery: {library['students']} students, {library['accepted_photos']} photos, recognizer {library['recognizer']}")
    print('Gallery folder:', workspace)
    print('Start the app again (Start Attendance App.cmd) to use it.')


if __name__ == '__main__':
    main()
