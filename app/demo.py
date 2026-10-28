"""Create a clearly labeled portrait fixture, never a real student enrollment."""
from .common import ROOT, DATA, PHOTO_ROOT, DEMO_VIDEO


def prepare():
    import cv2
    import numpy as np
    student = PHOTO_ROOT/'DEMO001'
    student.mkdir(parents=True, exist_ok=True)
    photo = cv2.imread(str(ROOT/'modules/sg1_face_detection/output/samples/lena.jpg'))
    if photo is None:
        raise RuntimeError('Demo portrait fixture missing; use your own student photo folder')
    scene = np.full((480, 640, 3), 40, np.uint8)
    scene[250:450, 330:530] = cv2.resize(photo, (200, 200))
    if not (student/'portrait.jpg').exists():
        if not cv2.imwrite(str(student/'portrait.jpg'), scene):
            raise RuntimeError('Could not save demo photo')
    if not DEMO_VIDEO.exists():
        writer = cv2.VideoWriter(str(DEMO_VIDEO), cv2.VideoWriter_fourcc(*'mp4v'), 15., (640, 480))
        if not writer.isOpened():
            raise RuntimeError('Cannot generate demo video')
        try:
            for _ in range(180):
                writer.write(scene)
        finally:
            writer.release()
    return PHOTO_ROOT
