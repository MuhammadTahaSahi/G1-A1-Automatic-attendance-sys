"""Controlled ROI video: known good, blurred, dark, bright and small-face cases."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from sg2_face_quality.model import MODULE_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--portrait', type=Path, required=True, help='Existing demo portrait, not enrollment data')
    parser.add_argument('--output-dir', type=Path, default=MODULE_ROOT/'output/controlled')
    args = parser.parse_args()
    image = cv2.imread(str(args.portrait))
    if image is None or image.shape[:2] != (512, 512):
        raise ValueError('This controlled fixture expects the existing 512x512 Lena demo portrait')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    normal = cv2.resize(image, (288, 288))
    motion_kernel = np.zeros((41, 41), np.float32)
    motion_kernel[20] = 1/41
    variants = [('good', normal), ('motion_blur', cv2.filter2D(normal, -1, motion_kernel)),
                ('dark', (normal*.08).astype(np.uint8)), ('bright', np.full_like(normal, 255)),
                ('pixelated', cv2.resize(cv2.resize(normal, (32, 32)), (288, 288), interpolation=cv2.INTER_NEAREST))]
    writer = cv2.VideoWriter(str(output/'quality_cases.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
    if not writer.isOpened():
        raise RuntimeError('Cannot write controlled video')
    cases = []
    for stage, (name, portrait) in enumerate(variants):
        frame = np.full((480, 640, 3), 128, np.uint8)
        frame[96:384, 176:464] = portrait
        for index in range(10):
            writer.write(frame)
            cases.append({'frame_id': stage*10+index, 'case': name, 'expected_accept': name == 'good'})
    writer.release()
    # For blur/exposure tests, upstream mock boxes isolate SG-2's rejection.
    # Small pixels are tested independently with a genuinely small box in unit tests.
    bbox = [176+210*288/512, 96+180*288/512, 145*288/512, 215*288/512]
    (output/'boxes.json').write_text(json.dumps([{'bbox': bbox, 'confidence': .9}])+ '\n')
    (output/'cases.json').write_text(json.dumps({'scope': 'Controlled quality fixture, SG-1 mock boxes; not classroom accuracy/pose ground truth. Motion blur is simulated by a horizontal convolution. Pixelation is not an original-box size test; minimum size has a separate unit test.', 'portrait': str(args.portrait.resolve()), 'cases': cases}, indent=2)+'\n')
    print(output/'quality_cases.mp4')


if __name__ == '__main__':
    main()
