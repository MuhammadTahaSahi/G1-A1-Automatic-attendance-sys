"""Compare fixed source frames and independently chosen review regions.

Review-region hits are illustrative checks, NOT ground-truth box IoU or mAP.
The JSON manifest must choose regions without looking at model predictions.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import cv2
from sg1_face_detection.cli import annotate
from sg1_face_detection.detector import YuNetDetector
from sg1_face_detection.model import DEFAULT_MODEL, DEFAULT_SCRFD_MODEL
from sg1_face_detection.scrfd import ScrfdConfig, ScrfdDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    manifest = json.loads(args.cases.read_text(encoding='utf-8'))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(args.threads)
    config = ScrfdConfig(threads=args.threads)
    detectors = {'yunet': YuNetDetector(), 'scrfd': ScrfdDetector(config=config)}
    records = []
    for entry in manifest['images']:
        directory = output / entry['id']
        directory.mkdir(parents=True, exist_ok=True)
        if 'image_path' in entry:
            image = cv2.imread(entry['image_path'])
        else:
            capture = cv2.VideoCapture(entry['source'])
            capture.set(cv2.CAP_PROP_POS_FRAMES, entry['frame_id'])
            ok, image = capture.read()
            capture.release()
            if not ok:
                raise RuntimeError(f"Cannot decode {entry['id']}")
        if image is None:
            raise RuntimeError(f"Cannot read {entry['id']}")
        cv2.imwrite(str(directory / 'source.png'), image)
        row = {'id': entry['id'], 'source': entry.get('source', entry.get('image_path')),
               'frame_id': entry.get('frame_id', 0), 'probes': entry.get('probes', []), 'detectors': {}}
        overlays = {}
        for name, detector in detectors.items():
            start = time.perf_counter()
            faces = detector.detect(image)
            duration = (time.perf_counter() - start) * 1000
            overlays[name] = annotate(image, faces, name, row['frame_id'])
            cv2.imwrite(str(directory / f'{name}.jpg'), overlays[name])
            results = []
            for probe in row['probes']:
                x, y, width, height = probe['region']
                hits = [face.to_dict() for face in faces
                        if x <= face.bbox[0] + face.bbox[2] / 2 <= x + width
                        and y <= face.bbox[1] + face.bbox[3] / 2 <= y + height]
                results.append({'id': probe['id'], 'passed': bool(hits) == probe['expected_face'], 'hits': hits})
            row['detectors'][name] = {'faces': [face.to_dict() for face in faces],
                                      'inference_ms': duration, 'checks': results}
        height, width = image.shape[:2]
        for probe in row['probes']:
            x, y, w, h = probe['region']
            x0, y0 = max(0, x - 25), max(0, y - 25)
            x1, y1 = min(width, x + w + 25), min(height, y + h + 25)
            panels = []
            for name, canvas in [('source', image), *overlays.items()]:
                panel = canvas[y0:y1, x0:x1].copy()
                cv2.rectangle(panel, (x - x0, y - y0), (x + w - x0, y + h - y0), (200, 40, 210), 1)
                panel = cv2.resize(panel, (240, 240), interpolation=cv2.INTER_NEAREST)
                cv2.putText(panel, name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
                panels.append(panel)
            import numpy as np
            cv2.imwrite(str(directory / f"probe_{probe['id']}.jpg"), np.hstack(panels))
        records.append(row)
    report = {'scope': 'Fixed-frame comparison and hand-selected review regions, not a complete labeled dataset. '
                      'A hit means a box center lies inside a region; region rectangles are not face boundaries. '
                      'No mAP, precision or overall recall is inferred.',
              'model_sha256': {'yunet': hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest(),
                               'scrfd': hashlib.sha256(DEFAULT_SCRFD_MODEL.read_bytes()).hexdigest()},
              'scrfd_config': asdict(config), 'threads_per_backend': args.threads, 'images': records}
    report['review_checks'] = {name: {'passed': sum(check['passed'] for row in records for check in row['detectors'][name]['checks']),
                                    'total': sum(len(row['probes']) for row in records)} for name in detectors}
    (output / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['review_checks'], indent=2))


if __name__ == '__main__':
    main()
