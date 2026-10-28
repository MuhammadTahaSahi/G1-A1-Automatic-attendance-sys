"""Crop/display raw SG-1 ROIs from an unexpired or archived detection log."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
from sg2_face_quality.geometry import roi_bounds
from sg2_face_quality.protocol import validate_input
from sg2_face_quality.storage import FrameUnavailable, load_original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', type=Path, required=True)
    parser.add_argument('--frame-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-frames', type=int, default=10)
    parser.add_argument('--max-faces', type=int, default=16)
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    if args.max_frames < 1 or args.max_faces < 1:
        parser.error('Use bounded positive frame/face counts')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with args.input_jsonl.open(encoding='utf-8') as file:
        for index, line in enumerate(file):
            if index >= args.max_frames:
                break
            message = json.loads(line)
            validate_input(message)
            try:
                image = load_original(message['frame'], args.frame_root)
            except FrameUnavailable as error:
                print(f"Skip frame {message['frame_id']}: {error}")
                continue
            stream = hashlib.sha256(message['stream_id'].encode()).hexdigest()[:8]
            for face_index, face in enumerate(message['faces'][:args.max_faces]):
                x, y, w, h = roi_bounds(face['bbox'], image.shape[1], image.shape[0])
                roi = image[y:y+h, x:x+w]
                path = (args.output_dir/f"{stream}_{message['frame_id']:06d}_face{face_index:03d}_roi.png").resolve()
                if not cv2.imwrite(str(path), roi):
                    raise RuntimeError('Cannot write ROI preview')
                records.append({'frame_id': message['frame_id'], 'face_index': face_index, 'bbox': face['bbox'],
                                'roi_bbox': [x, y, w, h], 'path': str(path)})
                if args.show:
                    cv2.imshow('Raw SG-1 ROI; any key advances, Q exits', roi)
                    if cv2.waitKey(0) & 0xff in (ord('q'), 27):
                        cv2.destroyAllWindows()
                        return
    (args.output_dir/'crops.json').write_text(json.dumps(records, indent=2)+'\n', encoding='utf-8')
    cv2.destroyAllWindows()
    print(f'Saved {len(records)} raw crops')


if __name__ == '__main__':
    main()
