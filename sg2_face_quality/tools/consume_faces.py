"""Example SG-3 input consumer, not a recognition implementation."""
import argparse
from pathlib import Path
import cv2
import zmq
from sg2_face_quality.protocol import validate_output
from sg2_face_quality.storage import FrameUnavailable, load_artifact, shared_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', default='tcp://127.0.0.1:5502')
    parser.add_argument('--pattern', choices=('sub', 'pull'), default='sub')
    parser.add_argument('--artifact-root', type=Path, default=shared_root('attendance_sg2_faces'))
    parser.add_argument('--max-frames', type=int, default=30)
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    with zmq.Context() as context:
        with context.socket(zmq.SUB if args.pattern == 'sub' else zmq.PULL) as receiver:
            receiver.setsockopt(zmq.LINGER, 0)
            receiver.setsockopt(zmq.RCVTIMEO, 30000)
            if args.pattern == 'sub':
                receiver.setsockopt_string(zmq.SUBSCRIBE, '')
            receiver.connect(args.endpoint)
            for _ in range(args.max_frames):
                message = receiver.recv_json()
                validate_output(message)
                for face in message['faces']:
                    if not face['accepted']:
                        print(message['frame_id'], face['face_index'], 'REJECT', face['rejection_reasons'])
                        continue
                    try:
                        tensor = load_artifact(face['tensor'], args.artifact_root)
                        rgb = load_artifact(face['aligned_face'], args.artifact_root) if args.show else None
                    except FrameUnavailable as error:
                        print('Discard expired/missing face:', error)
                        continue
                    print(message['frame_id'], face['face_index'], 'ACCEPT', face['quality'], tensor.shape,
                          'MOCK' if message['processor']['mode'] == 'mock' else 'REAL')
                    # SG-3 owns recognition; carry face_index, bbox and quality forward.
                    if args.show:
                        cv2.imshow('SG-2 aligned face; Q exits', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                        if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                            return
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
