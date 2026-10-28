"""Independent SG4-contract mock publisher; no upstream modules required."""
import argparse
import json
from pathlib import Path
import time
from sg5_attendance.mock import scenarios


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--publish',action='store_true')
    parser.add_argument('--endpoint',default='tcp://127.0.0.1:5556')
    parser.add_argument('--pattern',choices=('pub','push'),default='pub')
    parser.add_argument('--fps',type=float,default=10.)
    args=parser.parse_args()
    if args.fps < 0:parser.error('fps must be nonnegative; 0 means unpaced')
    context=socket=output=None
    try:
        if args.publish:
            import zmq
            context=zmq.Context()
            socket=context.socket(zmq.PUB if args.pattern=='pub' else zmq.PUSH)
            socket.setsockopt(zmq.LINGER,5000)
            socket.setsockopt(zmq.SNDHWM,16)
            socket.setsockopt(zmq.SNDTIMEO,5000)
            socket.bind(args.endpoint)
            if args.pattern=='pub':time.sleep(1)
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            output=args.output.open('w',encoding='utf-8')
        for message in scenarios():
            data=json.dumps(message,allow_nan=False,separators=(',',':'))
            if output:output.write(data+'\n')
            if socket is not None:socket.send_string(data)
            if output is None and socket is None:print(data)
            if socket is not None and args.fps:time.sleep(1/args.fps)
    finally:
        if output:output.close()
        if socket is not None:socket.close()
        if context is not None:context.term()


if __name__=='__main__':main()
