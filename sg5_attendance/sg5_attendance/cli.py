import argparse
import json
from pathlib import Path
import sys
import time
from .engine import AttendanceEngine, Policy, csv_text, read_session
from .protocol import MAX_MESSAGE, parse
from .files import atomic_json


def parser():
    result = argparse.ArgumentParser(description='SG5 CPU-only attendance fusion')
    commands = result.add_subparsers(dest='command', required=True)
    for name in ('process', 'serve', 'mock'):
        child = commands.add_parser(name)
        child.add_argument('--database', type=Path, required=True)
        child.add_argument('--roster', type=Path)
        child.add_argument('--session-id')
        child.add_argument('--resume', action='store_true')
        child.add_argument('--label', default='Attendance session')
        child.add_argument('--policy', type=Path)
        child.add_argument('--export', type=Path)
        child.add_argument('--status', type=Path)
        child.add_argument('--max-frames', type=int, default=0)
        if name == 'process':
            child.add_argument('--input', type=Path, required=True)
        if name == 'serve':
            child.add_argument('--endpoint', default='tcp://127.0.0.1:5556')
            child.add_argument('--input-pattern', choices=('sub', 'pull'), default='sub')
            child.add_argument('--idle-timeout', type=float, default=30.)
            child.add_argument('--stop-file', type=Path)
    export = commands.add_parser('export')
    export.add_argument('--database', type=Path, required=True)
    export.add_argument('--session-id', required=True)
    export.add_argument('--output', type=Path, required=True)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    engine = context = socket = None
    state, code = 'completed', 0
    try:
        if args.command == 'export':
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(csv_text(read_session(args.database, args.session_id)), encoding='utf-8-sig', newline='')
            return 0
        if args.max_frames < 0:
            raise ValueError('max-frames cannot be negative')
        students = json.loads(args.roster.read_text(encoding='utf-8-sig')) if args.roster else None
        if args.command == 'mock':
            from .mock import ROSTER, scenarios
            students = students or ROSTER
            source = scenarios()
        elif args.command == 'process':
            def messages():
                with args.input.open('rb') as file:
                    while line := file.readline(MAX_MESSAGE+1):
                        if line.strip():
                            yield parse(line)
            source = messages()
        else:
            import math
            import zmq
            if not math.isfinite(args.idle_timeout) or args.idle_timeout < 0:
                raise ValueError('Invalid idle timeout')
            context = zmq.Context()
            socket = context.socket(zmq.SUB if args.input_pattern == 'sub' else zmq.PULL)
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.RCVHWM, 16)
            socket.setsockopt(zmq.MAXMSGSIZE, MAX_MESSAGE)
            if args.input_pattern == 'sub':
                socket.setsockopt(zmq.SUBSCRIBE, b'')
            socket.connect(args.endpoint)  # SG4 binds its PUB/PUSH output.
            def messages():
                idle = time.monotonic()
                while True:
                    if args.stop_file and args.stop_file.exists():
                        return
                    if socket.poll(100):
                        idle = time.monotonic()
                        yield parse(socket.recv())
                    elif args.idle_timeout and time.monotonic()-idle > args.idle_timeout:
                        raise RuntimeError('SG4 input timed out; session is incomplete')
            source = messages()
        policy = Policy(**json.loads(args.policy.read_text(encoding='utf-8'))) if args.policy else None
        engine = AttendanceEngine(args.database, students, policy=policy, session_id=args.session_id,
                                  label=args.label, resume=args.resume)
        last_status = 0.
        for message in source:
            engine.ingest(message)
            if args.status and time.monotonic()-last_status >= .25:
                atomic_json(args.status, engine.snapshot())
                last_status = time.monotonic()
            if args.max_frames and engine.checkpoint['processed_frames'] >= args.max_frames:
                break
        if args.command == 'serve' and args.stop_file and args.stop_file.exists():
            state = 'stopped'
    except KeyboardInterrupt:
        state, code = 'stopped', 130
    except Exception as error:
        print('SG5 error: '+str(error), file=sys.stderr)
        state, code = 'interrupted', 1
    finally:
        if engine:
            engine.finalize(state)
            snapshot = engine.snapshot()
            if args.status:
                atomic_json(args.status, snapshot)
            if args.export:
                args.export.parent.mkdir(parents=True, exist_ok=True)
                args.export.write_text(csv_text(snapshot), encoding='utf-8-sig', newline='')
            print(json.dumps(dict(session_id=engine.session_id, state=state,
                                  frames=engine.checkpoint['processed_frames'],
                                  present=sum(row['present'] for row in snapshot['attendance']))))
            engine.close()
        if socket is not None:
            socket.close()
        if context is not None:
            context.term()
    return code
