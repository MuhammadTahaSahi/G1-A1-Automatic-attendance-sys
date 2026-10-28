import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import zmq
from sg5_attendance.mock import frame,track
from sg5_attendance.engine import read_session


class TransportTests(unittest.TestCase):
    def test_pull_consumer_matches_native_sg4_push_binding(self):
        root=Path(__file__).resolve().parents[2]
        tracker=root/'build'/('attendance_tracker.exe' if sys.platform == 'win32' else 'attendance_tracker')
        if not tracker.exists():self.skipTest('Native SG4 binary unavailable')
        context=zmq.Context()
        # Reserve loopback ports, then let SG4 bind its own input/output sockets.
        probe=context.socket(zmq.PUSH)
        a=probe.bind_to_random_port('tcp://127.0.0.1');probe.unbind(f'tcp://127.0.0.1:{a}')
        b=probe.bind_to_random_port('tcp://127.0.0.1');probe.close()
        producer=context.socket(zmq.PUSH)
        producer.setsockopt(zmq.LINGER,0);producer.setsockopt(zmq.SNDTIMEO,5000)
        producer.connect(f'tcp://127.0.0.1:{a}')
        native=consumer=None
        try:
            with tempfile.TemporaryDirectory() as directory:
                directory=Path(directory);database=directory/'db.sqlite';sid='ipc-native'
                roster=directory/'roster.json';roster.write_text(json.dumps({'A':'A'}))
                consumer=subprocess.Popen([sys.executable,'-m','sg5_attendance','serve','--database',str(database),
                    '--roster',str(roster),'--session-id',sid,'--input-pattern','pull','--endpoint',f'tcp://127.0.0.1:{b}',
                    '--max-frames','80','--idle-timeout','10'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                native=subprocess.Popen([str(tracker),'ipc','--input-pattern','pull','--output-pattern','push',
                    '--input-endpoint',f'tcp://127.0.0.1:{a}','--output-endpoint',f'tcp://127.0.0.1:{b}'],
                    stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
                for i in range(80):
                    message=dict(schema_version=1,stream_id='ipc',frame_id=i,timestamp_ms=i*100,
                        detections=[dict(bbox=dict(x=20,y=50,width=60,height=80),quality=.9,student_id='A',similarity=.95)])
                    producer.send_json(message)
                stdout,stderr=consumer.communicate(timeout=20)
                self.assertEqual(consumer.returncode,0,stderr)
                snapshot=read_session(database,sid)
                self.assertEqual(snapshot['diagnostics']['processed_frames'],80)
                self.assertTrue(snapshot['attendance'][0]['present'])
                self.assertEqual(snapshot['attendance'][0]['qualifying_frames'],76)
                native.terminate();native.communicate(timeout=5)
        finally:
            for process in (consumer,native):
                if process and process.poll() is None:
                    process.kill();process.communicate()
            producer.close();context.term()

    def test_pub_sub_ingests_mock_and_finalizes(self):
        context=zmq.Context();publisher=context.socket(zmq.PUB)
        port=publisher.bind_to_random_port('tcp://127.0.0.1')
        publisher.setsockopt(zmq.LINGER,0)
        process=None
        try:
            with tempfile.TemporaryDirectory() as directory:
                directory=Path(directory);database=directory/'db.sqlite'
                roster=directory/'roster.json';roster.write_text(json.dumps({'A':'A'}))
                process=subprocess.Popen([sys.executable,'-m','sg5_attendance','serve','--database',str(database),
                    '--roster',str(roster),'--session-id','pubsub','--endpoint',f'tcp://127.0.0.1:{port}',
                    '--max-frames','80','--idle-timeout','10'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                time.sleep(1.)
                for i in range(80):
                    publisher.send_json(frame(i,[track(1,'A',i+1,i*100)]))
                    time.sleep(.003)
                _,stderr=process.communicate(timeout=20)
                self.assertEqual(process.returncode,0,stderr)
                snapshot=read_session(database,'pubsub')
                self.assertEqual(snapshot['diagnostics']['processed_frames'],80)
                self.assertTrue(snapshot['attendance'][0]['present'])
        finally:
            if process and process.poll() is None:process.kill();process.communicate()
            publisher.close();context.term()
