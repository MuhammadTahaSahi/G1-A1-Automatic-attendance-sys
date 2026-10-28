import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import zmq
from sg3_recognition.model import DEFAULT_MODEL
from sg3_recognition.protocol import validate_output


def free_endpoint():
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));return f'tcp://127.0.0.1:{s.getsockname()[1]}'


class IpcTests(unittest.TestCase):
    def test_standalone_mock_has_known_unknown_skipped_no_model_needed(self):
        endpoint=free_endpoint()
        with tempfile.TemporaryDirectory() as directory,zmq.Context() as context:
            with context.socket(zmq.SUB) as consumer:
                consumer.setsockopt(zmq.LINGER,0);consumer.setsockopt(zmq.SUBSCRIBE,b'');consumer.connect(endpoint)
                process=subprocess.Popen([sys.executable,'-m','sg3_recognition','mock','--publish','--output-endpoint',endpoint,'--warmup','1','--realtime','--max-frames','3','--profile',str(Path(directory)/'profile.json')],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
                try:
                    received=[]
                    for i in range(3):
                        self.assertTrue(consumer.poll(10000),'Mock publication timed out')
                        message=consumer.recv_json();validate_output(message);received.append(message)
                        self.assertEqual(message['frame_id'],i)
                        self.assertEqual([d['student_id'] for d in message['detections']],['DEMO-001','UNKNOWN',None])
                    _,stderr=process.communicate(timeout=10)
                    self.assertEqual(process.returncode,0,stderr)
                    profile=json.loads((Path(directory)/'profile.json').read_text())
                    self.assertEqual(profile['counts']['known'],3);self.assertEqual(profile['mode'],'mock')
                finally:
                    if process.poll() is None: process.kill();process.communicate()

    def test_import_does_not_import_adjacent_modules(self):
        code="import sg3_recognition.pipeline,sys;assert not any(n.startswith(('sg1_face_detection','sg2_face_quality','tracking')) for n in sys.modules)"
        result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_mock_push_interoperates_with_cpp_tracker(self):
        workspace=Path(__file__).resolve().parents[3]
        binary=workspace/'build'/('attendance_tracker.exe' if sys.platform=='win32' else 'attendance_tracker')
        if not binary.is_file(): self.skipTest('Build SG-4 for this optional C++ integration test')
        first,second=free_endpoint(),free_endpoint()
        with tempfile.TemporaryDirectory() as directory,zmq.Context() as context:
            with context.socket(zmq.PULL) as consumer:
                consumer.setsockopt(zmq.LINGER,0);consumer.connect(second)
                tracker=subprocess.Popen([str(binary),'ipc','--input-pattern','pull','--input-endpoint',first,'--output-pattern','push','--output-endpoint',second,'--max-frames','10'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
                producer=subprocess.Popen([sys.executable,'-m','sg3_recognition','mock','--publish','--output-pattern','push','--output-endpoint',first,'--max-frames','10'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
                try:
                    results=[]
                    for i in range(10):
                        self.assertTrue(consumer.poll(10000),'SG-3 -> C++ SG-4 timed out')
                        result=consumer.recv_json();self.assertEqual(result['frame_id'],i);results.append(result)
                    _,err=producer.communicate(timeout=10);self.assertEqual(producer.returncode,0,err)
                    _,err=tracker.communicate(timeout=10);self.assertEqual(tracker.returncode,0,err)
                    confirmed={t['student_id'] for t in results[-1]['tracks'] if t['identity_state']=='confirmed'}
                    self.assertEqual(confirmed,{'DEMO-001'})
                    self.assertTrue(all(t['student_id'] is None for t in results[-1]['tracks'] if t['bbox']['x']>100))
                finally:
                    for process in (producer,tracker):
                        if process.poll() is None:process.kill();process.communicate()


if __name__=='__main__': unittest.main()
