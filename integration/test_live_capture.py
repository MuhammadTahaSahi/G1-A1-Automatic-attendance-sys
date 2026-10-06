"""Real five-stage inference with a simulated live camera; no physical camera."""
import json
import argparse
import time
import uuid
from unittest.mock import patch
from app.common import ROOT,DATA,DEMO_VIDEO,atomic_json,read_json
from app.worker import run


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--detector',choices=('yunet','scrfd'),default='scrfd')
    args=parser.parse_args()
    import cv2
    capture=cv2.VideoCapture(str(DEMO_VIDEO))
    okay,image=capture.read();capture.release()
    assert okay,'Demo video missing'
    class SimulatedCamera:
        def __init__(self):self.reads=0;self.released=False
        def isOpened(self):return True
        def set(self,key,value):return False  # Driver retains actual 640x480.
        def get(self,key):return 100.
        def read(self):
            self.reads+=1
            if self.reads%3==0:time.sleep(.03)
            return True,image.copy()
        def release(self):self.released=True
    simulated=SimulatedCamera()
    workspace=ROOT/'integration/output/classroom_live_validation'/uuid.uuid4().hex
    library=read_json(DATA/'active_library.json')
    config=dict(session_id=workspace.name,label='Simulated live capture',library=library,
        source_type='webcam',camera=0,camera_resolution='1920x1080',source='',max_frames=30,
        database=str(workspace/'attendance.sqlite'),realtime=True,detector=args.detector,
        policy=dict(min_frames=10,min_duration_ms=300,min_confidence=.8))
    atomic_json(workspace/'config.json',config)
    with patch('cv2.VideoCapture',return_value=simulated):
        assert run(config,workspace)==0,read_json(workspace/'status.json')
    status=read_json(workspace/'status.json')
    attendance=read_json(workspace/'attendance.json')
    preview=read_json(workspace/'preview.json')
    rows=[json.loads(line) for path in workspace.glob('observations-*.jsonl') for line in path.read_text(encoding='utf-8').splitlines()]
    assert simulated.released
    assert status['frames']==30 and all(stage['frames']==30 for stage in status['stages'])
    assert status['dropped_capture_frames']>0
    assert (status['source']['width'],status['source']['height'])==(640,480)
    assert [r['frame_id'] for r in rows]==list(range(30))
    assert all(b['timestamp_ms']>a['timestamp_ms'] for a,b in zip(rows,rows[1:]))
    assert attendance['attendance'][0]['present']
    assert preview['tracks'][0]['name']==library['roster']['DEMO001']
    assert preview['tracks'][0]['state']=='present'
    assert status['provenance']['detector']['name']==args.detector
    report=dict(state='pass',detector=args.detector,frames=30,dropped_capture_frames=status['dropped_capture_frames'],
        released=simulated.released,workspace=str(workspace),policy=config['policy'],
        scope='Simulated live capture through real SG1-SG5; physical camera and classroom accuracy remain untested.')
    atomic_json(workspace.parent/'report.json',report)
    print(report)


if __name__=='__main__':main()
