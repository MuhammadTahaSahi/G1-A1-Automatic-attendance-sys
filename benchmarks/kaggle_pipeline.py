"""All five real stages on Kaggle's 450 drawn avatars: negative/interface checks.

These avatars have synthetic labels and attendance logs; they cannot establish
human recognition accuracy. Simulated confidence/logs are never used as evidence.
The isolated gallery contains LFW people, not avatars or the user's students.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import zipfile
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.models import Models
from sg3_recognition.gallery import Gallery
from sg3_recognition.model import default_profile
from sg5_attendance import AttendanceEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',default='kaggle_avatars')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    output = ROOT/'benchmarks/output'/args.tag
    output.mkdir(parents=True,exist_ok=True)
    database = ROOT/'benchmarks/output/lfw/heldout-3ref.sqlite'
    gallery = Gallery.load(database,default_profile())
    report = dict(scope=__doc__,results=[])
    with zipfile.ZipFile(ROOT/'benchmarks/data/kaggle_attendance.zip') as archive:
        names = sorted(n for n in archive.namelist() if '/images/' in n and n.endswith('.jpg'))
        assert len(names)==450
        for detector in ('yunet','yunet_classroom'):
            directory = output/detector
            models = Models(directory/'leases',database,detector=detector)
            engine = AttendanceEngine(directory/'attendance.sqlite',{name:name for name in gallery.ids},gallery_digest=gallery.digest)
            tracker = subprocess.Popen([str(ROOT/'build/attendance_tracker.exe'),'replay','--config',str(ROOT/'modules/sg4_tracking/config/default.json')],
                                       stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
                                       creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
            counts = Counter(); timings = []; records = []
            try:
                for index,name in enumerate(names):
                    image = cv2.imdecode(np.frombuffer(archive.read(name),np.uint8),cv2.IMREAD_COLOR)
                    a,b = models.detect_and_filter(image,index,round(index*1000/30),'kaggle-avatar-control')
                    c,audit = models.recognition.process(b)
                    assert len(a['faces'])==len(b['faces'])==len(c['detections'])
                    assert all(f['student_id'] in (None,'UNKNOWN') for f in c['detections']),('Avatar falsely identified',name)
                    tracker.stdin.write(json.dumps(c)+'\n'); tracker.stdin.flush()
                    line = tracker.stdout.readline()
                    if not line:
                        raise RuntimeError(tracker.stderr.read())
                    d = json.loads(line)
                    assert all(d[k]==a[k] for k in ('stream_id','frame_id','timestamp_ms'))
                    engine.ingest(d)
                    counts.update(sg1_frames=1,sg2_frames=1,sg3_frames=1,sg4_frames=1,sg5_frames=1,
                                  detected=len(a['faces']),accepted=sum(f['accepted'] for f in b['faces']),
                                  known=sum(f['status']=='known' for f in audit['faces']))
                    timings.append(a['inference_ms'])
                    records.append(dict(file=name,detections=len(a['faces']),accepted=sum(f['accepted'] for f in b['faces'])))
                    if (index+1)%150==0:
                        print(f'{detector}: {index+1}/450 through SG1..SG5',flush=True)
                engine.finalize('completed')
                assert not any(student['present'] for student in engine.students.values())
                result = dict(detector=detector,config=models.detector_config,gallery_digest=gallery.digest,
                              counts=dict(counts),present=0,sg1_median_ms=float(np.median(timings)),records=records)
                report['results'].append(result)
                (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            finally:
                tracker.stdin.close()
                try:
                    tracker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    tracker.kill(); tracker.wait()
                engine.close(); models.close()
    print(json.dumps(dict(state='pass',frames=900,results=[{k:v for k,v in r.items() if k!='records'} for r in report['results']]),indent=2))


if __name__=='__main__':
    main()
