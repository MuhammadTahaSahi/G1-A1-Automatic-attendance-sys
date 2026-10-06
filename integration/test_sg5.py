"""Repeatable five-stage real-model tests with labeled demo and negative controls."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import tracemalloc
import uuid
from app.common import ROOT, DATA, PHOTO_ROOT, DEMO_VIDEO, atomic_json, read_json
from app.demo import prepare
from app.enrollment import import_folder
from app.worker import run
from sg5_attendance import AttendanceEngine
from sg5_attendance.mock import frame, track


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'integration/output/sg5_validation')
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    prepare()
    library=import_folder(PHOTO_ROOT,output/('gallery-'+uuid.uuid4().hex))
    import cv2
    import numpy as np
    capture=cv2.VideoCapture(str(DEMO_VIDEO));okay,image=capture.read();capture.release()
    if not okay:raise RuntimeError('Demo fixture missing')
    def video(name,images):
        path=output/(name+'.mp4')
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),15.,(640,480))
        if not writer.isOpened():raise RuntimeError('Video writer unavailable')
        try:
            for item in images:writer.write(item)
        finally:writer.release()
        return path
    quick=video('brief_observation',[image]*40)
    empty=video('empty_room',[np.full_like(image,40)]*30)
    cases=[('solid',DEMO_VIDEO,180,True),('quick',quick,40,False),('empty',empty,30,False)]
    street=Path(r'C:\Users\hamza\Downloads\ClassTestVideo\17422380-hd_1920_1080_60fps.mp4')
    if street.is_file():cases.append(('street_unknown',street,60,False))
    results=[]
    for name,source,count,expected in cases:
        sid=name+'-'+uuid.uuid4().hex
        workspace=output/sid
        config=dict(session_id=sid,label='SG5 validation '+name,library=library,source_type='video',source=str(source),
                    database=str(output/'attendance.sqlite'),max_frames=count,realtime=False,
                    policy=dict(min_frames=60,min_duration_ms=3000,min_confidence=.8,max_gap_ms=1000,track_ttl_ms=5000,max_active_tracks=512))
        atomic_json(workspace/'config.json',config)
        assert run(config,workspace)==0,(name,read_json(workspace/'status.json'))
        status=read_json(workspace/'status.json');attendance=read_json(workspace/'attendance.json')
        assert status['frames']==count
        assert all(s['frames']==count for s in status['stages'])
        assert len(attendance['attendance'])==1
        assert attendance['attendance'][0]['present']==expected,(name,attendance)
        if name=='solid':
            assert status['stages'][0]['detections']==count
            assert status['stages'][1]['accepted']==count
            assert status['stages'][2]['known']==count
            assert attendance['attendance'][0]['qualifying_frames']==count-4
        elif name=='street_unknown':
            assert status['stages'][2]['known']==0
            assert attendance['attendance'][0]['qualifying_frames']==0
        results.append(dict(case=name,state=status['state'],stages=status['stages'],
                            attendance=attendance['attendance'],mean_stage_ms=status['mean_stage_ms'],
                            provenance=status['provenance'],workspace=str(workspace)))
    # Recycle unknown geometry indefinitely. Only a bounded active window survives.
    engine=AttendanceEngine(output/('soak-'+uuid.uuid4().hex+'.sqlite'),{'A':'Unseen'})
    times=[];tracemalloc.start();before=tracemalloc.get_traced_memory()[0]
    for i in range(10000):
        start=time.perf_counter()
        engine.ingest(frame(i,[track(i+1,None,1,i*100,first=i*100)]))
        times.append((time.perf_counter()-start)*1000)
    after,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    active=len(engine.checkpoint['active']);segments=engine.db.execute('SELECT COUNT(*) FROM track_evidence').fetchone()[0]
    assert active<=51 and segments==0
    engine.finalize();engine.close()
    report=dict(state='pass',cases=results,soak=dict(frames=10000,active_tracks=active,persisted_unknown_segments=segments,
        traced_heap_growth_bytes=after-before,traced_heap_peak_bytes=peak,mean_ms=statistics.mean(times),
        p95_ms=sorted(times)[round(len(times)*.95)-1]),
        scope='Repeated portrait and negative controls prove integration and temporal rules, not classroom accuracy or Jetson performance.')
    atomic_json(output/'report.json',report)
    print(json.dumps(dict(state='pass',cases=len(results),soak_frames=10000,report=str(output/'report.json'))))


if __name__=='__main__':main()
