"""Real SG1-SG5 profile switching using an isolated public-photo demo gallery."""
import json
from pathlib import Path
import shutil
import uuid
from app.common import ROOT,DEMO_VIDEO,atomic_json,read_json
from app.enrollment import import_folder
from app.trackers import tracker_config
from app.worker import run


def main():
    import cv2
    import numpy as np
    output=ROOT/'integration/output/sg4_2026_10_06/pipeline'/uuid.uuid4().hex
    photos=output/'photos/DEMO001';photos.mkdir(parents=True)
    shutil.copy2(ROOT/'modules/sg1_face_detection/output/samples/lena.jpg',photos/'front.jpg')
    library=import_folder(photos.parent,output/'gallery',detector='yunet')
    library['roster']['DEMO001']='Demo student'
    atomic_json(output/'library.json',library)
    capture=cv2.VideoCapture(str(DEMO_VIDEO));okay,image=capture.read();capture.release();assert okay
    empty=output/'empty.mp4'
    writer=cv2.VideoWriter(str(empty),cv2.VideoWriter_fourcc(*'mp4v'),15.,(image.shape[1],image.shape[0]));assert writer.isOpened()
    for _ in range(30):writer.write(np.full_like(image,40))
    writer.release()
    street=Path(r'C:\Users\hamza\Downloads\ClassTestVideo')
    cases=[('legacy_demo','legacy',DEMO_VIDEO,180,True),
           ('observation_demo','observation',DEMO_VIDEO,180,True),
           ('brief','observation',DEMO_VIDEO,40,False),
           ('empty','observation',empty,30,False),
           ('street_1','observation',street/'17418628-hd_1920_1080_60fps - Trim.mp4',60,False),
           ('street_2','observation',street/'17422380-hd_1920_1080_60fps.mp4',60,False),
           ('old_config_compatibility',None,DEMO_VIDEO,30,False)]
    results=[]
    for name,profile,source,count,present in cases:
        workspace=output/name
        config=dict(session_id=name+'-'+uuid.uuid4().hex,label=name,library=library,detector='yunet',
            source_type='video',source=str(source),database=str(workspace/'attendance.sqlite'),
            max_frames=count,realtime=False,policy=dict(min_frames=60,min_duration_ms=3000,min_confidence=.8))
        if profile:config.update(tracker=profile,tracker_config=tracker_config(profile))
        atomic_json(workspace/'config.json',config)
        assert source.is_file(),source
        assert run(config,workspace)==0,read_json(workspace/'status.json')
        status=read_json(workspace/'status.json');attendance=read_json(workspace/'attendance.json')
        assert status['state']=='completed' and status['frames']==count
        assert all(stage['frames']==count for stage in status['stages'])
        assert status['provenance']['tracker_algorithm']==(profile or 'legacy')
        assert status['provenance']['tracker_config']==read_json(workspace/'tracker_config.json')
        assert attendance['attendance'][0]['present']==present,(name,attendance)
        observations=[json.loads(l) for p in workspace.glob('observations-*.jsonl') for l in p.read_text(encoding='utf-8').splitlines()]
        if 'demo' in name:
            ids={t['track_id'] for f in observations for t in f['tracks']}
            assert len(ids)==1,ids
            assert status['stages'][2]['known']==count
            assert read_json(workspace/'preview.json')['tracks'][0]['state']=='present'
        if name.startswith('street'):assert status['stages'][2]['known']==0
        results.append(dict(case=name,tracker=profile or 'legacy',frames=count,stages=status['stages'],
            present=attendance['attendance'][0]['present'],mean_stage_ms=status['mean_stage_ms'],workspace=str(workspace)))
        atomic_json(output/'report.json',dict(state='running',cases=results))
        print(name,count,'passed',flush=True)
    report=dict(state='pass',cases=results,frames=sum(r['frames'] for r in results),library=str(output/'library.json'),
        scope='Real YuNet/SG2/MobileFaceNet/native SG4/SG5, Windows CPU; public-photo demo and unlabeled street controls; no fresh physical webcam or classroom accuracy claim.')
    atomic_json(output/'report.json',report);atomic_json(output.parent/'latest_report.json',report)
    print(json.dumps(dict(state='pass',frames=report['frames'],cases=len(results),report=str(output/'report.json'))),flush=True)


if __name__=='__main__':main()
