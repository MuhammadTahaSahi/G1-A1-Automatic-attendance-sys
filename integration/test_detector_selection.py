"""Real detector switching, gallery compatibility and five-stage negative controls."""
import json
import shutil
from pathlib import Path
import statistics
import time
import uuid
from app.common import ROOT, DATA, PHOTO_ROOT, DEMO_VIDEO, atomic_json, read_json
from app.detectors import create_detector
from app.enrollment import import_folder
from app.worker import run


def main():
    import cv2
    import numpy as np
    output=ROOT/'integration/output/detector_selection'/uuid.uuid4().hex
    output.mkdir(parents=True)
    library=read_json(DATA/'active_library.json')
    assert 'DEMO001' in library['roster'],'This test requires the prepared demo identity'
    photos=output/'demo-photos'
    shutil.copytree(PHOTO_ROOT/'DEMO001',photos/'DEMO001')
    yunet_library=import_folder(photos,output/'yunet-gallery',detector='yunet')
    assert yunet_library['enrollment_detector']['name']=='yunet'
    capture=cv2.VideoCapture(str(DEMO_VIDEO));okay,image=capture.read();capture.release()
    assert okay
    empty=output/'empty.mp4'
    writer=cv2.VideoWriter(str(empty),cv2.VideoWriter_fourcc(*'mp4v'),15.,(image.shape[1],image.shape[0]))
    assert writer.isOpened()
    for _ in range(30):writer.write(np.full_like(image,40))
    writer.release()
    cases=[('yunet_existing_gallery','yunet',DEMO_VIDEO,180,True,library),
           ('scrfd_retained','scrfd',DEMO_VIDEO,180,True,library),
           ('yunet_classroom','yunet_classroom',DEMO_VIDEO,180,True,library),
           ('yunet_new_gallery','yunet',DEMO_VIDEO,90,True,yunet_library),
           ('brief','yunet',DEMO_VIDEO,40,False,library),
           ('empty','yunet',empty,30,False,library)]
    street=Path(r'C:\Users\hamza\Downloads\ClassTestVideo\17422380-hd_1920_1080_60fps.mp4')
    assert street.is_file(),'User-provided street control missing'
    cases.append(('street_unknown','yunet',street,60,False,library))
    cases.append(('classroom_street_unknown','yunet_classroom',street,60,False,library))
    results=[]
    for name,detector,source,count,present,gallery in cases:
        workspace=output/name
        config=dict(session_id=name+'-'+uuid.uuid4().hex,label=name,library=gallery,detector=detector,
                    source_type='video',source=str(source),database=str(output/'attendance.sqlite'),
                    max_frames=count,realtime=False,policy=dict(min_frames=60,min_duration_ms=3000,min_confidence=.8))
        atomic_json(workspace/'config.json',config)
        assert run(config,workspace)==0,read_json(workspace/'status.json')
        status=read_json(workspace/'status.json');attendance=read_json(workspace/'attendance.json')
        assert status['state']=='completed' and status['frames']==count
        assert all(stage['frames']==count for stage in status['stages'])
        algorithm='yunet' if detector=='yunet_classroom' else detector
        assert status['provenance']['detector']['name']==algorithm
        assert read_json(workspace/'sg1_sample.json')['detector']['name']==algorithm
        if detector=='yunet_classroom':assert status['provenance']['detector_config']['max_input_width']==960
        demo=next(row for row in attendance['attendance'] if row['student_id']=='DEMO001')
        assert demo['present']==present,(name,attendance)
        assert not any(row['present'] for row in attendance['attendance'] if row['student_id']!='DEMO001')
        preview=read_json(workspace/'preview.json')
        if present:
            assert status['stages'][2]['known']==count
            assert preview['tracks'][0]['state']=='present'
            assert preview['tracks'][0]['name']==gallery['roster']['DEMO001']
        if name in ('street_unknown','classroom_street_unknown'):assert status['stages'][2]['known']==0
        if name=='empty':assert status['stages'][0]['detections']==0
        results.append(dict(case=name,detector=detector,frames=count,stages=status['stages'],
                            attendance=attendance['attendance'],mean_stage_ms=status['mean_stage_ms'],workspace=str(workspace)))
    # Same real 1080p frames, warmed models, sequential detection timing.
    capture=cv2.VideoCapture(str(street));images=[]
    for index in (0,30,60):
        capture.set(cv2.CAP_PROP_POS_FRAMES,index);okay,frame=capture.read();assert okay;images.append(frame)
    capture.release()
    benchmark=[]
    for name in ('yunet','yunet_classroom','scrfd'):
        model,provenance,profile=create_detector(name)
        for frame in images:model.detect(frame)
        times=[];detections=[]
        for _ in range(4):
            for frame in images:
                started=time.perf_counter();faces=model.detect(frame)
                times.append((time.perf_counter()-started)*1000);detections.append(len(faces))
                height,width=frame.shape[:2]
                assert all(0<=f.bbox[0]<width and 0<=f.bbox[1]<height and f.bbox[0]+f.bbox[2]<=width+1e-5 and f.bbox[1]+f.bbox[3]<=height+1e-5 for f in faces)
        benchmark.append(dict(detector=name,profile=profile,median_ms=statistics.median(times),
                              mean_ms=statistics.mean(times),detections=detections,source=str(street),resolution=[1920,1080]))
    report=dict(state='pass',cases=results,benchmark=benchmark,
                scope='Local CPU fixtures verify contracts, tracking, attendance and switching. Street is an unknown control without face ground truth. No classroom recall, physical webcam or Jetson performance claim.')
    atomic_json(output/'report.json',report)
    atomic_json(output.parent/'latest_report.json',report)
    print(json.dumps(dict(state='pass',cases=len(results),frames=sum(c['frames'] for c in results),benchmark=benchmark,report=str(output/'report.json'))))


if __name__=='__main__':main()
