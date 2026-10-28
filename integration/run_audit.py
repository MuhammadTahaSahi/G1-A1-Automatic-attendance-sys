"""Reproducible complete audit runner; local models/media, no webcam or downloads.

From H:/CV_Project:
 .venv/Scripts/python.exe integration/run_audit.py --output-dir integration/output/audit_2026-10-04
Requires the built C++ SG4 executable and editable Python modules.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import cv2
import numpy as np
from audit_tracking import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--video-dir',type=Path,default=Path('C:/Users/hamza/Downloads/ClassTestVideo'))
    args=p.parse_args(); out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    jobs=[]; started=time.perf_counter()
    def run(name,command,timeout=900):
        print(f'START {name}',flush=True); before=time.perf_counter()
        with (out/f'{name}_command.log').open('w',encoding='utf-8') as log:
            process=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,text=True,timeout=timeout,cwd=ROOT)
        item=dict(name=name,command=command,status='passed' if process.returncode==0 else 'failed',
                  exit_code=process.returncode,seconds=time.perf_counter()-before)
        jobs.append(item); (out/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
        print(f'END {name}: {item["status"]} ({item["seconds"]:.1f}s)',flush=True)
        return item
    # No dependency installation is necessary; unittest is the projects' test runner.
    for module in ('sg1_face_detection','sg2_face_quality','sg3_face_recognition','sg4_tracking'):
        run(f'unit_{module}',[sys.executable,'-m','unittest','discover','-s',str(ROOT/'modules'/module/'tests'),'-v'],120)
    run('cpp_unit',[str(ROOT/'build/tracking_tests.exe')],30)
    run('tracking',[sys.executable,str(ROOT/'integration/audit_tracking.py'),'--output-dir',str(out/'tracking_after'),'--seeds','32','--soak-frames','3000'],180)
    run('boundaries',[sys.executable,str(ROOT/'integration/audit_boundaries.py'),'--output-dir',str(out/'boundaries')],60)
    run('transport',[sys.executable,str(ROOT/'integration/audit_transport.py'),'--output-dir',str(out/'transport')],60)
    gallery=ROOT/'modules/sg3_face_recognition/output/samples/demo_gallery.sqlite'
    harness=ROOT/'modules/sg3_face_recognition/tools/test_pipeline.py'
    def pipeline(name,source,extras=()):
        return run(name,[sys.executable,str(harness),'--source',str(source),'--gallery',str(gallery),
            '--output-dir',str(out/name),'--max-frames','0',*extras])
    pipeline('known',ROOT/'modules/sg3_face_recognition/output/samples/recognition_demo.mp4',
        ['--archive-artifacts','--archive-source-frames','--verify-pixels','--expect-known','DEMO-001'])
    controlled=out/'controlled_inputs'
    run('create_quality',[sys.executable,str(ROOT/'modules/sg2_face_quality/tools/create_quality_fixture.py'),
        '--portrait',str(ROOT/'modules/sg1_face_detection/output/samples/lena.jpg'),'--output-dir',str(controlled)],30)
    pipeline('controlled',controlled/'quality_cases.mp4',['--sg1-mode','mock','--boxes',str(controlled/'boxes.json'),
        '--archive-artifacts','--verify-pixels','--expect-known','DEMO-001'])
    video=out/'blank.mp4'; writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),15,(640,480))
    assert writer.isOpened()
    for _ in range(30): writer.write(np.full((480,640,3),96,np.uint8))
    writer.release(); pipeline('empty',video)
    sources=sorted(args.video_dir.glob('*.mp4'))
    if len(sources)!=2: raise ValueError('Expected the two user-provided street recordings')
    for index,source in enumerate(sources): pipeline(f'street_{index+1}',source,['--expect-unknown'])
    classroom=ROOT/'modules/sg1_face_detection/output/user_video_tests/2026-10-04/15861388_2160_3840_30fps/classroom_1080.mp4'
    pipeline('classroom',classroom,['--expect-unknown'])
    # Measure benchmark alone, after the model worker processes have exited.
    benchmarks=[]
    for n in (1,30,60,128,256):
        for crowded in (0,1):
            command=[str(ROOT/'build/attendance_tracker.exe'),'benchmark','--faces',str(n),'--benchmark-frames','200',
                     '--appearance-dim','512','--crowded',str(crowded)]
            value=subprocess.run(command,capture_output=True,text=True,timeout=60,check=True)
            benchmarks.append(json.loads(value.stdout))
    (out/'benchmarks.json').write_text(json.dumps(benchmarks,indent=2)+'\n')
    extra=[]
    def check(name,body):
        try: body(); item=dict(name=name,status='passed')
        except Exception as e: item=dict(name=name,status='failed',error=str(e))
        extra.append(item)
    def controlled_checks():
        expected=json.loads((controlled/'cases.json').read_text())['cases']
        second=[json.loads(x) for x in (out/'controlled/sg2.jsonl').read_text().splitlines()]
        third=[json.loads(x) for x in (out/'controlled/sg3.jsonl').read_text().splitlines()]
        assert len(second)==len(expected)==50
        for truth,q,r in zip(expected,second,third):
            assert q['faces'][0]['accepted']==truth['expected_accept'],f'Quality case {truth["case"]} wrong'
            assert r['detections'][0]['student_id']==('DEMO-001' if truth['expected_accept'] else None)
    check('all_50_controlled_quality_decisions',controlled_checks)
    def empty_check():
        for stage,key in [('sg1','faces'),('sg2','faces'),('sg3','detections'),('sg4','tracks')]:
            values=[json.loads(x) for x in (out/'empty'/f'{stage}.jsonl').read_text().splitlines()]
            assert len(values)==30 and all(not x[key] for x in values),'Empty scene created faces/tracks'
    check('30_empty_frames_all_stages',empty_check)
    summaries={name:json.loads((out/name/'summary.json').read_text()) for name in
        ('tracking_after','boundaries','transport','known','controlled','empty','street_1','street_2','classroom') if (out/name/'summary.json').is_file()}
    report=dict(jobs=jobs,extra_checks=extra,summaries=summaries,benchmarks=benchmarks,
        elapsed_seconds=time.perf_counter()-started,host=dict(platform=platform.platform(),python=sys.version),
        input_media=[dict(path=str(x.resolve()),sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in sources+[classroom]],
        operational_checks_passed=all(j['status']=='passed' for j in jobs+extra),deployment_ready=False,
        scope='Prototype mechanics and file/IPC correctness. Synthetic signatures and demo identities do not certify real classroom accuracy or Jetson performance.')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('jobs','summaries','benchmarks')},indent=2),flush=True)
    return int(not report['operational_checks_passed'])


if __name__=='__main__':sys.exit(main())
