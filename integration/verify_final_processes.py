"""Final binary regression runs with all four real worker processes and live leases."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from audit_tracking import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit-dir',type=Path,required=True);args=p.parse_args()
    out=args.audit_dir.resolve()/'final_processes';out.mkdir(exist_ok=True)
    gallery=ROOT/'modules/sg3_face_recognition/output/samples/demo_gallery.sqlite'
    sources=[('known',ROOT/'modules/sg3_face_recognition/output/samples/recognition_demo.mp4',0),
        ('street_1',Path('C:/Users/hamza/Downloads/ClassTestVideo/17418628-hd_1920_1080_60fps - Trim.mp4'),100),
        ('street_2',Path('C:/Users/hamza/Downloads/ClassTestVideo/17422380-hd_1920_1080_60fps.mp4'),100),
        ('classroom',ROOT/'modules/sg1_face_detection/output/user_video_tests/2026-10-04/15861388_2160_3840_30fps/classroom_1080.mp4',100)]
    cases=[]
    for name,source,count in sources:
        print(f'START final processes {name}',flush=True)
        command=[sys.executable,str(ROOT/'modules/sg3_face_recognition/tools/test_pipeline.py'),'--source',str(source),
            '--gallery',str(gallery),'--output-dir',str(out/name),'--max-frames',str(count)]
        if name=='known':command+=['--expect-known','DEMO-001']
        if name.startswith('street'):command+=['--expect-unknown']
        with (out/f'{name}_command.log').open('w') as log:
            r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=180)
        assert r.returncode==0,f'Final process verification failed: {name}'
        cases.append(dict(name=name,**json.loads((out/name/'summary.json').read_text())))
        print(f'END final processes {name}: passed',flush=True)
    summary=dict(cases=cases,passed=len(cases),failed=0,frames=sum(c['frames'] for c in cases),
                 scope='Final rebuilt binary and real models, separate worker processes, original two-second live leases')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');return 0


if __name__=='__main__':sys.exit(main())
