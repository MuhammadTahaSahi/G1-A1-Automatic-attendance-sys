"""Verify the final rebuilt SG4 against every previously validated real SG3 record."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from itertools import zip_longest
import numpy as np
from jsonschema import Draft202012Validator
from audit_tracking import ROOT, invariants


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit-dir',type=Path,required=True);args=p.parse_args()
    audit=args.audit_dir.resolve(); out=audit/'final_tracker';out.mkdir(exist_ok=True)
    binary=ROOT/'build/attendance_tracker.exe'
    validate=Draft202012Validator(json.loads((ROOT/'modules/sg4_tracking/schemas/output.schema.json').read_text())).validate
    cases=[]
    for name in ('known','controlled','empty','street_1','street_2','classroom'):
        inputs=audit/name/'sg3.jsonl'; output=out/f'{name}.jsonl'; start=time.perf_counter()
        with (out/f'{name}_stderr.log').open('w') as log:
            r=subprocess.run([str(binary),'replay','--input',str(inputs),'--output',str(output)],stderr=log,stdout=subprocess.DEVNULL,timeout=120)
        assert r.returncode==0
        rows=[json.loads(x) for x in inputs.open()]; values=[json.loads(x) for x in output.open()]
        assert len(rows)==len(values)
        tracks=invariants(rows,values,validate); observations=0; times=[]; confirmed=set()
        for source,value in zip(rows,values):
            observed=[t for t in value['tracks'] if t['observed']]
            assert len(observed)==len(source['detections']),'SG4 dropped/duplicated current input'
            observations+=len(observed);times.append(value['processing_ms'])
            confirmed.update(t['student_id'] for t in value['tracks'] if t['student_id'])
        if name in ('known','controlled'):assert 'DEMO-001' in confirmed
        else:assert not confirmed,'Unknown/empty recording forced a demo identity'
        item=dict(name=name,status='passed',frames=len(values),input_observations=observations,
                  observed_output_tracks=observations,unique_track_ids=tracks,confirmed_ids=sorted(confirmed),
                  core_mean_ms=float(np.mean(times)),core_p95_ms=float(np.percentile(times,95)),
                  seconds=time.perf_counter()-start,input_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest())
        cases.append(item);print(json.dumps(item),flush=True)
        for first,second,third in zip_longest((audit/name/'sg1.jsonl').open(),(audit/name/'sg2.jsonl').open(),inputs.open()):
            assert first is not None and second is not None and third is not None
            a,b,c=map(json.loads,(first,second,third))
            for key in ('stream_id','frame_id','timestamp_ms'):assert a[key]==b[key]==c[key]
            assert len(a['faces'])==len(b['faces'])==len(c['detections'])
            for d,q,e in zip(a['faces'],b['faces'],c['detections']):
                assert d['bbox']==q['bbox']==[e['bbox'][k] for k in ('x','y','width','height')]
                assert q['quality']==e['quality'] and d['confidence']==q['detection_confidence']
        if name not in ('known','controlled'):
            assert not list((audit/name/'sg1_frames').rglob('*.npy')),'Live SG1 frames leaked'
            assert not list((audit/name/'sg2_faces').rglob('*.npy')),'Live SG2 artifacts leaked'
    report=dict(cases=cases,passed=len(cases),failed=0,binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        frames=sum(c['frames'] for c in cases),observations=sum(c['input_observations'] for c in cases),
        scope='Final C++ binary consumes every saved real SG3 message; full four-process acquisition and final live-process reruns are recorded separately')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');return 0


if __name__=='__main__':sys.exit(main())
