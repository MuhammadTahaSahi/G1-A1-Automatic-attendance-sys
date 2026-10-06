"""Compare preserved SG4 algorithms on live diagnostics and labeled controls.

Live diagnostics contain boxes/quality, not video ground truth. Their ID churn is
a diagnostic proxy. Synthetic identities/embeddings isolate association mechanics.
This does not open a camera or modify the user's gallery/attendance database.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import uuid
from jsonschema import Draft202012Validator
from integration.audit_tracking import replay, invariants, labeled_scene, evaluate_truth
from app.common import ROOT, atomic_json
from sg5_attendance import AttendanceEngine, Policy


def box_iou(a,b):
    w=max(0,min(a['x']+a['width'],b['x']+b['width'])-max(a['x'],b['x']))
    h=max(0,min(a['y']+a['height'],b['y']+b['height'])-max(a['y'],b['y']))
    area=w*h
    return area/(a['width']*a['height']+b['width']*b['height']-area)


def summary(inputs,outputs):
    identities=set();primary=[];overlap=[]
    for f,out in zip(inputs,outputs):
        observed=[t for t in out['tracks'] if t['observed']]
        identities.update(t['track_id'] for t in observed)
        if f['detections']:
            # Largest-box proxy is explicit: false boxes can change which face
            # is selected. It is not a labeled identity-switch measurement.
            largest=max(f['detections'],key=lambda d:d['bbox']['width']*d['bbox']['height'])
            t=max(observed,key=lambda t:box_iou(t['bbox'],largest['bbox']))
            primary.append(t['track_id']);overlap.append(box_iou(t['bbox'],largest['bbox']))
    return dict(frames=len(outputs),detections=sum(len(f['detections']) for f in inputs),
        observed_track_ids=len(identities),largest_box_id_changes=sum(a!=b for a,b in zip(primary,primary[1:])),
        median_display_box_iou=statistics.median(overlap) if overlap else None,
        mean_core_ms=statistics.mean(f['processing_ms'] for f in outputs),
        p95_core_ms=sorted(f['processing_ms'] for f in outputs)[int(.95*(len(outputs)-1))])


def live_inputs(folder):
    recorded=[]
    for p in sorted(folder.glob('observations-*.jsonl')):
        recorded.extend(json.loads(l) for l in p.read_text(encoding='utf-8').splitlines())
    recorded.sort(key=lambda f:f['frame_id'])
    rows=[]
    for f in recorded:
        detections=[]
        for face in f['faces']:
            x,y,w,h=face['bbox']
            detections.append(dict(bbox=dict(x=x,y=y,width=w,height=h),quality=face['quality'],student_id=None,similarity=0.))
        rows.append(dict(schema_version=1,stream_id='recorded-geometry',frame_id=f['frame_id'],
                         timestamp_ms=f['timestamp_ms'],detections=detections))
    return rows,recorded


def jitter_scene(seed):
    rng=random.Random(seed);rows=[];ms=0
    width=rng.choice([50,100,300,450]);height=width*1.3
    phases=[rng.uniform(0,6) for _ in range(4)]
    quality=[0.,.25,.75,.9][seed%4]
    for i in range(240):
        ms+=rng.choice([35,60,90,140])
        w=width*(1+.18*math.sin(i*1.3+phases[0]));h=height*(1+.2*math.sin(i*1.1+phases[1]))
        cx=800+.05*width*math.sin(i*.9+phases[2]);cy=350+.05*height*math.cos(i*.7+phases[3])
        detections=[] if i in [70,71,140] else [dict(bbox=dict(x=cx-w/2,y=cy-h/2,width=w,height=h),quality=quality,
            student_id='UNKNOWN' if quality>=.5 else None,similarity=0.)]
        if detections and quality>=.5 and i%17:
            detections[0]['appearance']=[1.,0.]  # Ideal appearance, with periodic extraction gaps.
        rows.append(dict(schema_version=1,stream_id='jitter',frame_id=i,timestamp_ms=ms,detections=detections))
    return rows


def attendance(outputs,directory):
    engine=AttendanceEngine(directory/'attendance.sqlite',{'A':'Fixture A'},policy=Policy(),session_id=uuid.uuid4().hex)
    try:
        for f in outputs:engine.ingest(f)
        engine.finalize()
        # Use the public snapshot rather than internal streak implementation.
        return engine.snapshot()['attendance'][0]['present']
    finally:engine.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,default=ROOT/'build/attendance_tracker.exe')
    p.add_argument('--output-dir',type=Path,default=ROOT/'integration/output/sg4_stability_2026_10_06'/uuid.uuid4().hex)
    p.add_argument('--seeds',type=int,default=32)
    args=p.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    configs={key:json.loads((ROOT/'modules/sg4_tracking/config'/name).read_text()) for key,name in [('legacy','default.json'),('observation','observation.json')]}
    validator=Draft202012Validator(json.loads((ROOT/'modules/sg4_tracking/schemas/output.schema.json').read_text())).validate
    report=dict(date='2026-10-06',state='running',binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),configs=configs,
                live=[],jitter=[],crossings=[],attendance=[],legacy_equivalence=None,
                scope='Windows CPU. Recorded geometry proxies and synthetic controls; not fresh webcam or classroom tracking accuracy.')
    atomic_json(out/'report.json',report)
    for session in ['450fbaf5a13d42b4aa7076251e683049','202dca520cbc42fc8c22186479d3b541']:
        folder=ROOT/'app/data/sessions'/session
        if not folder.is_dir():continue
        rows,recorded=live_inputs(folder)
        if not rows:continue
        record=dict(source_session=session,frames=len(rows),recognized_embeddings_replayed=False,
                    all_recognition_originally_skipped=all(f['recognition']=='skipped' for r in recorded for f in r['faces']),profiles={})
        for key,c in configs.items():
            outputs=replay(args.binary,rows,out/'live'/session/key,c);invariants(rows,outputs,validator)
            record['profiles'][key]=summary(rows,outputs)
        report['live'].append(record)
        # Same pre-change binary/config, same messages: legacy must remain equal
        # except measured wall-clock processing time.
        old=ROOT/'benchmarks/bin/attendance_tracker_2026_10_06_legacy.exe'
        if old.is_file() and report['legacy_equivalence'] is None:
            a=replay(old,rows,out/'legacy_equivalence/old',configs['legacy'])
            b=replay(args.binary,rows,out/'legacy_equivalence/new',configs['legacy'])
            for x,y in zip(a,b):
                x.pop('processing_ms');y.pop('processing_ms');assert x==y,'Legacy algorithm changed'
            report['legacy_equivalence']=dict(pass_=True,frames=len(rows),baseline_sha256=hashlib.sha256(old.read_bytes()).hexdigest())
        atomic_json(out/'report.json',report)
    for seed in range(args.seeds):
        rows=jitter_scene(seed);record=dict(seed=seed,quality=rows[0]['detections'][0]['quality'],profiles={})
        for key,c in configs.items():
            values=replay(args.binary,rows,out/'jitter'/str(seed)/key,c);invariants(rows,values,validator)
            record['profiles'][key]=summary(rows,values)
            if key=='observation':assert record['profiles'][key]['observed_track_ids']==1,'Stationary jitter fragmented'
            assert not any(t['student_id'] for f in values for t in f['tracks']),'Geometry invented identity'
        report['jitter'].append(record)
        rows,truth=labeled_scene(seed)
        records=dict(seed=seed,profiles={})
        for key,c in configs.items():
            values=replay(args.binary,rows,out/'crossings'/str(seed)/key,c);invariants(rows,values,validator)
            records['profiles'][key]=evaluate_truth(rows,truth,values)
            stats=records['profiles'][key]
            if key=='observation':assert stats['track_id_changes']==stats['wrong_confirmations']==stats['missing_confirmations']==0,stats
        report['crossings'].append(records)
        atomic_json(out/'report.json',report)
    rows=[]
    for i in range(70):
        d=dict(bbox=dict(x=100,y=100,width=70,height=90),quality=.9 if i<10 else 0.,student_id='A' if i<10 else None,similarity=.95 if i<10 else 0.)
        rows.append(dict(schema_version=1,stream_id='identity-freshness',frame_id=i,timestamp_ms=i*100,detections=[d]))
    for key,c in configs.items():
        directory=out/'attendance'/key
        values=replay(args.binary,rows,directory,c);invariants(rows,values,validator)
        result=attendance(values,directory)
        assert result==(key=='legacy'),'Fresh identity evidence policy regression'
        report['attendance'].append(dict(profile=key,frames=70,present=result,scope='Synthetic dropout; only first ten frames carry positive recognition, below attendance requirement.'))
    report['state']='pass';atomic_json(out/'report.json',report)
    print(json.dumps(dict(state='pass',report=str(out/'report.json'),live=report['live'],
        jitter_seeds=args.seeds,crossing_seeds=args.seeds,attendance=report['attendance'])),flush=True)


if __name__=='__main__':main()
