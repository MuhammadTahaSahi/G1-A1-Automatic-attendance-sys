"""Seeded SG-4 black-box tests, independent ground truth, faults and memory soak.

Run from the workspace with .venv/Scripts/python.exe integration/audit_tracking.py.
These ideal embeddings test association mechanics, not real recognition accuracy.
"""
import argparse
import copy
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
import numpy as np
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]


def detection(x, y=100, student='S000', signature=0, quality=.9, width=40):
    d = dict(bbox=dict(x=x,y=y,width=width,height=50), quality=quality,
             student_id=student, similarity=.95 if student not in (None,'UNKNOWN') else 0.)
    if signature is not None:
        d['appearance'] = [1. if j==signature else 0. for j in range(512)]
    return d


def frame(i, detections, timestamp=None):
    return dict(schema_version=1,stream_id='audit',frame_id=i,
                timestamp_ms=i*33 if timestamp is None else timestamp,detections=detections)


def dump(path, rows):
    with path.open('w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')


def replay(binary, rows, directory, config=None):
    directory.mkdir(parents=True,exist_ok=True)
    dump(directory/'input.jsonl',rows)
    command=[str(binary),'replay','--input',str(directory/'input.jsonl'),'--output',str(directory/'output.jsonl')]
    if config is not None:
        (directory/'config.json').write_text(json.dumps(config))
        command += ['--config',str(directory/'config.json')]
    run=subprocess.run(command,capture_output=True,text=True,timeout=60)
    (directory/'stderr.log').write_text(run.stderr)
    if run.returncode: raise AssertionError(run.stderr)
    output=[json.loads(x) for x in (directory/'output.jsonl').read_text().splitlines()]
    assert len(output)==len(rows),'Missing output'
    return output


def invariants(inputs, outputs, validate):
    seen, deleted, last_hits = set(),set(),{}
    for source,out in zip(inputs,outputs):
        validate(out)
        for key in ('stream_id','frame_id','timestamp_ms'): assert out[key]==source[key]
        ids=[t['track_id'] for t in out['tracks']]
        assert len(set(ids))==len(ids)
        assert not set(ids)&deleted,'Deleted ID reused'
        assert len(ids)<=256 and all(math.isfinite(t['bbox'][k]) for t in out['tracks'] for k in t['bbox'])
        owners=[t['student_id'] for t in out['tracks'] if t['student_id'] is not None]
        assert len(owners)==len(set(owners)),'Duplicate student ownership'
        for t in out['tracks']:
            assert t['identity_state']==('confirmed' if t['student_id'] else 'pending')
            assert t['first_seen_ms']<=t['last_seen_ms']<=out['timestamp_ms']
            assert t['observed']==(t['last_seen_ms']==out['timestamp_ms'])
            assert t['observed']==(t['missed_frames']==0)
            if t['track_id'] in last_hits:
                assert t['frames_seen']==last_hits[t['track_id']]+int(t['observed'])
            else: assert t['frames_seen']==1
            last_hits[t['track_id']]=t['frames_seen']
        assert not set(out['deleted_track_ids'])&set(ids)
        assert len(set(out['deleted_track_ids']))==len(out['deleted_track_ids'])
        deleted.update(out['deleted_track_ids']); seen.update(ids)
    return len(seen)


def labeled_scene(seed, frames=240):
    rng=random.Random(seed); rows=[]; truth=[]; timestamp=0
    for i in range(frames):
        timestamp += rng.choice((25,30,33,40))
        people=[]
        for j in range(6):
            if j==0 and 80<=i<89: continue
            if j==3 and 140<=i<150: continue
            # Three crossing pairs; small smooth acceleration and bbox jitter.
            x=(80+1.4*i if j%2==0 else 430-1.4*i)+2*math.sin(i/25+j)+rng.uniform(-.35,.35)
            y=70+(j//2)*150+rng.uniform(-.25,.25)
            label=f'S{j:03}' if j<5 else None
            student=label if label is not None else 'UNKNOWN'
            quality=.9; signature=j
            if i%13==7: student=None; signature=None
            if i%31==22: quality=.25; student=None; signature=None
            if i in (35,120) and label: student='WRONG'
            people.append((j,detection(x,y,student,signature,quality)))
        rng.shuffle(people)
        rows.append(frame(i,[p[1] for p in people],timestamp))
        truth.append([(str(j),d['bbox'],None if j==5 else f'S{j:03}') for j,d in people])
    return rows,truth


def evaluate_truth(rows, truth, outputs):
    ownership={}; switches=wrong=missing=ambiguous=observations=0; error=[]
    for f,people,out in zip(rows,truth,outputs):
        tracks=[t for t in out['tracks'] if t['observed']]
        assert len(tracks)==len(people),'Input observations lost/duplicated'
        # Score only geometrically identifiable truth; no use of tracker votes/embeddings.
        candidates=[]
        for pi,(_,b,_) in enumerate(people):
            if any(pj!=pi and math.hypot(other['x']-b['x'],other['y']-b['y'])<4
                   for pj,(_,other,_) in enumerate(people)):
                ambiguous+=1; continue
            scores=[]
            for ti,t in enumerate(tracks):
                score=math.hypot(t['bbox']['x']-b['x'],t['bbox']['y']-b['y'])
                scores.append((score,ti))
            scores.sort()
            if len(scores)>1 and scores[1][0]-scores[0][0]<.5:
                ambiguous+=1; continue
            candidates.append((scores[0][0],pi,scores[0][1]))
        assigned=set()
        for distance,pi,ti in sorted(candidates):
            if ti in assigned: ambiguous+=1; continue
            assigned.add(ti); person,_,identity=people[pi]; t=tracks[ti]
            assert distance<8,f'Bad localization at frame {f["frame_id"]}: {distance}'
            observations+=1; error.append(distance)
            if person in ownership and ownership[person]!=t['track_id']: switches+=1
            ownership[person]=t['track_id']
            if t['student_id'] is not None and t['student_id']!=identity: wrong+=1
            if identity and f['frame_id']>=15 and not t['student_id']: missing+=1
    assert switches==0,f'{switches} track ID changes'
    assert wrong==0,f'{wrong} wrong confirmed identities'
    assert missing==0,f'{missing} missing identities after warmup'
    return dict(scored_observations=observations,unscored_ambiguous_observations=ambiguous,
                track_id_changes=switches,wrong_confirmations=wrong,missing_confirmations=missing,
                localization_p95_px=float(np.percentile(error,95)))


def process_memory(pid):
    if sys.platform!='win32': return None
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
            ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
             'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True); psapi=ctypes.WinDLL('psapi',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]; kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    handle=kernel.OpenProcess(0x410,False,pid)
    if not handle: return None
    try:
        value=Counters(); value.cb=ctypes.sizeof(value)
        return int(value.WorkingSetSize) if psapi.GetProcessMemoryInfo(handle,ctypes.byref(value),value.cb) else None
    finally: kernel.CloseHandle(handle)


def soak(binary, frames, directory, config=None):
    """Stream stdin with bounded Python memory; collect Windows RSS while process lives."""
    directory.mkdir(parents=True,exist_ok=True); samples=[]; errors=[]; times=[]; count=0; first_ids=None
    with (directory/'stderr.log').open('w') as log:
        command=[str(binary),'replay']
        if config is not None:
            (directory/'config.json').write_text(json.dumps(config))
            command+=['--config',str(directory/'config.json')]
        process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=log,text=True,bufsize=1,creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
        def feed():
            try:
                for i in range(frames):
                    ds=[detection(30+j%10*65+.15*math.sin(i/10),30+j//10*75,f'S{j:03}',j) for j in range(30)]
                    process.stdin.write(json.dumps(frame(i,ds),separators=(',',':'))+'\n')
                process.stdin.close()
            except Exception as e: errors.append(str(e))
        producer=threading.Thread(target=feed,daemon=True); producer.start(); start=time.perf_counter()
        try:
            for line in process.stdout:
                value=json.loads(line); assert value['frame_id']==count and len(value['tracks'])==30
                ids=[t['track_id'] for t in value['tracks']]
                if first_ids is None: first_ids=ids
                assert ids==first_ids and all(t['frames_seen']==count+1 for t in value['tracks'])
                if count>=4: assert all(t['student_id']==f'S{j:03}' for j,t in enumerate(value['tracks']))
                times.append(value['processing_ms']); count+=1
                if count%100==0:
                    rss=process_memory(process.pid)
                    if rss is not None: samples.append({'frame':count,'rss_bytes':rss})
            process.wait(timeout=15); producer.join(timeout=10)
            assert process.returncode==0 and not errors and count==frames
        finally:
            if process.poll() is None: process.kill(); process.wait()
        result=dict(frames=count,faces=30,appearance_dimensions=512,elapsed_seconds=time.perf_counter()-start,
                    core_mean_ms=float(np.mean(times[100:])),core_p95_ms=float(np.percentile(times[100:],95)),
                    memory_samples=samples,scope='Fixed-population stdin replay, excludes detector/recognizer; RSS is not a leak proof')
        if len(samples)>5:
            growth=samples[-1]['rss_bytes']-samples[2]['rss_bytes']; result['rss_growth_after_warmup_bytes']=growth
            assert growth<16*1024*1024,'RSS grew by more than 16 MiB in bounded fixed-population soak'
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--binary',type=Path,default=ROOT/'build/attendance_tracker.exe')
    p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--seeds',type=int,default=32)
    p.add_argument('--soak-frames',type=int,default=3000); args=p.parse_args()
    out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); binary=args.binary.resolve()
    validate=Draft202012Validator(json.loads((ROOT/'modules/sg4_tracking/schemas/output.schema.json').read_text())).validate
    cases=[]; start=time.perf_counter()
    def case(name,body):
        try:
            detail=body() or {}; result=dict(name=name,status='passed',**detail)
        except Exception as e: result=dict(name=name,status='failed',error=str(e))
        cases.append(result); print(json.dumps(result),flush=True)
    def check_replay(name,rows,verify,config=None):
        values=replay(binary,rows,out/name,config); invariants(rows,values,validate); return verify(values)
    for seed in range(args.seeds):
        rows,truth=labeled_scene(seed)
        case(f'crossing_occlusion_seed_{seed:02}',lambda r=rows,t=truth,s=seed:check_replay(f'seed_{s:02}',r,lambda v:evaluate_truth(r,t,v)))
    rows=[frame(i,[detection(100,width=32)] if i<10 else ([detection(134,width=32)] if i==39 else [])) for i in range(40)]
    def recover(v):
        assert len(v[-1]['tracks'])==1 and v[-1]['tracks'][0]['track_id']==1,'Disjoint reappearance fragmented an appearance/motion-compatible track'
        assert v[-1]['tracks'][0]['student_id']=='S000'
    case('disjoint_short_occlusion',lambda:check_replay('disjoint_short_occlusion',rows,recover))
    rows=[frame(i,[detection(100+i*40)],i*250) for i in range(16)]
    def low_fps(v):
        assert all(len(x['tracks'])==1 and x['tracks'][0]['track_id']==1 for x in v),'Low-FPS disjoint startup fragments'
        assert v[-1]['tracks'][0]['student_id']=='S000'
    case('low_fps_disjoint_initialization',lambda:check_replay('low_fps',rows,low_fps))
    rows=[frame(i,[detection(100),detection(300,student='S001',signature=1)] if i<6 else
        [detection(1500,student='S002',signature=2),detection(1700,student='S003',signature=3)]) for i in range(12)]
    def capacity(v):
        assert len([t for t in v[6]['tracks'] if t['observed']])==2,'Lost tracks block fresh observations at capacity'
        assert set(v[6]['deleted_track_ids'])=={1,2},'Eviction must publish deletion events'
        assert {t['student_id'] for t in v[-1]['tracks']}=={'S002','S003'}
    case('lost_tracks_at_capacity',lambda:check_replay('lost_tracks_at_capacity',rows,capacity,{'max_tracks':2}))
    rows=[frame(i,[]) for i in range(100)]
    def empty(v):
        assert all(not x['tracks'] for x in v),'Ghost track'
    case('empty_100_frames',lambda:check_replay('empty',rows,empty))
    rows=[frame(i,[detection(100,student=None,signature=None,quality=.1),detection(300,student='UNKNOWN',signature=1)]) for i in range(100)]
    def pending(v):
        assert all(len(x['tracks'])==2 and all(t['student_id'] is None for t in x['tracks']) for x in v)
    case('unknown_and_skipped_100_frames',lambda:check_replay('pending',rows,pending))
    rows=[frame(i,[detection(100,student='S000' if i<10 or i>=45 else 'UNKNOWN')]) for i in range(60)]
    def unknown_revoke(v):
        assert v[9]['tracks'][0]['student_id']=='S000' and v[44]['tracks'][0]['student_id'] is None
        assert v[-1]['tracks'][0]['student_id'] is None,'Reconfirmation must satisfy vote ratio'
    case('unknown_evidence_revokes_identity',lambda:check_replay('unknown_revoke',rows,unknown_revoke))
    rows=[frame(i,[detection(100)] if i<6 else []) for i in range(40)]+[frame(40,[detection(100)])]
    def long_return(v):
        assert not v[39]['tracks'] and v[40]['tracks'][0]['track_id']==2 and v[40]['tracks'][0]['student_id'] is None
    case('long_absence_fresh_identity',lambda:check_replay('long_return',rows,long_return))
    # Fuzz contractual failures. No valid earlier frame may be overwritten by the failure.
    base=frame(0,[detection(100)]); mutations=[]
    for key,value in [('schema_version',2),('frame_id',.5),('timestamp_ms',True),('stream_id',''),('extra',1)]:
        b=copy.deepcopy(base); b[key]=value; mutations.append(b)
    for key,value in [('quality',True),('quality',1.1),('similarity',-.1),('student_id',''),('appearance',[0]*512),('appearance',[None]),('extra',1)]:
        b=copy.deepcopy(base); b['detections'][0][key]=value; mutations.append(b)
    for key,value in [('width',0),('height',-1),('x',1e8)]:
        b=copy.deepcopy(base); b['detections'][0]['bbox'][key]=value; mutations.append(b)
    b=copy.deepcopy(base); b['detections']*=257; mutations.append(b)
    def faults():
        for i,bad in enumerate(mutations):
            directory=out/'faults'; directory.mkdir(exist_ok=True); dump(directory/f'{i:02}.jsonl',[bad])
            r=subprocess.run([str(binary),'replay','--input',str(directory/f'{i:02}.jsonl')],capture_output=True,text=True,timeout=5)
            assert r.returncode!=0 and not r.stdout and 'line 1' in r.stderr,f'Malformed input accepted {i}'
        return {'rejected_cases':len(mutations)}
    case('malformed_wire_fuzz',faults)
    if args.soak_frames: case('bounded_512_embedding_soak',lambda:soak(binary,args.soak_frames,out/'soak'))
    report=dict(scope='Synthetic association mechanics and failure handling, not MOT benchmark/face recognition accuracy',
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),cases=cases,
                passed=sum(c['status']=='passed' for c in cases),failed=sum(c['status']=='failed' for c in cases),
                elapsed_seconds=time.perf_counter()-start)
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2))
    return int(report['failed']>0)


if __name__=='__main__': sys.exit(main())
