"""Profile real SG1 V1 recordings, preserving SG2 output; no mock benchmark."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from jsonschema import Draft202012Validator
from sg2_face_quality.quality import QualityProcessor
from sg2_face_quality.recovery import RecoveryProcessor
from sg2_face_quality.pipeline import Pipeline
from sg2_face_quality.storage import ArtifactStore
from sg2_face_quality.protocol import validate_input

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-jsonl',type=Path,required=True)
    p.add_argument('--frame-root',type=Path,required=True)
    p.add_argument('--algorithm',choices=['standard','recovery'],required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--sg3-schema',type=Path,required=True)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--labels',type=Path,help='Optional JSON list: stream_id, frame_id, face_index, usable (boolean).')
    a=p.parse_args()
    if not 1<=a.threads<=16:p.error('--threads must be 1..16')
    # Refuse overwriting a measured run or replaying fabricated mock detections.
    a.output_dir.mkdir(parents=True,exist_ok=False)
    messages=[json.loads(s) for s in a.input_jsonl.read_text(encoding='utf-8').splitlines() if s.strip()]
    if not messages:raise ValueError('No input messages')
    previous={}
    for m in messages:
        validate_input(m)
        if m['detector']['name']=='mock':raise ValueError('Lab11 real-data profiling refuses mock input')
        key=(m['frame_id'],m['timestamp_ms'])
        if m['stream_id'] in previous and any(x<=y for x,y in zip(key,previous[m['stream_id']])):raise ValueError('Nonmonotonic source sequence')
        previous[m['stream_id']]=key
    downstream=Draft202012Validator(json.loads(a.sg3_schema.read_text(encoding='utf-8')))
    labels={}
    if a.labels:
        for row in json.loads(a.labels.read_text(encoding='utf-8')):
            if type(row['usable']) is not bool:raise ValueError('usable labels must be booleans')
            k=(row['stream_id'],row['frame_id'],row['face_index'])
            if k in labels:raise ValueError('Duplicate label')
            labels[k]=row['usable']
    cv2.setNumThreads(a.threads)
    processor=QualityProcessor() if a.algorithm=='standard' else RecoveryProcessor()
    store=ArtifactStore(a.output_dir/'artifacts',archive=True,max_files=65536,max_bytes=512*1024*1024)
    pipeline=Pipeline(processor,store,a.frame_root.resolve())
    times=[];counts=Counter();confusion=Counter();started=time.perf_counter()
    try:
        with (a.output_dir/'sg2.jsonl').open('w',encoding='utf-8') as output:
            for source in messages:
                before=time.perf_counter();result=pipeline.process(source);times.append((time.perf_counter()-before)*1000)
                downstream.validate(result)
                output.write(json.dumps(result,allow_nan=False)+'\n')
                counts.update(frames=1,faces=len(result['faces']),unavailable_frames=int(result['input_status']!='ok'))
                for face in result['faces']:
                    counts['accepted' if face['accepted'] else 'rejected']+=1
                    key=(source['stream_id'],source['frame_id'],face['face_index'])
                    if key in labels and result['input_status']=='ok':
                        truth=labels[key];pred=face['accepted'];confusion[('TP' if pred else 'FN') if truth else ('FP' if pred else 'TN')]+=1
        # Linux reports KiB; macOS reports bytes. Windows is intentionally unreported.
        peak=None
        try:
            import resource
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024*1024 if sys.platform=='darwin' else 1024)
        except ImportError:pass
        scored=sum(confusion.values())
        model=Path('/proc/device-tree/model')
        report={'algorithm':a.algorithm,'input_source':str(a.input_jsonl),'input_messages':len(messages),
            'environment':{'platform':platform.platform(),'machine':platform.machine(),'python':platform.python_version(),'opencv':cv2.__version__,'numpy':np.__version__,'opencv_threads':a.threads,'board':model.read_text().strip('\x00') if model.exists() else None},
            'counts':dict(counts),'latency_ms':{'mean':float(np.mean(times)),'median':float(np.median(times)),'p95':float(np.percentile(times,95))},
            'process_peak_rss_mib':peak,'accuracy':(confusion['TP']+confusion['TN'])/scored if scored else None,'scored_labels':scored,'provided_labels':len(labels),'confusion':dict(confusion),
            'elapsed_seconds':time.perf_counter()-started,'scope':'Offline CPU SG2 load/validate/process/artifact-write calls; includes first inference; excludes SG1 inference, SG3 inference and camera waits. Process peak RSS is whole-process high-water mark. Acceptance is not accuracy. Source-unavailable observations excluded from accuracy; inspect coverage.'}
        (a.output_dir/'profile.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(report,indent=2))
        if counts['unavailable_frames']:raise RuntimeError('Source frames unavailable: this run is not a usable-image benchmark')
    finally:store.close(wait_seconds=0)

if __name__=='__main__':main()
