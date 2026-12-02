"""Scored WIDER validation subset with event-stratified, frozen dev/test splits.

These are local IoU=.5 metrics, NOT official WIDER easy/medium/hard AP.
Images are capped to a 1920x1080 camera budget without upscaling. Boxes retain
the dataset's invalid/occlusion flags. Invalid boxes absorb otherwise-unmatched
predictions, but never count as true positives. No identities are inferred.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import zipfile
import cv2
import numpy as np
from sg1_face_detection.detector import YuNetDetector, DetectorConfig
from sg1_face_detection.scrfd import ScrfdDetector, ScrfdConfig

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'benchmarks/data'
PROFILES = {
    'yunet_fast': ('yunet', DetectorConfig(max_input_width=640,max_faces=256)),
    'yunet_960': ('yunet', DetectorConfig(max_input_width=960,max_faces=256)),
    'yunet_detail': ('yunet', DetectorConfig(max_input_width=1280,max_faces=256)),
    'scrfd': ('scrfd', ScrfdConfig(max_faces=256)),
}


def annotations(text):
    lines = iter(text.splitlines())
    result = {}
    for name in lines:
        if not name:
            continue
        count = int(next(lines))
        rows = [list(map(int,next(lines).split())) for _ in range(max(1,count))]
        if any(len(row)!=10 for row in rows):
            raise ValueError('Invalid WIDER annotation row')
        result[name] = rows if count else []
    return result


def splits(labels, dev_per_event=4, test_per_event=8):
    groups = {}
    for name in sorted(labels):
        groups.setdefault(name.split('/')[0],[]).append(name)
    rng = np.random.default_rng(20261004)
    output = {'dev': [], 'test': []}
    for event,names in sorted(groups.items()):
        ordered = list(rng.permutation(names))
        # Keep a test set even for event categories with very few images.
        dev_count = min(dev_per_event,max(0,len(names)-1))
        output['dev'].extend(ordered[:dev_count])
        output['test'].extend(ordered[dev_count:dev_count+test_per_event])
    assert not set(output['dev']) & set(output['test'])
    return output


def overlap(box, boxes):
    if not len(boxes):
        return np.empty(0)
    boxes = np.asarray(boxes,float)
    end = np.minimum(np.asarray(box[:2])+box[2:4],boxes[:,:2]+boxes[:,2:4])
    start = np.maximum(box[:2],boxes[:,:2])
    intersection = np.maximum(0,end-start).prod(axis=1)
    return intersection/(box[2]*box[3]+boxes[:,2]*boxes[:,3]-intersection+1e-12)


def score_image(rows, predictions):
    valid = [r for r in rows if r[2]>0 and r[3]>0 and not r[7]]
    ignored = [r[:4] for r in rows if r[2]>0 and r[3]>0 and r[7]]
    used = set()
    decisions = []
    for prediction in sorted(predictions,key=lambda f:-f['confidence']):
        ious = overlap(prediction['bbox'],[r[:4] for r in valid])
        eligible = [i for i in range(len(valid)) if i not in used and ious[i]>=.5]
        if eligible:
            best = max(eligible,key=lambda i:ious[i])
            used.add(best)
            decisions.append([prediction['confidence'],1])
        elif any(overlap(prediction['bbox'],ignored)>=.5):
            continue
        else:
            decisions.append([prediction['confidence'],0])
    buckets = {}
    for i,row in enumerate(valid):
        side = np.sqrt(row[2]*row[3])
        keys = [('small_under32' if side<32 else 'medium_32_to96' if side<96 else 'large_96plus'),
                'occlusion_'+str(row[8]),'pose_'+str(row[9])]
        if row[2]>=32 and row[3]>=32:
            keys.append('native_width_height_at_least32')
        for key in keys:
            totals = buckets.setdefault(key,[0,0])
            totals[0] += 1; totals[1] += int(i in used)
    return dict(ground_truth=len(valid),decisions=decisions,buckets=buckets,matched_indices=sorted(used))


def summarize(records):
    count = sum(r['score']['ground_truth'] for r in records)
    decisions = sorted([d for r in records for d in r['score']['decisions']],key=lambda d:-d[0])
    true = np.cumsum([d[1] for d in decisions],dtype=float)
    false = np.cumsum([1-d[1] for d in decisions],dtype=float)
    precision = true/np.maximum(1,true+false)
    recall = true/max(1,count)
    # All-points interpolated detection AP, including missed ground-truth faces.
    p = np.r_[0,precision,0]; r = np.r_[0,recall,1]
    p = np.maximum.accumulate(p[::-1])[::-1]
    change = np.where(r[1:]!=r[:-1])[0]
    ap = float(np.sum((r[change+1]-r[change])*p[change+1]))
    buckets = {}
    for row in records:
        for key,values in row['score']['buckets'].items():
            total = buckets.setdefault(key,[0,0])
            total[0] += values[0]; total[1] += values[1]
    tp = int(true[-1]) if len(true) else 0
    fp = int(false[-1]) if len(false) else 0
    return dict(images=len(records),ground_truth_faces=count,tp=tp,fp=fp,fn=count-tp,
                precision=tp/max(1,tp+fp),recall=tp/max(1,count),ap_iou50_local=ap,
                buckets={key:dict(faces=v[0],detected=v[1],recall=v[1]/v[0]) for key,v in buckets.items()},
                median_ms=float(np.median([r['milliseconds'] for r in records])),
                p95_ms=float(np.percentile([r['milliseconds'] for r in records],95)),
                capacity_capped_images=sum(len(r['predictions'])==256 for r in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',default='wider')
    parser.add_argument('--profiles',nargs='+',choices=PROFILES,default=list(PROFILES))
    parser.add_argument('--dev-per-event',type=int,default=4)
    parser.add_argument('--test-per-event',type=int,default=8)
    parser.add_argument('--split',choices=['dev','test','both'],default='both')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    output = ROOT/'benchmarks/output'/args.tag
    output.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(DATA/'wider_face_split.zip') as archive:
        labels = annotations(archive.read('wider_face_split/wider_face_val_bbx_gt.txt').decode())
    selected = splits(labels,args.dev_per_event,args.test_per_event)
    split_sha = hashlib.sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest()
    (output/'split.json').write_text(json.dumps(dict(seed=20261004,sha256=split_sha,images=selected),indent=2))
    report = dict(scope=__doc__,seed=20261004,split_sha256=split_sha,camera_budget=[1920,1080],results=[])
    with zipfile.ZipFile(DATA/'WIDER_val.zip') as archive:
        for profile in args.profiles:
            kind,config = PROFILES[profile]
            detector = YuNetDetector(config=config) if kind=='yunet' else ScrfdDetector(config=config)
            for split,names in selected.items():
                if args.split!='both' and args.split!=split:
                    continue
                cache = output/f'{profile}-{split}.json'
                records = []
                for index,name in enumerate(names):
                    image = cv2.imdecode(np.frombuffer(archive.read('WIDER_val/images/'+name),np.uint8),cv2.IMREAD_COLOR)
                    h,w = image.shape[:2]
                    scale = min(1,1920/w,1080/h)
                    rows = [list(map(float,row)) for row in labels[name]]
                    if scale<1:
                        image = cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
                        sx,sy = image.shape[1]/w,image.shape[0]/h
                        for row in rows:
                            row[:4] = [row[0]*sx,row[1]*sy,row[2]*sx,row[3]*sy]
                    start = time.perf_counter()
                    predictions = [f.to_dict() for f in detector.detect(image)]
                    milliseconds = (time.perf_counter()-start)*1000
                    for f in predictions:
                        x,y,bw,bh = f['bbox']
                        assert 0<=x<x+bw<=image.shape[1]+1e-4 and 0<=y<y+bh<=image.shape[0]+1e-4
                    records.append(dict(file=name,dimensions=[image.shape[1],image.shape[0]],milliseconds=milliseconds,
                                        predictions=predictions,score=score_image(rows,predictions)))
                    if (index+1)%100==0:
                        print(f'{profile} {split}: {index+1}/{len(names)}',flush=True)
                cache.write_text(json.dumps(records),encoding='utf-8')
                result = dict(profile=profile,split=split,config=asdict(config),metrics=summarize(records),records_file=cache.name)
                report['results'].append(result)
                (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
                print(json.dumps({k:result[k] for k in ['profile','split','metrics']}),flush=True)


if __name__=='__main__':
    main()
