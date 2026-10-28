"""LFW raw-photo open-set checks through real SG1/SG2/MobileFaceNet/SG3.

This is a seeded local attendance-style protocol, not official LFW pair accuracy.
50 calibration and 50 held-out known subjects use independent galleries;
unknown subjects, enrollment images and probes are disjoint. Quality/detection
failures remain in end-to-end denominators. Labels refer to LFW's central face.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tarfile
import time
import cv2
import numpy as np
from sg1_face_detection.detector import YuNetDetector, DetectorConfig
from sg2_face_quality.quality import QualityProcessor
from sg3_recognition.model import OnnxEmbedder
from sg3_recognition.gallery import enroll, Gallery

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'benchmarks/data'


def make_split(names):
    groups = {}
    for name in sorted(names):
        groups.setdefault(name.split('/')[-2],[]).append(name)
    rng = np.random.default_rng(20261004)
    eligible = sorted(person for person,images in groups.items() if len(images)>=8)
    chosen = list(rng.choice(eligible,size=100,replace=False))
    unknown = list(rng.choice(sorted(set(groups)-set(chosen)),size=300,replace=False))
    result = {}
    for split,people,outsiders in [('calibration',chosen[:50],unknown[:150]),('heldout',chosen[50:],unknown[150:])]:
        samples = []
        for person in people:
            images = list(rng.choice(groups[person],size=8,replace=False))
            samples += [dict(file=name,person=person,role='enrollment' if i<3 else 'known_probe') for i,name in enumerate(images)]
        for person in outsiders:
            samples.append(dict(file=str(rng.choice(groups[person])),person=person,role='unknown_probe'))
        result[split] = samples
    assert not {s['person'] for s in result['calibration']} & {s['person'] for s in result['heldout']}
    assert len({s['file'] for samples in result.values() for s in samples})==sum(map(len,result.values()))
    return result


def get_embedding(image,detector,quality,embedder):
    start = time.perf_counter()
    faces = detector.detect(image)
    # LFW's raw 250px crop is centered on the named target. Do not choose a
    # bystander near the edge. Ambiguous central candidates fail explicitly.
    h,w = image.shape[:2]
    central = [f for f in faces if f.bbox[0]<=w/2<=f.bbox[0]+f.bbox[2] and f.bbox[1]<=h/2<=f.bbox[1]+f.bbox[3]]
    record = dict(detections=len(faces),accepted=False,quality=0,reasons=[])
    vector = None
    if len(central)!=1:
        record['reasons'] = ['no_unique_central_face']
    else:
        result,artifacts,_ = quality.process_face(image,central[0].to_dict(),0)
        record.update(accepted=result['accepted'],quality=result['quality'],reasons=result['rejection_reasons'],
                      bbox=result['bbox'],pose=result['pose'])
        if artifacts:
            vector = embedder.embed(artifacts[1][None])[0]
    record['milliseconds'] = (time.perf_counter()-start)*1000
    return record,vector


def evaluate(samples,records,vectors,gallery,threshold=.65,margin=.08):
    probes = [s for s in samples if s['role']!='enrollment']
    accepted = [s for s in probes if s['file'] in vectors]
    matches = gallery.match(np.stack([vectors[s['file']] for s in accepted]),threshold,margin) if accepted else []
    decisions = {s['file']:m for s,m in zip(accepted,matches)}
    known = [s for s in probes if s['role']=='known_probe']
    unknown = [s for s in probes if s['role']=='unknown_probe']
    correct = sum(decisions.get(s['file'],{}).get('student_id')==s['person'] for s in known)
    wrong = sum(decisions.get(s['file'],{}).get('student_id') not in (None,'UNKNOWN',s['person']) for s in known)
    false = sum(decisions.get(s['file'],{}).get('student_id') not in (None,'UNKNOWN') for s in unknown)
    known_accepted = sum(s['file'] in vectors for s in known)
    unknown_accepted = sum(s['file'] in vectors for s in unknown)
    reasons = Counter(reason for s in probes for reason in records[s['file']]['reasons'])
    return dict(threshold=threshold,margin=margin,enrolled_subjects=len(gallery.ids),known_probes=len(known),
                known_quality_accepted=known_accepted,known_correct=correct,known_wrong_identity=wrong,
                known_rejected=len(known)-correct-wrong,known_recall_end_to_end=correct/len(known),
                known_recall_conditional=correct/known_accepted if known_accepted else None,
                unknown_probes=len(unknown),unknown_quality_accepted=unknown_accepted,unknown_false_accepts=false,
                fpir_end_to_end=false/len(unknown),fpir_conditional=false/unknown_accepted if unknown_accepted else None,
                zero_event_fpir_95pct_upper=1-.05**(1/len(unknown)) if false==0 else None,
                quality_rejections=dict(reasons),decisions=decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',default='lfw')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    output = ROOT/'benchmarks/output'/args.tag
    output.mkdir(parents=True,exist_ok=True)
    detector = YuNetDetector(config=DetectorConfig(max_input_width=640,max_faces=256))
    quality = QualityProcessor()
    embedder = OnnxEmbedder()
    with tarfile.open(DATA/'lfw.tgz','r:gz') as archive:
        files = [m.name for m in archive.getmembers() if m.isfile() and m.name.endswith('.jpg')]
        selected = make_split(files)
        split_sha = hashlib.sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest()
        (output/'split.json').write_text(json.dumps(dict(seed=20261004,sha256=split_sha,samples=selected),indent=2),encoding='utf-8')
        records,vectors,hashes = {},{},{}
        all_samples = [s for samples in selected.values() for s in samples]
        # Cache is local to this exact model/config/split contract.
        contract = dict(model=embedder.profile,detector=asdict(detector.config),quality=asdict(quality.config),split_sha=split_sha)
        cache = output/'features.npz'
        record_path = output/'features.json'
        if cache.exists() and record_path.exists() and json.loads(record_path.read_text())['contract']==contract:
            saved = json.loads(record_path.read_text())
            records,hashes = saved['records'],saved['source_hashes']
            with np.load(cache,allow_pickle=False) as data:
                vectors = {name:data[name] for name in data.files}
        else:
            # tar+gzip random seeks would repeatedly decompress the full archive.
            # Collect only selected JPEG bytes in one forward pass (about 20 MiB).
            wanted = {s['file'] for s in all_samples}
            raw_images = {}
            with tarfile.open(DATA/'lfw.tgz','r|gz') as stream:
                for member in stream:
                    if member.isfile() and member.name in wanted:
                        raw_images[member.name] = stream.extractfile(member).read()
            if set(raw_images)!=wanted:
                raise ValueError('LFW sample absent from archive')
            for index,sample in enumerate(all_samples):
                raw = raw_images.pop(sample['file'])
                hashes[sample['file']] = hashlib.sha256(raw).hexdigest()
                image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                record,vector = get_embedding(image,detector,quality,embedder)
                records[sample['file']] = record
                if vector is not None:
                    vectors[sample['file']] = vector
                if (index+1)%100==0:
                    print(f'LFW real SG1/2/3: {index+1}/{len(all_samples)}',flush=True)
            np.savez_compressed(cache,**vectors)
            record_path.write_text(json.dumps(dict(contract=contract,records=records,source_hashes=hashes),indent=2),encoding='utf-8')
        # Exact-image duplicates cannot cross enrollment/probe or split boundaries.
        if len(set(hashes.values()))!=len(hashes):
            raise ValueError('Duplicate source bytes in sampled LFW images; re-plan split')
        report = dict(scope=__doc__,contract=contract,results=[],threshold_changed=False)
        for split,samples in selected.items():
            for count in (1,3):
                enrollment = []; per_person = Counter()
                for sample in samples:
                    if sample['role']!='enrollment':
                        continue
                    person = sample['person']; per_person[person] += 1
                    # First requested photos, not a post-hoc best probe selection.
                    if per_person[person]<=count and sample['file'] in vectors:
                        enrollment.append((person,Path(sample['file']).stem,vectors[sample['file']],hashes[sample['file']]))
                database = output/f'{split}-{count}ref.sqlite'
                enroll(database,embedder.profile,enrollment)
                gallery = Gallery.load(database,embedder.profile)
                result = evaluate(samples,records,vectors,gallery)
                result.update(split=split,reference_images_requested=count,enrollment_images_accepted=len(enrollment),
                              enrollment_subjects_expected=50,gallery_digest=gallery.digest)
                report['results'].append(result)
                print(json.dumps({k:v for k,v in result.items() if k!='decisions'}),flush=True)
        (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
