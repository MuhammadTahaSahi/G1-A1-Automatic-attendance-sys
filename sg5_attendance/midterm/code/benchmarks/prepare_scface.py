"""Prepare licensed SCface images for the existing isolated SG3 evaluator.

Gallery = visible frontal references; calibration = cameras 1/2; held-out test
= cameras 3/4/5, each at all three distances. This is an explicit local open-set
protocol, not the separate published SCface authentication protocol.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.models import Models
from sg2_face_quality.storage import load_artifact


def index(root,enrolled_ids):
    root = Path(root).resolve(strict=True)
    known = set(enrolled_ids)
    if not known or any(not re.fullmatch(r'\d{3}',value) for value in known):
        raise ValueError('Explicit enrolled subject IDs must be three digits, e.g. 001 002')
    files = {}
    for path in root.rglob('*.jpg'):
        if not re.fullmatch(r'\d{3}_(?:frontal|cam[1-5]_[1-3])\.jpg',path.name):
            continue
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise ValueError('Dataset file points outside the provided root')
        if path.name in files:
            raise ValueError('Duplicate SCface basename: '+path.name)
        files[path.name] = resolved
    missing = sorted(s for s in known if f'{s}_frontal.jpg' not in files)
    if missing:
        raise ValueError('Missing enrollment references: '+','.join(missing))
    references = [(f'SCFACE-{s}',files[f'{s}_frontal.jpg']) for s in sorted(known)]
    probes = []
    for name,path in sorted(files.items()):
        match = re.fullmatch(r'(\d{3})_cam([1-5])_([1-3])\.jpg',name)
        if match:
            subject,camera,distance = match.groups()
            probes.append(dict(path=path,student_id=f'SCFACE-{subject}' if subject in known else None,
                               phase='calibration' if int(camera)<=2 else 'test',camera=int(camera),
                               distance_m={'1':4.2,'2':2.6,'3':1.0}[distance]))
    if not probes:
        raise ValueError('No daytime surveillance probes found')
    return references,probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True,help='User-provided licensed SCface root, or the public sample root')
    parser.add_argument('--enrolled-ids',nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True,help='A new benchmark directory, outside app/data')
    parser.add_argument('--detector',choices=['yunet','scrfd'],default='yunet')
    args = parser.parse_args()
    references,probes = index(args.root,args.enrolled_ids)
    out = args.output.resolve()
    if out.is_relative_to(ROOT/'app/data') or out.exists() and any(out.iterdir()):
        raise ValueError('Use a new empty benchmark output directory; never app/data')
    (out/'aligned').mkdir(parents=True,exist_ok=True)
    models = Models(out/'leases',detector=args.detector)
    manifests = {phase:[] for phase in ('enrollment','calibration','test')}
    coverage = []
    try:
        cases = [dict(path=p,student_id=s,phase='enrollment') for s,p in references]+probes
        for i,case in enumerate(cases):
            path,phase,label = case['path'],case['phase'],case['student_id']
            image = cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('Unreadable dataset image: '+path.name)
            a,b = models.detect_and_filter(image,i,i*100,'scface-preparation')
            reasons = ['expected_one_face'] if len(b['faces']) != 1 else b['faces'][0]['rejection_reasons']
            row = {k:v for k,v in case.items() if k!='path'}
            row.update(file=path.name,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       accepted=not reasons,reasons=reasons)
            coverage.append(row)
            if not reasons:
                rgb = load_artifact(b['faces'][0]['aligned_face'],models.faces.root)
                name = phase+'-'+hashlib.sha256(path.name.encode()).hexdigest()+'.npy'
                np.save(out/'aligned'/name,rgb,allow_pickle=False)
                manifests[phase].append(dict(student_id=label,aligned_rgb='aligned/'+name,sample_id=path.stem))
        for phase,rows in manifests.items():
            (out/f'{phase}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
        report = dict(protocol=__doc__,detector=models.provenance,detector_config=models.detector_config,
                      intended_enrolled_ids=args.enrolled_ids,coverage=coverage,
                      warning='SG3 evaluation measures accepted probes only; count detection/quality failures in end-to-end FNIR. No FAR claim with one subject.',
                      rejected_enrollment=[r['student_id'] for r in coverage if r['phase']=='enrollment' and not r['accepted']])
        (out/'coverage.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        if report['rejected_enrollment']:
            raise ValueError('Enrollment quality failed; intended subjects were not silently removed. See coverage.json')
        print(json.dumps(dict(output=str(out),accepted={k:len(v) for k,v in manifests.items()},
                              unknown_test_probes=sum(r['student_id'] is None for r in manifests['test'])),indent=2))
    finally:
        models.close()


if __name__=='__main__':
    main()
