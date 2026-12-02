"""Evaluate a local Roboflow COCO face export without uploading any images.

Explicitly declare which categories are faces. Category names are never used to
enroll identities. Test/valid data are scored; augmented training data are not.
Exact and Roboflow filename-group overlaps are reported across export splits.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time
import cv2
from sg1_face_detection.detector import YuNetDetector
from sg1_face_detection.scrfd import ScrfdDetector
from benchmarks.wider_detection import PROFILES,score_image,summarize

ROOT = Path(__file__).resolve().parents[1]


def load(annotation,category_ids=None,all_categories_are_faces=False):
    annotation = Path(annotation).resolve()
    data = json.loads(annotation.read_text(encoding='utf-8'))
    categories = {c['id']:c['name'] for c in data['categories']}
    if not all_categories_are_faces and not category_ids:
        raise ValueError('Declare face category IDs or --all-categories-are-faces')
    selected = set(categories) if all_categories_are_faces else set(category_ids)
    if not selected<=set(categories):
        raise ValueError('Unknown category ID')
    images = {}; rows = {}
    for image in data['images']:
        path = (annotation.parent/image['file_name']).resolve()
        if not path.is_relative_to(annotation.parent) or not path.is_file():
            raise ValueError('Image missing or outside COCO export folder')
        if image['id'] in images:
            raise ValueError('Duplicate COCO image ID')
        group = image.get('extra',{}).get('name',Path(image['file_name']).name.split('.rf.')[0])
        images[image['id']] = dict(file=path,declared_size=[image['width'],image['height']],source_group=group.casefold())
        rows[image['id']] = []
    for item in data['annotations']:
        if item['image_id'] not in images:
            raise ValueError('Annotation references an absent image')
        if item['category_id'] not in selected:
            continue
        box = item['bbox']
        if len(box)!=4 or not all(isinstance(n,(int,float)) and math.isfinite(n) for n in box) or min(box[2:])<=0:
            raise ValueError('Invalid COCO face box')
        rows[item['image_id']].append(list(box)+[0,0,0,int(bool(item.get('iscrowd',False))),0,0])
    return images,rows,categories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--split',choices=['test','valid'],default='test')
    parser.add_argument('--category-ids',type=int,nargs='+')
    parser.add_argument('--all-categories-are-faces',action='store_true')
    parser.add_argument('--exclude-shared-source-groups',action='store_true',
                        help='Exclude test/valid images sharing source names or exact bytes with another split')
    parser.add_argument('--tag',default='roboflow_classroom')
    args = parser.parse_args()
    root = args.root.resolve()
    annotation = root/args.split/'_annotations.coco.json'
    images,rows,categories = load(annotation,args.category_ids,args.all_categories_are_faces)
    groups = {}; all_sha = {}; split_hashes = {}
    for split in ('train','valid','test'):
        path = root/split/'_annotations.coco.json'
        if path.exists():
            split_images,_,_ = load(path,args.category_ids,args.all_categories_are_faces)
            groups[split] = {n['source_group'] for n in split_images.values()}
            split_hashes[split] = set()
            for item in split_images.values():
                digest = hashlib.sha256(item['file'].read_bytes()).hexdigest()
                all_sha[str(item['file'].relative_to(root))] = digest
                split_hashes[split].add(digest)
    overlaps = {other:len(groups.get(args.split,set()) & names) for other,names in groups.items() if other!=args.split}
    byte_overlaps = {other:len(split_hashes[args.split] & hashes) for other,hashes in split_hashes.items() if other!=args.split}
    original_count = len(images)
    if args.exclude_shared_source_groups:
        other_groups = set().union(*(names for split,names in groups.items() if split!=args.split))
        other_hashes = set().union(*(hashes for split,hashes in split_hashes.items() if split!=args.split))
        images = {identity:item for identity,item in images.items()
                  if item['source_group'] not in other_groups and all_sha[str(item['file'].relative_to(root))] not in other_hashes}
    sha = {str(item['file'].relative_to(root)):all_sha[str(item['file'].relative_to(root))] for item in images.values()}
    report = dict(scope=__doc__,root=str(root),split=args.split,categories=categories,
                  camera_budget=[1920,1080],
                  source_hashes=sha,duplicate_source_bytes=len(sha)-len(set(sha.values())),
                  all_split_source_hashes=all_sha,
                  filename_groups_shared_with_other_splits=overlaps,
                  exact_bytes_shared_with_other_splits=byte_overlaps,
                  excluded_shared_source_images=original_count-len(images),
                  attributes='COCO supplies no WIDER pose/occlusion labels; these buckets are omitted',results=[])
    output = ROOT/'benchmarks/output'/args.tag
    output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    for profile in ('yunet_fast','yunet_960','scrfd'):
        kind,config = PROFILES[profile]
        detector = YuNetDetector(config=config) if kind=='yunet' else ScrfdDetector(config=config)
        records = []
        for identity,item in sorted(images.items()):
            image = cv2.imread(str(item['file']))
            if image is None or [image.shape[1],image.shape[0]]!=item['declared_size']:
                raise ValueError('Pixels disagree with COCO dimensions')
            h,w = image.shape[:2]
            scale = min(1,1920/w,1080/h)
            boxes = [row.copy() for row in rows[identity]]
            if scale<1:
                image = cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
                sx,sy = image.shape[1]/w,image.shape[0]/h
                for row in boxes:
                    row[:4] = [row[0]*sx,row[1]*sy,row[2]*sx,row[3]*sy]
            start = time.perf_counter()
            predictions = [f.to_dict() for f in detector.detect(image)]
            ms = (time.perf_counter()-start)*1000
            records.append(dict(file=str(item['file'].relative_to(root)),milliseconds=ms,
                                dimensions=[image.shape[1],image.shape[0]],
                                predictions=predictions,score=score_image(boxes,predictions)))
        (output/f'{profile}.json').write_text(json.dumps(records),encoding='utf-8')
        metrics = summarize(records)
        metrics['buckets'] = {name:value for name,value in metrics['buckets'].items()
                              if not name.startswith(('occlusion_','pose_'))}
        report['results'].append(dict(profile=profile,config=asdict(config),metrics=metrics))
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['results'],indent=2))


if __name__=='__main__':
    main()
