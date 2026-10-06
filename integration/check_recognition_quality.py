"""Diagnose user enrollment and quality gating, without the retired portrait demo.

Run from the project root: python -m integration.check_recognition_quality
Optional --live-frames 20 captures a bounded idle-camera diagnostic. It never
updates enrollment or the production attendance database; reports omit names,
embeddings and images. Enrollment self-checks are not held-out accuracy tests.
"""
import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import time
import urllib.request

import cv2
import numpy as np
from app.common import ROOT, atomic_json, read_json
from app.models import Models
from app.quality_profiles import resolve_quality


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,default=ROOT/'app/data/active_library.json')
    parser.add_argument('--session',type=Path,default=ROOT/'app/data/latest_session.json')
    parser.add_argument('--output',type=Path,default=ROOT/'integration/output/recognition_quality_2026_10_06/report.json')
    parser.add_argument('--live-frames',type=int,default=0)
    parser.add_argument('--max-photos',type=int,default=8)
    args=parser.parse_args()
    if not 0<=args.live_frames<=40:parser.error('--live-frames must be 0..40')
    if not 1<=args.max_photos<=32:parser.error('--max-photos must be 1..32')
    library,session=read_json(args.library),read_json(args.session)
    # Refuse the retired gallery even if an older manifest is supplied.
    if any(key in ('DEMO001','DEMO-001') for key in library['roster']):
        raise ValueError('Use an actual user enrollment gallery; portrait demos are retired')
    images=[]
    hashes=set()
    from app.enrollment import inventory
    _,all_photos,_=inventory(library['source_folder'])
    photos=all_photos[:args.max_photos]
    for i,(_,path) in enumerate(photos):
        image=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError('Unreadable enrollment photo')
        hashes.add(hashlib.sha256(str(image.shape).encode()+image.tobytes()).digest())
        images.append((f'enrollment_file_{i+1}',image))
    preview=read_json(Path(session['workspace'])/'preview.json')
    if preview:
        image=cv2.imdecode(np.frombuffer(base64.b64decode(preview['jpeg']),np.uint8),cv2.IMREAD_COLOR)
        images.extend([('saved_jpeg_preview',image),
                       ('strong_blur_control',cv2.GaussianBlur(image,(41,41),8)),
                       ('empty_control',np.zeros_like(image))])
    live_info={'requested':args.live_frames,'captured':0}
    if args.live_frames:
        with urllib.request.urlopen('http://127.0.0.1:8765/api/state',timeout=5) as response:
            state=json.load(response)
        if state['busy']:raise ValueError('Stop the active task before a camera diagnostic')
        settings=state['settings']
        from app.capture import open_camera,LatestCamera
        capture=reader=None
        try:
            capture,info=open_camera(settings.get('camera',0),settings.get('camera_resolution','1920x1080'),settings.get('camera_backend','auto'))
            reader=LatestCamera(capture)
            sequence=0
            deadline=time.monotonic()+15
            while live_info['captured']<args.live_frames and time.monotonic()<deadline:
                item=reader.next(sequence,timeout=2)
                if item is None:raise RuntimeError(reader.error or 'No camera frame')
                sequence,image,_=item
                images.append((f'live_{live_info["captured"]+1}',image))
                live_info['captured']+=1
                time.sleep(.08)
            live_info.update(source=info,width=image.shape[1],height=image.shape[0])
        except Exception as failure:
            live_info['error']=str(failure)
        finally:
            if reader:reader.close()
            elif capture is not None:capture.release()
    report={'scope':'SG1/SG2/SG3 Windows CPU diagnostic, enrollment self-checks and JPEG proxy; not held-out classroom accuracy',
            'original_session_status':read_json(Path(session['workspace'])/'status.json')['stages'],
            'enrollment_files':len(photos),'available_enrollment_files':len(all_photos),
            'distinct_decoded_enrollment_images':len(hashes),
            'live':live_info,'profiles':{}}
    for profile in ('standard','camera_tolerant'):
        with tempfile.TemporaryDirectory(prefix='user-recognition-quality-') as temp:
            models=Models(Path(temp),library['gallery'],detector='yunet',quality_config=resolve_quality({'quality_profile':profile}))
            results=[]
            try:
                for i,(kind,image) in enumerate(images):
                    _,sg2=models.detect_and_filter(image,i,i*100,'user-quality-diagnosis')
                    _,audit=models.recognition.process(sg2)
                    results.append({'input':kind,'detected':len(sg2['faces']),
                                    'faces':[{'accepted':f['accepted'],'blur_variance':f['metrics']['blur_variance'],
                                              'quality':f['quality'],'reasons':f['rejection_reasons'],
                                              'recognition':m['status'],'match_reason':m['reason'],'cosine':m['cosine']}
                                             for f,m in zip(sg2['faces'],audit['faces'])]})
                live_faces=[face for row in results if row['input'].startswith('live_') for face in row['faces']]
                report['profiles'][profile]={'min_blur_variance':models.quality.processor.config.min_blur_variance,
                                            'recognition_threshold':models.recognition.config.threshold,
                                            'recognition_margin':models.recognition.config.margin,
                                            'live_status_counts':dict(Counter(f['recognition'] for f in live_faces)),
                                            'results':results}
            finally:models.close()
    atomic_json(args.output,report)
    print(json.dumps({'report':str(args.output),'enrollment_files':len(photos),'distinct_images':len(hashes),
                      'live':live_info,'live_results':{key:value['live_status_counts'] for key,value in report['profiles'].items()}},indent=2))


if __name__=='__main__':main()
