"""Real SG1/2/3 checks on SCface public examples and stratified FER test images.

SCface's public subset has ONE subject. FER has no identity ground truth.
Neither can establish multi-student false-acceptance rates or classroom accuracy.
The 1080p canvas preserves each surveillance crop's original pixels/size.
"""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.models import Models
from sg2_face_quality.storage import load_artifact
from sg3_recognition.gallery import enroll, Gallery
from sg3_recognition.pipeline import Pipeline as RecognitionPipeline
from sg3_recognition.config import RecognitionConfig
from sg5_attendance import AttendanceEngine


def canvas(image):
    if image.shape[0] > 1080 or image.shape[1] > 1920:
        scale = min(1080/image.shape[0], 1920/image.shape[1])
        image = cv2.resize(image, (round(image.shape[1]*scale),round(image.shape[0]*scale)), interpolation=cv2.INTER_AREA)
    result = np.full((1080,1920,3),90,np.uint8)
    h,w = image.shape[:2]
    result[(1080-h)//2:(1080-h)//2+h,(1920-w)//2:(1920-w)//2+w] = image
    return result


def enroll_reference(directory, source):
    gallery_path = directory/'gallery.sqlite'
    model = Models(directory/'enrollment',detector='yunet')
    try:
        a,b = model.detect_and_filter(cv2.imread(str(source)),0,0,'reference')
        if len(b['faces']) != 1 or not b['faces'][0]['accepted']:
            raise ValueError('SCface reference not accepted: '+str([f['rejection_reasons'] for f in b['faces']]))
        vector = model.embedder.embed(load_artifact(b['faces'][0]['tensor'],model.faces.root)[None])[0]
        enroll(gallery_path,model.embedder.profile,[('SCFACE-001','frontal',vector,hashlib.sha256(source.read_bytes()).hexdigest())])
        return gallery_path
    finally:
        model.close()


def run_images(directory, gallery, samples, detector, legacy_blur=False):
    models = Models(directory/'leases',gallery,detector=detector)
    if legacy_blur:
        models.quality.processor.config = replace(models.quality.processor.config,max_blur_side=0)
        if detector == 'scrfd':
            models.detector.config = replace(models.detector.config,large_face_fallback_side=0)
            models.detector_config = asdict(models.detector.config)
    records = []
    try:
        for i,(name,image,label,context) in enumerate(samples):
            start = time.perf_counter()
            a,b = models.detect_and_filter(image,i,i*100,'dataset-images')
            c,audit = models.recognition.process(b)
            assert len(a['faces']) == len(b['faces']) == len(c['detections'])
            for face, detection in zip(b['faces'],c['detections']):
                assert face['bbox'] == list(detection['bbox'].values())
                assert face['quality'] == detection['quality']
                if not face['accepted']:
                    assert detection['student_id'] is None and 'appearance' not in detection
            records.append(dict(file=name,label=label,context=context,dimensions=[image.shape[1],image.shape[0]],
                                detections=len(a['faces']),sg1_ms=a['inference_ms'],sg2_ms=b['processing_ms'],
                                sg3_ms=audit['processing_ms'],elapsed_ms=(time.perf_counter()-start)*1000,
                                faces=audit['faces']))
        rejects = Counter(reason for r in records for f in r['faces'] for reason in f['sg2_rejection_reasons'])
        accepted = sum(f['sg2_accepted'] for r in records for f in r['faces'])
        known = [r for r in records if r['label'] is not None]
        return dict(detector=models.provenance,detector_config=models.detector_config,
                    quality_config=asdict(models.quality.processor.config),recognition_config=asdict(RecognitionConfig()),
                    gallery_digest=models.gallery.digest,images=len(records),images_with_detection=sum(r['detections']>0 for r in records),
                    detections=sum(r['detections'] for r in records),accepted_faces=accepted,rejections=dict(rejects),
                    known_images=len(known),known_images_correctly_identified=sum(any(f.get('student_id')==r['label'] for f in r['faces']) for r in known),
                    sg1_median_ms=float(np.median([r['sg1_ms'] for r in records])),records=records)
    finally:
        models.close()


def temporal(directory, gallery, image_path, detector):
    """Repeat a real independent probe to verify interfaces/evidence, not accuracy."""
    directory.mkdir(parents=True,exist_ok=True)
    models = Models(directory/'leases',gallery,detector=detector)
    engine = AttendanceEngine(directory/'attendance.sqlite',{'SCFACE-001':'SCface public subject 001'},
                              gallery_digest=models.gallery.digest,label='Repeated still integration fixture')
    process = subprocess.Popen([str(ROOT/'build/attendance_tracker.exe'),'replay','--config',
                                str(ROOT/'modules/sg4_tracking/config/default.json')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE,text=True,creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
    image = canvas(cv2.imread(str(image_path)))
    counts = Counter()
    try:
        for i in range(180):
            a,b = models.detect_and_filter(image,i,round(i*1000/30),'real-image-temporal-fixture')
            c,audit = models.recognition.process(b)
            process.stdin.write(json.dumps(c)+'\n'); process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(process.stderr.read())
            d = json.loads(line)
            assert all(d[k] == a[k] for k in ('frame_id','timestamp_ms','stream_id'))
            engine.ingest(d)
            counts.update(sg1_frames=1,sg2_frames=1,sg3_frames=1,sg4_frames=1,sg5_frames=1,
                          recognized=sum(f['status']=='known' for f in audit['faces']))
        attendance = list(engine.students.values())
        engine.finalize('completed')
        report = dict(scope='Repeated real still, synthetic temporal persistence; NOT independent video accuracy',
                      detector=detector,probe_file=image_path.name,counts=dict(counts),attendance=attendance)
        (directory/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        return report
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
        engine.close(); models.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',default='faces')
    parser.add_argument('--fer-per-class',type=int,default=70)
    parser.add_argument('--skip-temporal',action='store_true')
    args = parser.parse_args()
    output = ROOT/'benchmarks/output'/args.tag
    output.mkdir(parents=True,exist_ok=True)
    sc = ROOT/'benchmarks/data/scface_public'
    gallery = enroll_reference(output,sc/'001_frontal.jpg')
    samples = [(p.name,cv2.imread(str(p)),'SCFACE-001','native_crop') for p in sorted(sc.glob('*.jpg')) if p.name!='001_frontal.jpg']
    surveillance = [(p.name,canvas(cv2.imread(str(p))),'SCFACE-001','1080p_canvas') for p in sorted(sc.glob('001_cam[1-7]_*.jpg'))]
    fer = []
    with zipfile.ZipFile(ROOT/'benchmarks/data/FER2013.zip') as z:
        groups = {}
        for n in z.namelist():
            if n.startswith('test/') and n.endswith('.jpg'):
                groups.setdefault(n.split('/')[1],[]).append(n)
        rng = np.random.default_rng(20261004)
        for expression,names in sorted(groups.items()):
            for n in sorted(rng.choice(sorted(names),size=min(args.fer_per_class,len(names)),replace=False)):
                im = cv2.imdecode(np.frombuffer(z.read(n),np.uint8),cv2.IMREAD_COLOR)
                fer.append((n,im,None,'expression_only_'+expression))
    report = dict(scope='SCface public ONE-subject checks; FER expression-only stress, NO FER identity accuracy',
                  reference='001_frontal.jpg',probe_files_disjoint_from_reference=True,results=[])
    for detector in ('yunet','scrfd'):
        for legacy in (True,False):
            name = f'{detector}-'+('legacy-blur' if legacy else 'improved')
            result = run_images(output/name,gallery,samples+surveillance,detector,legacy)
            result.update(dataset='SCface-public',legacy_blur=legacy)
            report['results'].append(result)
            print(name,json.dumps({k:result[k] for k in ('images','images_with_detection','accepted_faces','known_images_correctly_identified','rejections')}),flush=True)
        result = run_images(output/f'{detector}-fer',gallery,fer,detector)
        result['dataset'] = 'FER2013-Kaggle-test-stratified'
        report['results'].append(result)
        print(detector,'FER',result['images'],result['images_with_detection'],result['accepted_faces'],flush=True)
        (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if not args.skip_temporal:
        report['temporal'] = [temporal(output/f'temporal-{name}-{probe}',gallery,sc/f'{probe}.jpg',name)
                              for name in ('yunet','scrfd') for probe in ('001_F','001_L1')]
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
