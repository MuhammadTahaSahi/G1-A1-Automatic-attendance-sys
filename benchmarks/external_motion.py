"""KITTI MOTS box-motion experiments and a MathWorks File Exchange ball proxy.

These are local geometry experiments, NOT official segmentation leaderboard
scores. KITTI pedestrian masks become tight COCO boxes. The ball has no manual
ground truth; a foreground proxy supplies only visible-position checks.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
from pycocotools import mask as masks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.tracking import messages, replay, score
from sg5_attendance import AttendanceEngine


def kitti_sequence(sequence):
    with zipfile.ZipFile(ROOT/'benchmarks/data/instances_txt.zip') as z:
        lines = [line.split(' ',5) for line in z.read(f'instances_txt/{sequence}.txt').decode().splitlines() if line.strip()]
    length = max(int(line[0]) for line in lines)+1
    rows = []
    for f,identity,cls,height,width,rle in lines:
        if cls != '2':
            continue
        bbox = masks.toBbox({'size':[int(height),int(width)],'counts':rle.encode('ascii')})
        rows.append([int(f)+1,int(identity),*map(float,bbox),1,1,1])
    return np.asarray(rows).reshape(-1,9),length


def ball_proxy():
    with zipfile.ZipFile(ROOT/'benchmarks/data/mathworks_ball.zip') as z:
        path = ROOT/'benchmarks/data/ball2.mp4'
        path.write_bytes(z.read('Kalman Filter demo for Ball tracking/ball2.mp4'))
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    images = []
    while True:
        ok,image = capture.read()
        if not ok:
            break
        images.append(cv2.rotate(image,cv2.ROTATE_90_CLOCKWISE))
    capture.release()
    background = cv2.cvtColor(images[0],cv2.COLOR_BGR2GRAY)
    rows = []
    for i,image in enumerate(images):
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        # Derived from the author's foreground subtraction/ROI, without copying
        # the supplied filter's predictions into SG4 or calling them ground truth.
        delta = cv2.subtract(gray,background)
        mask = np.zeros_like(gray)
        mask[554:1198,92:440] = (delta[554:1198,92:440] > 10).astype(np.uint8)*255
        n,labels,stats,centroids = cv2.connectedComponentsWithStats(mask)
        eligible = [j for j in range(1,n) if 500 <= stats[j,4] <= 12000 and 200 < centroids[j,0] < 400]
        if eligible:
            j = max(eligible,key=lambda x: stats[x,4])
            x,y,w,h,_ = stats[j]
            cx,cy = centroids[j]
            # The author's filter measures centroid, not segmentation size.
            rows.append([i+1,1,cx-25,cy-25,50,50,1,1,1])
            cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),2)
        if i in (15,20,25,30,35,40):
            cv2.imwrite(str(ROOT/f'benchmarks/output/ball_proxy_{i:02}.jpg'),image)
    if len(rows) < 5:
        raise ValueError('Ball proxy failed; an empty stream is not a valid tracking test')
    return np.asarray(rows).reshape(-1,9),fps,len(images)


def no_attendance(outputs,path):
    engine = AttendanceEngine(path,{'UNOBSERVED':'No recognition supplied'})
    try:
        for row in outputs:
            engine.ingest(row)
        assert not any(student['present'] for student in engine.students.values())
        engine.finalize('completed')
        return dict(processed_frames=len(outputs),present_count=0)
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',default='external_motion')
    args = parser.parse_args()
    out = ROOT/'benchmarks/output'/args.tag
    out.mkdir(parents=True,exist_ok=True)
    scenarios = [('KITTI-MOTS-'+seq,*kitti_sequence(seq),10.) for seq in ('0002','0013','0016','0019')]
    gt,fps,length = ball_proxy()
    scenarios.append(('MathWorks-FileExchange-ball-proxy',gt,length,fps))
    results = []
    for name,gt,length,fps in scenarios:
        for scenario in ('oracle','stress'):
            inputs,omitted = messages(gt,np.empty((0,10)),fps,length,scenario)
            for variant,binary in [('baseline',ROOT/'benchmarks/bin/attendance_tracker_baseline.exe'),
                                   ('improved',ROOT/'build/attendance_tracker.exe')]:
                directory = out/f'{name}-{scenario}-{variant}'
                outputs,elapsed = replay(binary,inputs,directory)
                result = score(gt,outputs,directory,'MOT16')
                result.update(dataset=name,variant=variant,scenario=scenario,frames=length,fps=fps,
                              input_boxes=sum(len(f['detections']) for f in inputs),withheld=omitted,
                              protocol='derived pedestrian mask boxes; appearance/identity disabled' if name.startswith('KITTI') else
                              'automatic visible foreground proxy; no annotated truth; falling paper ball, not the MathWorks rolling-ball example',
                              elapsed_seconds=elapsed)
                if variant=='improved':
                    result['sg5'] = no_attendance(outputs,directory/'attendance.sqlite')
                results.append(result)
                print(json.dumps({k:result[k] for k in ('dataset','variant','scenario','MOTA','IDF1','ID_switches','input_boxes')}),flush=True)
                (out/'report.json').write_text(json.dumps(results,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
