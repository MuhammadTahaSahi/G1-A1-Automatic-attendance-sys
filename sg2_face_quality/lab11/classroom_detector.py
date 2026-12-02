"""Optional multi-scale detector adapter for SG02 evaluation, not team SG01.

Keep the 960-pixel baseline, then inspect four overlapping native-resolution
tiles. Never enlarge the boxes used for quality or use interpolated dimensions.
Additional boxes are hypotheses until manually labeled, not measured recall.
"""
import time
import cv2
import numpy as np
from sg2_face_quality.geometry import box_iou
from sg2_face_quality.model import DEFAULT_MODEL


def nms_candidates(candidates, threshold=.35):
    remaining = sorted(candidates,key=lambda item:item['confidence'],reverse=True)
    selected = []
    for candidate in remaining:
        if all(box_iou(candidate['bbox'],other['bbox']) < threshold for other in selected):
            selected.append(candidate)
    return sorted(selected,key=lambda face:face['bbox'][2]*face['bbox'][3],reverse=True)


class ClassroomDetector:
    def __init__(self, threshold=.7, tiled=True):
        self.threshold, self.tiled = threshold,tiled
        self.net = cv2.FaceDetectorYN.create(str(DEFAULT_MODEL),'',(320,320),threshold,.3,1000)
        self.last_passes = []

    def _pass(self,image,offset,max_side,name):
        h,w = image.shape[:2]
        scale = min(1.,max_side/max(h,w))
        rw,rh = max(1,round(w*scale)),max(1,round(h*scale))
        small = cv2.resize(image,(rw,rh),interpolation=cv2.INTER_AREA) if scale < 1 else image
        self.net.setInputSize((rw,rh))
        tick = time.perf_counter()
        rows = self.net.detect(small)[1]
        self.last_passes.append({'pass':name,'input_size':[rw,rh],
                                'forward_ms':(time.perf_counter()-tick)*1000})
        candidates=[]
        for row in rows if rows is not None else []:
            x,y,bw,bh = [float(v) for v in row[:4]]
            low = np.maximum([0,0],[x*w/rw,y*h/rh])
            high = np.minimum([w,h],[(x+bw)*w/rw,(y+bh)*h/rh])
            # Suppress a tile-edge truncation; an overlapping tile or full view
            # must supply the complete candidate instead.
            if name != 'full960' and (x < 2 or y < 2 or x+bw > rw-2 or y+bh > rh-2):
                continue
            if np.any(high <= low):
                continue
            points = row[4:14].reshape(5,2).astype(float) * [w/rw,h/rh] + offset
            candidates.append({'bbox':[*(low+offset),*(high-low)],
                               'confidence':float(row[14]),'landmarks':points.tolist(),
                               'detection_pass':name})
        return candidates

    def detect(self,image):
        h,w = image.shape[:2]
        tick = time.perf_counter()
        self.last_passes=[]
        candidates=self._pass(image,np.array([0,0]),960,'full960')
        if self.tiled:
            # Each tile covers 60% of each image axis; 20% axis overlap.
            tw,th = round(.6*w),round(.6*h)
            for row,y in enumerate((0,h-th)):
                for col,x in enumerate((0,w-tw)):
                    candidates.extend(self._pass(image[y:y+th,x:x+tw],np.array([x,y]),1536,f'tile{row}{col}'))
        return nms_candidates(candidates),(time.perf_counter()-tick)*1000
