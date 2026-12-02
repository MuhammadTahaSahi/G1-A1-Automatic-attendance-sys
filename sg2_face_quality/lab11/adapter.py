"""Real YuNet upstream demo adapter. This is not the team's unavailable SG1 module."""
from pathlib import Path
import time
import cv2
import numpy as np
from sg2_face_quality.model import DEFAULT_MODEL, MODEL_SHA256


class Detector:
    def __init__(self, max_side=960, threshold=.7):
        self.max_side, self.threshold = max_side, threshold
        self.net = cv2.FaceDetectorYN.create(str(DEFAULT_MODEL), '', (320,320), threshold, .3, 1000)

    def detect(self, image):
        h,w = image.shape[:2]
        scale = min(1., self.max_side/max(h,w))
        small = cv2.resize(image, (round(w*scale),round(h*scale)), interpolation=cv2.INTER_AREA) if scale<1 else image
        rh,rw = small.shape[:2]
        self.net.setInputSize((rw,rh))
        started = time.perf_counter()
        rows = self.net.detect(small)[1]
        elapsed = (time.perf_counter()-started)*1000
        faces=[]
        for row in rows if rows is not None else []:
            x,y,bw,bh = [float(v) for v in row[:4]]
            x0,y0 = max(0.,x*w/rw),max(0.,y*h/rh)
            x1,y1 = min(float(w),(x+bw)*w/rw),min(float(h),(y+bh)*h/rh)
            if x1>x0 and y1>y0:
                faces.append({'bbox':[x0,y0,x1-x0,y1-y0], 'confidence':float(row[14])})
        faces.sort(key=lambda f:f['bbox'][2]*f['bbox'][3],reverse=True)
        return faces,elapsed


def source_message(image, faces, frame_id, frame_path, inference_ms=0., stream='student-photos-v1'):
    frame_path=Path(frame_path).resolve()
    frame_path.parent.mkdir(parents=True,exist_ok=True)
    np.save(frame_path,image,allow_pickle=False)
    return {'schema_version':1,'module':'SG1','stream_id':stream,'frame_id':frame_id,
            'timestamp_ms':frame_id*100,'frame':{'path':str(frame_path),'format':'npy',
            'dtype':'uint8','color_space':'BGR','width':image.shape[1],'height':image.shape[0],
            'expires_at_unix_ms':None}, 'faces':faces,
            'detector':{'name':'yunet','model_sha256':MODEL_SHA256,'score_threshold':.7},
            'inference_ms':inference_ms}
