"""Real SG1/SG2/SG3 data plus fault injection into handoff boundaries and C++ SG4.

This is integration test code only; production modules remain independent.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from jsonschema.exceptions import ValidationError
from sg1_face_detection.frames import FrameStore
from sg1_face_detection.protocol import make_message, validate_message
from sg1_face_detection.scrfd import ScrfdDetector
from sg2_face_quality.quality import QualityProcessor
from sg2_face_quality.pipeline import Pipeline as QualityPipeline
from sg2_face_quality.storage import ArtifactStore
from sg3_recognition.pipeline import Pipeline as RecognitionPipeline
from sg3_recognition.model import OnnxEmbedder
from sg3_recognition.config import RecognitionConfig
from sg3_recognition.gallery import Gallery, enroll
from audit_tracking import ROOT, replay


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args(); out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2); detector=ScrfdDetector(); processor=QualityProcessor()
    frame_store=FrameStore(out/'originals',archive=True); face_store=ArtifactStore(out/'faces',archive=True)
    quality=QualityPipeline(processor,face_store,frame_store.root); model=OnnxEmbedder()
    gallery=Gallery.load(ROOT/'modules/sg3_face_recognition/output/samples/demo_gallery.sqlite',model.profile)
    original=cv2.imread(str(ROOT/'modules/sg1_face_detection/output/samples/lena.jpg')); faces=detector.detect(original)
    assert len(faces)==1
    source=make_message(stream_id='boundary-audit',frame_id=0,timestamp_ms=0,
        frame=frame_store.put(original,0),faces=faces,detector={'name':'scrfd','model_sha256':None,'score_threshold':.5},inference_ms=0.)
    good=quality.process(source); assert good['faces'][0]['accepted']
    records=[]; outputs=[]
    def recognition(message, database=gallery):
        return RecognitionPipeline(model,database,RecognitionConfig(),face_store.root).process(message)
    def case(name,body):
        try: detail=body() or {}; value=dict(name=name,status='passed',**detail)
        except Exception as e: value=dict(name=name,status='failed',error=str(e))
        records.append(value); print(json.dumps(value),flush=True)
    def require_skip(message,reason):
        wire,audit=recognition(message)
        assert len(wire['detections'])==len(message['faces'])
        for d,a,f in zip(wire['detections'],audit['faces'],message['faces']):
            assert d['student_id'] is None and d['similarity']==0 and 'appearance' not in d
            assert a['status']=='skipped' and a['reason']==reason
            assert list(d['bbox'].values())==f['bbox'] and d['quality']==f['quality']
        outputs.append(wire)
    def known():
        wire,audit=recognition(good); d=wire['detections'][0]
        assert d['student_id']=='DEMO-001' and d['similarity']>=RecognitionConfig().threshold and len(d['appearance'])==512,d
        assert abs(np.linalg.norm(d['appearance'])-1)<1e-5
        outputs.append(wire); return {'cosine':d['similarity']}
    case('actual_scrfd_quality_embedding_known',known)
    def blank():
        image=np.zeros_like(original); empty_faces=detector.detect(image); assert not empty_faces
        message=copy.deepcopy(source); message['frame']=frame_store.put(image,1).to_dict(); message['faces']=[]
        second=quality.process(message); wire,_=recognition(second); assert wire['detections']==[]; outputs.append(wire)
    case('actual_blank_image_no_ghost',blank)
    def source_unavailable(expired):
        message=copy.deepcopy(source)
        if expired: message['frame']['expires_at_unix_ms']=round(time.time()*1000)-1
        else: message['frame']['path']=str(frame_store.root/'missing.npy')
        second=quality.process(message)
        assert second['input_status']=='frame_unavailable' and second['faces'][0]['quality']==0
        require_skip(second,'quality_rejected')
    case('expired_source_preserves_box_skips_identity',lambda:source_unavailable(True))
    case('missing_source_preserves_box_skips_identity',lambda:source_unavailable(False))
    def bad_tensor(change,expected=None):
        message=copy.deepcopy(good); change(message['faces'][0]['tensor'])
        if expected: require_skip(message,expected)
        else:
            try: recognition(message)
            except (ValueError,TypeError,ValidationError): return
            raise AssertionError('Malformed tensor accepted')
    case('expired_normalized_tensor_is_null',lambda:bad_tensor(lambda d:d.update(expires_at_unix_ms=round(time.time()*1000)-1),'tensor_unavailable'))
    case('missing_normalized_tensor_is_null',lambda:bad_tensor(lambda d:d.update(path=str(face_store.root/'missing.npy')),'tensor_unavailable'))
    case('outside_artifact_root_rejected',lambda:bad_tensor(lambda d:d.update(path=str(out/'outside.npy'))))
    case('tensor_descriptor_wrong_dtype_rejected',lambda:bad_tensor(lambda d:d.update(dtype='uint8')))
    saved=np.load(good['faces'][0]['tensor']['path'],allow_pickle=False)
    for label,data in [('nan',np.full_like(saved,np.nan)),('wrong_shape',saved[:1]),('wrong_content_dtype',saved.astype(np.float64)),('out_of_range',saved*0+10)]:
        path=face_store.root/f'{label}.npy'; np.save(path,data)
        case(f'{label}_tensor_rejected',lambda path=path:bad_tensor(lambda d:d.update(path=str(path))))
    def mismatch():
        m=copy.deepcopy(good); m['normalization']['mean']=[0.,0.,0.]
        try: recognition(m)
        except ValueError: return
        raise AssertionError('Normalization mismatch accepted')
    case('normalization_profile_mismatch_rejected',mismatch)
    def mock():
        m=copy.deepcopy(good); m['processor'].update(mode='mock',landmark_model=None,model_sha256=None); m['source_frame']=None
        require_skip(m,'mock_input_blocked')
    case('mock_quality_cannot_create_identity',mock)
    def empty_gallery():
        db=out/'empty_gallery.sqlite'; enroll(db,model.profile,[])
        wire,_=recognition(good,Gallery.load(db,model.profile)); d=wire['detections'][0]
        assert d['student_id']=='UNKNOWN' and d['similarity']==0 and len(d['appearance'])==512
        outputs.append(wire)
    case('empty_gallery_open_set_rejection',empty_gallery)
    def ambiguous_gallery():
        vector=model.embed(saved[None])[0]; db=out/'ambiguous_gallery.sqlite'
        enroll(db,model.profile,[(name,'fixture',vector,'a'*64) for name in ('DEMO-A','DEMO-B')])
        wire,audit=recognition(good,Gallery.load(db,model.profile))
        assert wire['detections'][0]['student_id']=='UNKNOWN' and audit['faces'][0]['margin']==0
        outputs.append(wire)
    case('ambiguous_two_student_gallery_rejected',ambiguous_gallery)
    def originals_wrong_dtype():
        path=frame_store.root/'wrong.npy'; np.save(path,original.astype(np.float32))
        m=copy.deepcopy(source); m['frame']['path']=str(path)
        try: quality.process(m)
        except ValueError: return
        raise AssertionError('Bad original type accepted')
    case('original_frame_dtype_mismatch_rejected',originals_wrong_dtype)
    def original_bbox():
        m=copy.deepcopy(source); m['faces'][0]['bbox']=[500,500,50,50]
        try: validate_message(m)
        except ValueError: return
        raise AssertionError('Out of frame box accepted')
    case('original_coordinates_outside_image_rejected',original_bbox)
    def downstream():
        # Separate sessions prevent deliberately repeated frame IDs affecting state.
        for i,wire in enumerate(outputs):
            values=replay(ROOT/'build/attendance_tracker.exe',[wire],out/f'cpp_case_{i:02}')
            assert len(values[0]['tracks'])==len(wire['detections'])
            assert all(t['student_id'] is None and t['frames_seen']==1 for t in values[0]['tracks'])
        return {'wire_cases':len(outputs)}
    case('all_safe_outputs_consumed_by_cpp_sg4',downstream)
    report=dict(cases=records,passed=sum(r['status']=='passed' for r in records),failed=sum(r['status']=='failed' for r in records),
                scope='Real local models on a public demo portrait, injected boundary faults and C++ consumption; no enrollment/accuracy certification')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    frame_store.close(); face_store.close(); return int(report['failed']>0)


if __name__=='__main__':sys.exit(main())
