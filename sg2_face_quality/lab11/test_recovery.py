"""Geometry and failure-boundary checks for opt-in recovery; no identity fixtures."""
import tempfile
from pathlib import Path
import unittest
import cv2
import numpy as np
from sg2_face_quality.geometry import POSE_POINTS,TEMPLATE_112
from sg2_face_quality.recovery import (RecoveryProcessor,classroom_config,exposure_gamma,
    gamma_lut,plausible_landmarks)
from sg2_face_quality.quality import basic_metrics
from sg2_face_quality.pipeline import Pipeline
from sg2_face_quality.storage import ArtifactStore,load_artifact
from classroom_detector import nms_candidates


class FixedLandmarks:
    def __init__(self,points):self.points=points
    def extract(self,*_):return self.points


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.image=np.random.default_rng(75).integers(45,200,(480,640,3),dtype=np.uint8)
        self.face={'bbox':[240.,150.,160.,180.],'confidence':.95}

    def projected(self,yaw=0,pitch=0,roll=0):
        x,y,z=np.deg2rad([pitch,yaw,roll])
        rx=np.array([[1,0,0],[0,np.cos(x),-np.sin(x)],[0,np.sin(x),np.cos(x)]])
        ry=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]])
        rz=np.array([[np.cos(z),-np.sin(z),0],[np.sin(z),np.cos(z),0],[0,0,1]])
        camera=np.array([[640,0,320],[0,640,240],[0,0,1]],float)
        return cv2.projectPoints(POSE_POINTS,cv2.Rodrigues(rz@ry@rx)[0],np.array([0.,0.,400.]),camera,None)[0].reshape(-1,2)

    def test_moderate_yaw_is_aligned_and_not_claimed_frontalized(self):
        p=RecoveryProcessor(landmarker=FixedLandmarks(self.projected(yaw=50)))
        result,pair,_=p.process_face(self.image,self.face,0)
        self.assertTrue(result['accepted'],result['rejection_reasons'])
        self.assertIsNotNone(pair)
        self.assertTrue(p.last_diagnostics['warnings'])

    def test_pitch_and_roll_are_actually_aligned_before_decision(self):
        for kwargs in ({'pitch':40},{'roll':40}):
            with self.subTest(**kwargs):
                p=RecoveryProcessor(landmarker=FixedLandmarks(self.projected(**kwargs)))
                result,pair,_=p.process_face(self.image,self.face,0)
                self.assertTrue(result['accepted'],result['rejection_reasons'])
                self.assertTrue(p.last_diagnostics['alignment_attempted'])
                self.assertEqual(pair[1].shape,(3,112,112))

    def test_severe_yaw_gets_preview_but_no_sg03_tensor(self):
        p=RecoveryProcessor(landmarker=FixedLandmarks(self.projected(yaw=70)))
        result,pair,_=p.process_face(self.image,self.face,0)
        self.assertFalse(result['accepted'])
        self.assertIn('pose_yaw',result['rejection_reasons'])
        self.assertIsNone(pair)
        self.assertIsNotNone(p.last_preview)
        self.assertTrue(p.last_diagnostics['preview_only'])

    def test_small_native_box_stays_rejected_even_with_valid_landmarks(self):
        p=RecoveryProcessor(landmarker=FixedLandmarks(None))
        face={'bbox':[0.,0.,28.,31.],'confidence':.99}
        points=TEMPLATE_112*.2
        result,pair,_=p.process_face(self.image,face,0,detector_points=points)
        self.assertIn('too_small',result['rejection_reasons'])
        self.assertIsNone(pair)

    def test_blur_black_and_clipped_white_cannot_be_corrected_into_acceptance(self):
        for value,reason in [(0,'underexposed'),(255,'overexposed'),(100,'blur')]:
            p=RecoveryProcessor(landmarker=FixedLandmarks(None))
            result,pair,_=p.process_face(np.full_like(self.image,value),self.face,0)
            self.assertIn(reason,result['rejection_reasons'])
            self.assertIsNone(pair)
            self.assertEqual(p.last_diagnostics['gamma'],1)

    def test_gamma_corrects_moderate_dark_and_bright_but_keeps_original_metrics(self):
        for low,high in ((5,75),(185,255)):
            image=np.random.default_rng(76).integers(low,high,(480,640,3),dtype=np.uint8)
            p=RecoveryProcessor(landmarker=FixedLandmarks(self.projected()))
            original=image.copy()
            result,pair,_=p.process_face(image,self.face,0)
            self.assertTrue(result['accepted'],result['rejection_reasons'])
            self.assertNotEqual(p.last_diagnostics['gamma'],1)
            self.assertAlmostEqual(result['metrics']['mean_intensity'],basic_metrics(image[150:330,240:400])['mean_intensity'])
            raw=cv2.warpAffine(image,np.array(result['alignment']['matrix']),(112,112))
            expected=cv2.LUT(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),gamma_lut(p.last_diagnostics['gamma']))
            np.testing.assert_array_equal(pair[0],expected)
            np.testing.assert_allclose(pair[1],(expected.astype(np.float32)-127.5).transpose(2,0,1)/127.5,atol=1e-7)
            np.testing.assert_array_equal(image,original)

    def test_degenerate_swapped_and_offface_points_fail_validation(self):
        for points in (np.ones((5,2)),TEMPLATE_112+1000,self.projected()[[1,0,2,3,4]]):
            self.assertFalse(plausible_landmarks(points,self.face['bbox'],self.image.shape))

    def test_missing_landmarks_has_explicit_reason_no_fake_tensor(self):
        p=RecoveryProcessor(landmarker=FixedLandmarks(None))
        result,pair,_=p.process_face(self.image,self.face,0)
        self.assertIn('landmarks_unavailable',result['rejection_reasons'])
        self.assertIsNone(pair)

    def test_nms_preserves_original_coordinates_and_deduplicates_overlaps(self):
        a={'bbox':[100,50,40,60],'confidence':.9}
        b={'bbox':[101,51,40,60],'confidence':.8}
        c={'bbox':[200,50,40,60],'confidence':.85}
        selected=nms_candidates([b,c,a])
        self.assertEqual(len(selected),2)
        self.assertIn(a,selected)
        self.assertNotIn(b,selected)

    def test_pipeline_v1_contract_and_saved_corrected_tensor(self):
        from adapter import source_message
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            image=np.random.default_rng(77).integers(5,75,(480,640,3),dtype=np.uint8)
            processor=RecoveryProcessor(landmarker=FixedLandmarks(self.projected()))
            store=ArtifactStore(root/'faces',archive=True)
            pipeline=Pipeline(processor,store,root)
            result=pipeline.process(source_message(image,[self.face],0,root/'source.npy'))
            self.assertTrue(result['faces'][0]['accepted'])
            tensor=load_artifact(result['faces'][0]['tensor'],root/'faces')
            self.assertEqual(tensor.dtype,np.float32)
            self.assertTrue(np.isfinite(tensor).all())
            store.close()


if __name__=='__main__':unittest.main()
