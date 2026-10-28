import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest
import numpy as np
from sg3_recognition.config import RecognitionConfig
from sg3_recognition.evaluation import evaluate, calibrate, wilson_upper
from sg3_recognition.gallery import Gallery, enroll, remove_student, valid_id
from sg3_recognition.model import default_profile, normalized_rows, rgb_tensor, OnnxEmbedder, DEFAULT_MODEL, RAW_SHA256
from sg3_recognition.pipeline import Pipeline, mock_frame
from sg3_recognition.protocol import validate_output, StreamOrder
from sg3_recognition.storage import load_tensor, TensorUnavailable

ROOT = Path(__file__).resolve().parents[1]


def vector(index):
    v=np.zeros(512,np.float32);v[index]=1;return v


class FakeEmbedder:
    profile = default_profile()
    backend = 'test_fixture'
    def __init__(self): self.calls=[]
    def embed(self,tensors):
        self.calls.append(len(tensors))
        return np.stack([vector(0) if t.mean()>0 else vector(1) for t in tensors])


def source_message(root,accepted=True,expiry=None,mock=False,value=.25):
    p=root/'tensor.npy';np.save(p,np.full((3,112,112),value,np.float32))
    artifact={'path':str(p.resolve()),'format':'npy','dtype':'float32','shape':[3,112,112],'layout':'CHW','color_space':'RGB','expires_at_unix_ms':expiry}
    rgb={**artifact,'path':str((root/'rgb.npy').resolve()),'dtype':'uint8','shape':[112,112,3],'layout':'HWC'}
    face={'face_index':7,'bbox':[2.25,3.5,80.25,90.5],'roi_bbox':[2,3,81,91], 'detection_confidence':.91,'quality':.77,
          'accepted':accepted,'rejection_reasons':[] if accepted else ['blur'],
          'metrics':{'blur_variance':100.,'mean_intensity':120.,'dark_fraction':0.,'bright_fraction':0.,'width':81,'height':91},
          'score_components':{'blur':.8,'illumination':.8,'pose':1.,'size':1.},
          'pose':{'yaw_deg':0.,'pitch_deg':0.,'roll_deg':0.,'reprojection_error_ratio':.01,'intrinsics_source':'assumed','method':'generic_5point_sqpnp'},
          'landmarks':[[10.,10.],[20.,10.],[15.,15.],[12.,20.],[18.,20.]],
          'alignment':{'matrix':[[1.,0.,0.],[0.,1.,0.]],'rms_error_px':0.,'template':'arcface_5point_scaled112'},
          'tensor':artifact if accepted else None,'aligned_face':rgb if accepted else None}
    return {'schema_version':1,'module':'SG2','stream_id':'fixture','frame_id':0,'timestamp_ms':0,
            'source_frame':None if mock else {'path':str(root/'source.npy'),'format':'npy','dtype':'uint8','color_space':'BGR','width':640,'height':480,'expires_at_unix_ms':None},
            'input_status':'ok','input_gap':0,'processor':{'mode':'mock' if mock else 'quality','landmark_model':None if mock else 'custom','model_sha256':None},
            'normalization':{'size':112,'color_space':'RGB','layout':'CHW','dtype':'float32','mean':[127.5]*3,'std':[127.5]*3,'formula':'(RGB_pixel-mean)/std'},'faces':[face],'processing_ms':0.}


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.root=Path(self.directory.name);self.db=self.root/'gallery.sqlite'
        self.profile=default_profile()
    def tearDown(self): self.directory.cleanup()
    def gallery(self):
        enroll(self.db,self.profile,[('DEMO-A','a',vector(0),'a'*64),('DEMO-B','b',vector(1),'b'*64)])
        return Gallery.load(self.db,self.profile)

    def test_atomic_enrollment_idempotence_and_remove(self):
        a=self.gallery();enroll(self.db,self.profile,[('DEMO-A','a',vector(0),'a'*64)])
        b=Gallery.load(self.db,self.profile)
        self.assertEqual(a.digest,b.digest);self.assertEqual(b.sample_counts,{'DEMO-A':1,'DEMO-B':1})
        self.assertEqual(remove_student(self.db,'DEMO-A'),1)
        self.assertEqual(Gallery.load(self.db,self.profile).ids,['DEMO-B'])

    def test_multisample_centroid_normalized(self):
        enroll(self.db,self.profile,[('A','1',vector(0),'a'*64),('A','2',vector(1),'b'*64)])
        gallery=Gallery.load(self.db,self.profile)
        self.assertAlmostEqual(float(gallery.vectors[0,0]),2**-.5,places=6)
        self.assertAlmostEqual(float(np.linalg.norm(gallery.vectors[0])),1.,places=6)

    def test_profile_mismatch_does_not_change_gallery(self):
        before=self.gallery().digest;profile={**self.profile,'sha256':'0'*64}
        with self.assertRaises(ValueError): enroll(self.db,profile,[('C','c',vector(2),'c'*64)])
        with self.assertRaises(ValueError): Gallery.load(self.db,profile)
        self.assertEqual(Gallery.load(self.db,self.profile).digest,before)

    def test_invalid_ids_and_vectors(self):
        for value in ('UNKNOWN',' A','','A\n','界'*50):
            with self.assertRaises(ValueError): valid_id(value)
        for value in (np.zeros((1,512)),np.full((1,512),np.nan)):
            with self.assertRaises(ValueError): normalized_rows(value,512)
        self.assertAlmostEqual(float(np.linalg.norm(normalized_rows(np.full((1,512),1e30),512)[0])),1.,places=5)

    def test_cancelled_centroid_transaction_rollback(self):
        self.gallery();before=Gallery.load(self.db,self.profile).digest
        with self.assertRaises(ValueError): enroll(self.db,self.profile,[('DEMO-A','other',-vector(0),'d'*64)])
        self.assertEqual(Gallery.load(self.db,self.profile).digest,before)

    def test_unknown_negative_cosine_empty_gallery(self):
        gallery=self.gallery()
        values=gallery.match(np.stack([vector(0),vector(2),-vector(0)]),.65,.08)
        self.assertEqual([v['student_id'] for v in values],['DEMO-A','UNKNOWN','UNKNOWN'])
        enroll(self.root/'empty.sqlite',self.profile,[])
        empty=Gallery.load(self.root/'empty.sqlite',self.profile)
        self.assertEqual(empty.match(vector(0)[None])[0]['reason'],'empty_gallery')

    def test_similar_top_two_rejected_despite_high_score(self):
        near=normalized_rows((vector(0)+.01*vector(1))[None])[0]
        enroll(self.db,self.profile,[('A','a',vector(0),'a'*64),('B','b',near,'b'*64)])
        value=Gallery.load(self.db,self.profile).match(vector(0)[None],.65,.08)[0]
        self.assertEqual(value['reason'],'ambiguous');self.assertEqual(value['student_id'],'UNKNOWN')

    def test_threshold_boundary(self):
        gallery=self.gallery()
        q=vector(0)*.65+vector(2)*np.sqrt(1-.65**2)
        score=gallery.match(q[None],0.,0.)[0]['cosine']
        self.assertEqual(gallery.match(q[None],score,0.)[0]['student_id'],'DEMO-A')
        self.assertEqual(gallery.match(q[None],score+1e-6,0.)[0]['student_id'],'UNKNOWN')

    def test_rgb_tensor_and_different_profile(self):
        rgb=np.zeros((112,112,3),np.uint8);rgb[:,:,0]=255
        tensor=rgb_tensor(rgb,self.profile)
        self.assertEqual(tensor.shape,(3,112,112));self.assertEqual(tensor.dtype,np.float32)
        self.assertTrue((tensor[0]==1).all());self.assertTrue((tensor[2]==-1).all())
        with self.assertRaises(ValueError): rgb_tensor(rgb.astype(np.float32),self.profile)

    def test_pass_through_and_batched_mapping(self):
        message=source_message(self.root)
        message['faces']=[{**message['faces'][0],'face_index':i} for i in range(5)]
        embedder=FakeEmbedder();pipeline=Pipeline(embedder,self.gallery(),RecognitionConfig(batch_size=2),self.root)
        wire,audit=pipeline.process(message)
        self.assertEqual(embedder.calls,[2,2,1]);self.assertEqual([f['face_index'] for f in audit['faces']],list(range(5)))
        self.assertEqual(wire['detections'][0]['bbox']['x'],2.25);self.assertEqual(wire['detections'][0]['quality'],.77)
        self.assertEqual(wire['detections'][0]['student_id'],'DEMO-A');self.assertEqual(len(wire['detections'][0]['appearance']),512)

    def test_reject_skips_file_and_model_but_keeps_box(self):
        message=source_message(self.root,accepted=False);embedder=FakeEmbedder()
        wire,audit=Pipeline(embedder,self.gallery(),RecognitionConfig(),self.root).process(message)
        self.assertFalse(embedder.calls);self.assertIsNone(wire['detections'][0]['student_id'])
        self.assertEqual(wire['detections'][0]['similarity'],0.);self.assertEqual(audit['faces'][0]['reason'],'quality_rejected')

    def test_expired_is_skipped_not_unknown(self):
        message=source_message(self.root,expiry=round(time.time()*1000)-1);embedder=FakeEmbedder()
        wire,audit=Pipeline(embedder,self.gallery(),RecognitionConfig(),self.root).process(message)
        self.assertIsNone(wire['detections'][0]['student_id']);self.assertFalse(embedder.calls)
        self.assertEqual(audit['faces'][0]['reason'],'tensor_unavailable')

    def test_mock_blocked_by_default(self):
        message=source_message(self.root,mock=True);embedder=FakeEmbedder()
        wire,audit=Pipeline(embedder,self.gallery(),RecognitionConfig(),self.root).process(message)
        self.assertIsNone(wire['detections'][0]['student_id']);self.assertFalse(embedder.calls)
        self.assertEqual(audit['faces'][0]['reason'],'mock_input_blocked')

    def test_normalization_mismatch_and_bad_files_fail(self):
        message=source_message(self.root);message['normalization']['mean']=[0.]*3
        with self.assertRaises(ValueError): Pipeline(FakeEmbedder(),self.gallery(),RecognitionConfig(),self.root).process(message)
        message=source_message(self.root)
        with self.assertRaises(ValueError): load_tensor(message['faces'][0]['tensor'],self.root/'outside',self.profile)
        np.save(self.root/'tensor.npy',np.full((3,112,112),4.,np.float32))
        with self.assertRaises(ValueError): load_tensor(message['faces'][0]['tensor'],self.root,self.profile)

    def test_stream_gaps_duplicate_and_restart_rejected(self):
        order=StreamOrder();self.assertEqual(order.observe(mock_frame(0)),0);self.assertEqual(order.observe(mock_frame(3)),2)
        for message in (mock_frame(3),mock_frame(4,stream='other')):
            with self.assertRaises(ValueError): order.observe(message)

    def test_output_extra_fields_and_nonfinite_rejected(self):
        message=mock_frame(0);message['detections'][0]['similarity']=float('nan')
        with self.assertRaises(Exception): validate_output(message)

    def test_fast_appearance_validation_enforces_numeric_schema(self):
        for vector in ([True],[],[float('nan')],[1e7],['1'],[0.],[1.]*4097,'bad'):
            message=mock_frame(0);message['detections'][0]['appearance']=vector
            with self.assertRaises(ValueError): validate_output(message)
        message=mock_frame(0);message['detections'][0]['appearance']=[.5,-.5]
        validate_output(message)
        message=mock_frame(0);message['model']='extra'
        with self.assertRaises(Exception): validate_output(message)

    def test_cpp_integer_and_utf8_contract(self):
        for field in ('schema_version','frame_id','timestamp_ms'):
            message=mock_frame(1);message[field]=float(message[field])
            with self.assertRaises(ValueError):validate_output(message)
        message=mock_frame(1);message['stream_id']='界'*50
        with self.assertRaises(ValueError):validate_output(message)

    def test_evaluation_fpir_fnir_and_small_sample_bound(self):
        gallery=self.gallery()
        report=evaluate(gallery,np.stack([vector(0),vector(2),vector(0)]),['DEMO-A',None,None],.65,.08)
        self.assertEqual(report['fpir'],.5);self.assertEqual(report['fnir'],0.)
        self.assertGreater(wilson_upper(0,10),.001)
        with self.assertRaises(ValueError): evaluate(gallery,vector(0)[None],['not-enrolled'],.65,.08)

    def test_calibration_zero_observed_errors_not_guaranteed(self):
        gallery=self.gallery();vectors=np.stack([vector(0),.8*vector(0)+.6*vector(2),vector(2)])
        report=calibrate(gallery,vectors,['DEMO-A',None,None],0.,.08,.65)
        self.assertGreater(report['threshold'],.8);self.assertEqual(report['fpir'],0.)
        self.assertFalse(report['calibrated_for_deployment']);self.assertTrue(report['requires_disjoint_held_out_test'])
        with self.assertRaises(ValueError): calibrate(gallery,vector(0)[None],['DEMO-A'])

    def test_tensor_preload_bound(self):
        message=source_message(self.root)
        message['faces']=[{**message['faces'][0],'face_index':i} for i in range(10)]
        with self.assertRaises(ValueError): Pipeline(FakeEmbedder(),self.gallery(),RecognitionConfig(max_tensor_mb=1),self.root).process(message)

    def test_downstream_detection_capacity_checked_before_inference(self):
        message=source_message(self.root)
        message['faces']=[{**message['faces'][0],'face_index':i} for i in range(2)]
        embedder=FakeEmbedder()
        with self.assertRaises(ValueError): Pipeline(embedder,self.gallery(),RecognitionConfig(max_detections=1),self.root).process(message)
        self.assertFalse(embedder.calls)

    def test_tensorrt_build_plan(self):
        spec=importlib.util.spec_from_file_location('build_trt',ROOT/'tools/build_tensorrt.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        command=module.build_command(DEFAULT_MODEL,self.root/'m.engine',maximum_batch=8)
        self.assertIn('--maxShapes=input.1:8x3x112x112',command);self.assertIn('--fp16',command)
        with self.assertRaises(ValueError): module.build_command(DEFAULT_MODEL,self.root/'m.engine',maximum_batch=0)

    def test_real_model_single_batch_equivalence_and_raw_weights(self):
        model=OnnxEmbedder(threads=2)
        rng=np.random.default_rng(17);tensors=rng.uniform(-1,1,(4,3,112,112)).astype(np.float32)
        batch=model.embed(tensors);single=np.concatenate([model.embed(t[None]) for t in tensors])
        np.testing.assert_allclose(batch,single,atol=2e-5,rtol=2e-4)
        raw_path=DEFAULT_MODEL.with_name('mobilefacenet_w600k.raw.onnx')
        if raw_path.exists():
            self.assertEqual(hashlib.sha256(raw_path.read_bytes()).hexdigest(),RAW_SHA256)
            import onnx
            original=onnx.load(raw_path);prepared=onnx.load(DEFAULT_MODEL)
            self.assertEqual([n.SerializeToString() for n in original.graph.node],[n.SerializeToString() for n in prepared.graph.node])
            self.assertEqual([v.SerializeToString() for v in original.graph.initializer],[v.SerializeToString() for v in prepared.graph.initializer])
            import onnxruntime as ort
            options=ort.SessionOptions();options.intra_op_num_threads=2
            session=ort.InferenceSession(str(raw_path),sess_options=options,providers=['CPUExecutionProvider'])
            raw=normalized_rows(session.run(None,{'input.1':tensors[:1]})[0])
            np.testing.assert_allclose(raw,batch[:1],atol=2e-5,rtol=2e-4)

    def test_contract_snapshots_match_adjacent_modules(self):
        workspace=ROOT.parents[1]
        for name,other in [('input',workspace/'modules/sg2_face_quality/sg2_face_quality/schemas/output.schema.json'),('output',workspace/'modules/sg4_tracking/schemas/input.schema.json')]:
            if not other.is_file():self.skipTest('Adjacent schemas not installed for this standalone package')
            own=ROOT/'sg3_recognition/schemas'/f'{name}.schema.json'
            self.assertEqual(json.loads(own.read_text()),json.loads(other.read_text()))


if __name__=='__main__': unittest.main()
