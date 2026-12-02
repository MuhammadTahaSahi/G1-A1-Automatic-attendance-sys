import base64
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
from app.capture import LatestCamera,open_camera,validate_backend
from app.common import atomic_json,read_json
from app.diagnostics import DiagnosticLog,observations,save_preview
from app.reports import test_report
from app.roster import photo_names
from app.worker import probe
from app.snapshots import save_snapshot
from sg5_attendance import AttendanceEngine,Policy
from sg5_attendance.mock import frame,track


class NameTests(unittest.TestCase):
    def test_unicode_csv_partial_mapping(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder,'students.csv').write_text('student_id,name\nA,حمزہ\n',encoding='utf-8-sig')
            self.assertEqual(photo_names(folder,['A','B']),{'A':'حمزہ','B':'B'})

    def test_bad_csv_does_not_silently_change_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            for content in ('id,name\nA,Alice\n','student_id,name\nC,Charlie\n',
                            'student_id,name\nA,Alice\nA,Second\n','student_id,name\nA,\n',
                            'student_id,name\nA,Alice,extra\n'):
                Path(folder,'students.csv').write_text(content)
                with self.subTest(content=content),self.assertRaises(ValueError):photo_names(folder,['A'])


class EvidenceTests(unittest.TestCase):
    def test_quality_and_recognition_diagnostics_distinguish_blocked_and_unknown(self):
        with tempfile.TemporaryDirectory() as folder:
            engine=AttendanceEngine(Path(folder)/'db.sqlite',{'A':'Test student'})
            try:
                quality=dict(faces=[dict(bbox=[20,30,40,50],accepted=False,quality=0.,
                                       rejection_reasons=['blur'],metrics=dict(blur_variance=38.))])
                audit=dict(faces=[dict(status='skipped',reason='quality_rejected',cosine=None)])
                face=observations(quality,audit,frame(0,[]),engine,min_blur_variance=80.)['faces'][0]
                self.assertEqual((face['blur_variance'],face['min_blur_variance']),(38.,80.))
                self.assertEqual(face['match_reason'],'quality_rejected')
                self.assertIsNone(face['cosine'])
                quality['faces'][0].update(accepted=True,rejection_reasons=[])
                audit['faces'][0].update(status='unknown',reason='below_threshold',cosine=.4)
                face=observations(quality,audit,frame(1,[]),engine,min_blur_variance=30.)['faces'][0]
                self.assertEqual(face['recognition'],'unknown')
                self.assertEqual(face['cosine'],.4)
            finally:engine.close()

    def test_saved_snapshot_is_bounded_valid_png_and_matches_source_context(self):
        import cv2
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            _,encoded=cv2.imencode('.png',np.zeros((480,640,3),dtype=np.uint8))
            payload=dict(context='current',frame_id=5,mode='names',png=base64.b64encode(encoded).decode())
            preview=dict(context='current',frame_id=6,width=640,height=480)
            result=save_snapshot(root,payload,preview)
            self.assertEqual(result['frame_id'],5)
            self.assertEqual((root/'last_snapshot.png').read_bytes(),encoded.tobytes())
            for update in (dict(context='old'),dict(frame_id=7),dict(png=base64.b64encode(b'fake png').decode()),dict(mode='unexpected')):
                with self.subTest(update=update),self.assertRaises(ValueError):save_snapshot(root,dict(payload,**update),preview)
            with zipfile.ZipFile(io.BytesIO(test_report(dict(workspace=folder),None))) as archive:
                self.assertIn('last_snapshot.png',archive.namelist())

    def test_names_wait_until_track_confirmation_and_present_waits_for_rules(self):
        with tempfile.TemporaryDirectory() as folder:
            engine=AttendanceEngine(Path(folder)/'db.sqlite',{'A':'حمزہ (demo)'},policy=Policy(min_frames=3,min_duration_ms=200))
            quality=dict(faces=[dict(bbox=[20,30,40,50],accepted=True,quality=.9,rejection_reasons=[])])
            audit=dict(faces=[dict(status='known')])
            try:
                tentative=track(1,None,1,0)
                sg4=frame(0,[tentative]);engine.ingest(sg4)
                details=observations(quality,audit,sg4,engine)
                self.assertIsNone(details['tracks'][0]['name'])
                self.assertEqual(details['tracks'][0]['state'],'pending')
                for index in range(1,4):
                    sg4=frame(index,[track(1,'A',index+1,index*100)])
                    engine.ingest(sg4)
                    details=observations(quality,audit,sg4,engine)
                    self.assertEqual(details['tracks'][0]['name'],'حمزہ (demo)')
                    self.assertEqual(details['tracks'][0]['state'],'present' if index==3 else 'identified')
                self.assertEqual(details['tracks'][0]['progress'],1)
                self.assertEqual(details['faces'][0]['bbox'],[20,30,40,50])
                lost=track(1,'A',4,300);lost['observed']=False
                self.assertEqual(observations(quality,audit,frame(4,[lost]),engine)['tracks'],[])
            finally:engine.close()

    def test_preview_pixels_boxes_and_context_share_one_bundle(self):
        import cv2
        with tempfile.TemporaryDirectory() as folder:
            image=np.full((1080,1920,3),40,dtype=np.uint8)
            save_preview(folder,image,frame_id=8,timestamp_ms=900,context='session',
                         details=dict(tracks=[dict(name='حمزہ',bbox=dict(x=100,y=200,width=80,height=90))]))
            result=read_json(Path(folder)/'preview.json')
            pixels=cv2.imdecode(np.frombuffer(base64.b64decode(result['jpeg']),dtype=np.uint8),cv2.IMREAD_COLOR)
            self.assertEqual(pixels.shape[:2],(720,1280))
            self.assertEqual((result['width'],result['height']),(1920,1080))
            self.assertEqual(result['tracks'][0]['name'],'حمزہ')
            self.assertEqual(result['tracks'][0]['bbox']['x'],100)
            self.assertEqual((result['frame_id'],result['context']),(8,'session'))

    def test_observation_logs_rotate_and_report_excludes_embeddings(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            log=DiagnosticLog(root,max_bytes=100,segments=2)
            for i in range(20):log.append(dict(frame_id=i,note='x'*20))
            log.close()
            self.assertLessEqual(sum(p.stat().st_size for p in root.glob('observations-*.jsonl')),200)
            manifest=read_json(root/'diagnostic_manifest.json')
            self.assertEqual(max(r['last_frame'] for r in manifest['segments'].values()),19)
            (root/'gallery.sqlite').write_bytes(b'PRIVATE EMBEDDINGS')
            (root/'sg3_sample.json').write_text('{"appearance":[1,2]}')
            atomic_json(root/'status.json',dict(state='completed'))
            blob=test_report(dict(workspace=folder),None)
            with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                self.assertIn('status.json',archive.namelist())
                self.assertIn('observations-0.jsonl',archive.namelist())
                self.assertNotIn('gallery.sqlite',archive.namelist())
                self.assertNotIn('sg3_sample.json',archive.namelist())


class FakeCapture:
    def __init__(self,okay=True):self.okay=okay;self.released=False;self.settings={};self.operations=[]
    def isOpened(self):return True
    def set(self,key,value):self.settings[key]=value;self.operations.append(key);return True
    def get(self,key):
        import cv2
        return 0. if key==cv2.CAP_PROP_FOURCC else 30.
    def read(self):return self.okay,np.zeros((480,640,3),dtype=np.uint8)
    def release(self):self.released=True


class CaptureTests(unittest.TestCase):
    def test_windows_auto_uses_usb_driver_and_negotiates_format_before_size(self):
        import cv2
        capture=FakeCapture()
        with patch('app.capture.sys.platform','win32'),patch('cv2.VideoCapture',return_value=capture) as factory:
            opened,info=open_camera(1,'1920x1080')
            factory.assert_called_once_with(1,cv2.CAP_DSHOW)
            self.assertIs(opened,capture)
            self.assertEqual(list(capture.settings)[:3],[cv2.CAP_PROP_FOURCC,cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT])
            self.assertEqual(capture.operations,[cv2.CAP_PROP_FOURCC,cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FOURCC])
            self.assertEqual(info['backend'],'DSHOW')
            self.assertEqual(info['camera_index'],1)
            opened.release()

    def test_linux_auto_and_explicit_windows_driver_validation(self):
        import cv2
        with patch('app.capture.sys.platform','linux'),patch('cv2.VideoCapture',return_value=FakeCapture()) as factory:
            capture,_=open_camera(0,'640x480')
            factory.assert_called_once_with(0,cv2.CAP_ANY)
            capture.release()
            with self.assertRaises(ValueError):validate_backend('dshow')
        for bad in (None,True,'invalid',[]):
            with self.subTest(bad=bad),self.assertRaises(ValueError):validate_backend(bad)

    def test_camera_configuration_failure_releases_device(self):
        capture=FakeCapture()
        capture.set=lambda *args: (_ for _ in ()).throw(RuntimeError('Driver failure'))
        with patch('cv2.VideoCapture',return_value=capture),self.assertRaises(RuntimeError):
            open_camera(1,'1920x1080')
        self.assertTrue(capture.released)

    def test_first_frames_can_be_transiently_unavailable(self):
        class Warming(FakeCapture):
            def __init__(self):super().__init__();self.reads=0
            def read(self):
                self.reads+=1
                if self.reads<=3:return False,None
                time.sleep(.002)
                return super().read()
        capture=Warming();reader=LatestCamera(capture,startup_seconds=.5,gap_seconds=.05)
        self.assertIsNotNone(reader.next(0,timeout=1))
        reader.close()
        self.assertTrue(capture.released)

    def test_disconnection_reports_failure_and_releases_device(self):
        capture=FakeCapture(False);reader=LatestCamera(capture,startup_seconds=.02,gap_seconds=.02)
        self.assertIsNone(reader.next(0,timeout=.2))
        self.assertTrue(reader.failed)
        self.assertIn('stopped delivering',reader.error)
        reader.close();self.assertTrue(capture.released)

    def test_slow_consumer_gets_latest_not_queued_frames(self):
        class Burst(FakeCapture):
            def __init__(self):super().__init__();self.number=0
            def read(self):
                self.number+=1
                return self.number<=100,self.number
        capture=Burst();reader=LatestCamera(capture)
        reader.thread.join(1)
        item=reader.next(0)
        self.assertEqual(item[:2],(100,100))
        self.assertIsNone(reader.next(100))
        reader.close();self.assertTrue(capture.released)

    def test_probe_reports_actual_resolution_and_releases_on_failure(self):
        for okay in (True,False):
            capture=FakeCapture(okay)
            with tempfile.TemporaryDirectory() as folder,patch('cv2.VideoCapture',return_value=capture):
                code=probe(dict(camera=0,camera_resolution='1920x1080',context='check'),folder)
                self.assertEqual(code,0 if okay else 1)
                self.assertTrue(capture.released)
                status=read_json(Path(folder)/'status.json')
                self.assertEqual(status['state'],'completed' if okay else 'failed')
                if okay:
                    self.assertEqual((status['source']['width'],status['source']['height']),(640,480))
                    self.assertFalse((Path(folder)/'attendance.json').exists())


if __name__=='__main__':unittest.main()
