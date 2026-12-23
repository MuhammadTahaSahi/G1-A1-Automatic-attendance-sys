import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from app.enrollment import inventory
from app.server import Controller
from sg5_attendance import AttendanceEngine


class FolderTests(unittest.TestCase):
    def test_folder_and_flat_file_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'S001').mkdir();(root/'S001/front.jpg').write_bytes(b'test')
            (root/'S002.png').write_bytes(b'test')
            _,photos,counts=inventory(root)
            self.assertEqual(set(counts),{'S001','S002'})
            self.assertEqual(len(photos),2)

    def test_empty_reserved_and_capacity_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with self.assertRaises(ValueError):inventory(root)
            (root/'UNKNOWN.jpg').write_bytes(b'test')
            with self.assertRaises(ValueError):inventory(root)
            (root/'UNKNOWN.jpg').unlink()
            (root/'S001').mkdir()
            for i in range(33):(root/'S001'/f'{i}.jpg').write_bytes(b'test')
            with self.assertRaises(ValueError):inventory(root)

    def test_missing_folder(self):
        with self.assertRaises(ValueError):inventory('a-missing-student-folder-83734')


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.data=Path(self.temp.name)
        self.photos=self.data/'photos';self.photos.mkdir()
        self.video=self.data/'demo.mp4';self.video.write_bytes(b'test')
        library=dict(source_folder=str(self.photos),gallery='not-used',gallery_digest='demo',roster={'A':'A'},students=1)
        (self.data/'active_library.json').write_text(json.dumps(library))
        self.patches=[patch('app.server.DATA',self.data)]
        for item in self.patches:item.start()
        self.controller=Controller()
        self.request=dict(label='Test',source_type='video',source=str(self.video),camera=0,photo_folder=str(self.photos),
                          policy=dict(min_frames=60,min_duration_ms=3000,min_confidence=.8))

    def tearDown(self):
        for item in self.patches:item.stop()
        self.temp.cleanup()

    def test_invalid_source_and_folder_block_start(self):
        self.request['source_type']='video';self.request['source']='missing.mp4'
        with self.assertRaises(ValueError):self.controller.start(self.request)
        self.request['source']=str(self.video);self.request['photo_folder']=str(self.data/'other')
        with self.assertRaises(ValueError):self.controller.start(self.request)

    def test_empty_install_starts_idle_and_requires_enrollment(self):
        self.controller.close()
        (self.data/'active_library.json').unlink()
        controller=Controller()
        try:
            state=controller.state()
            self.assertEqual(state['library']['students'],0)
            self.assertEqual(state['defaults']['photo_folder'],'')
            with self.assertRaisesRegex(ValueError,'Import labeled student photos'):
                controller.start(self.request)
        finally:
            controller.close()

    def test_busy_blocks_reenrollment_and_restart(self):
        with patch.object(self.controller,'busy',return_value=True):
            with self.assertRaises(ValueError):self.controller.start(self.request)
            with self.assertRaises(ValueError):self.controller.import_photos(dict(folder=str(self.photos)))

    def test_start_snapshots_library_and_settings(self):
        with patch.object(self.controller,'spawn') as spawn:
            self.controller.start(self.request)
            self.assertTrue(spawn.called)
            config=spawn.call_args.args[1]
            self.assertEqual(config['library']['roster'],{'A':'A'})
            self.assertEqual(config['policy']['min_frames'],60)
            self.assertTrue((self.data/'latest_session.json').exists())

    def test_tracker_selection_is_validated_and_frozen(self):
        from app.trackers import tracker_config
        for selected in ('observation','reentry','legacy'):
            with patch.object(self.controller,'spawn') as spawn:
                self.controller.start(dict(self.request,tracker=selected))
                config=spawn.call_args.args[1]
                self.assertEqual(config['tracker'],selected)
                self.assertEqual(config['tracker_config'],tracker_config(selected))
                self.assertEqual(json.loads((self.data/'settings.json').read_text())['tracker'],selected)
        # Re-entry memory is the observation algorithm with memory switched on;
        # the other profiles keep it off.
        self.assertEqual(tracker_config('reentry')['association_algorithm'],'observation')
        self.assertGreater(tracker_config('reentry')['reentry_window_ms'],0)
        for selected in ('observation','legacy'):
            self.assertEqual(tracker_config(selected).get('reentry_window_ms',0),0)
        with self.assertRaises(ValueError):
            self.controller.start(dict(self.request,tracker='../other.json'))
        with self.assertRaises(ValueError):
            self.controller.start(dict(self.request,tracker=None))

    def test_r50_library_lowers_identity_vote_gate_to_its_threshold(self):
        from app.models import R50_MATCH
        from app.trackers import tracker_config
        self.controller.library=dict(self.controller.library,recognizer='arcface_r50_w600k')
        for selected in ('observation','reentry','legacy'):
            with self.subTest(tracker=selected),patch.object(self.controller,'spawn') as spawn:
                self.controller.start(dict(self.request,tracker=selected))
                config=spawn.call_args.args[1]
                self.assertEqual(config['tracker_config']['min_vote_similarity'],R50_MATCH['threshold'])
                expected=dict(tracker_config(selected),min_vote_similarity=R50_MATCH['threshold'])
                self.assertEqual(config['tracker_config'],expected)
                self.assertEqual(config['library']['recognizer'],'arcface_r50_w600k')

    def test_libraries_without_recognizer_keep_mobilefacenet_settings(self):
        from app.models import recognizer_of, recognition_settings
        self.assertEqual(recognizer_of(dict(gallery='x')),'mobilefacenet_w600k')
        self.assertEqual(recognition_settings('mobilefacenet_w600k'),{})
        self.assertEqual(recognition_settings('arcface_r50_w600k'),dict(threshold=.32,margin=.06))

    def test_new_sessions_default_to_observation_tracker(self):
        with patch.object(self.controller,'spawn') as spawn:
            self.controller.start(self.request)
            self.assertEqual(spawn.call_args.args[1]['tracker'],'observation')

    def test_quality_profile_is_validated_frozen_and_persisted(self):
        for profile,cutoff in (('standard',80.),('camera_tolerant',30.)):
            with self.subTest(profile=profile),patch.object(self.controller,'spawn') as spawn:
                self.controller.start(dict(self.request,quality_profile=profile))
                config=spawn.call_args.args[1]
                self.assertEqual(config['quality_profile'],profile)
                self.assertEqual(config['quality_config']['min_blur_variance'],cutoff)
                self.assertEqual(config['quality_config']['min_width'],32)
                self.assertEqual(self.controller.state()['settings']['quality_profile'],profile)
        for profile in (None,True,[], 'off', '../quality.json'):
            with self.subTest(profile=profile),self.assertRaises(ValueError):
                self.controller.start(dict(self.request,quality_profile=profile))

    def test_old_quality_config_remains_standard(self):
        from app.quality_profiles import resolve_quality
        self.assertEqual(resolve_quality({}).min_blur_variance,80.)
        with patch.object(self.controller,'spawn') as spawn:
            self.controller.start(self.request)
            self.assertEqual(spawn.call_args.args[1]['quality_profile'],'standard')

    def test_quality_frozen_settings_replay_and_invalid_config_rejected(self):
        from app.quality_profiles import quality_config,resolve_quality
        config=quality_config('camera_tolerant')
        config['min_blur_variance']=35.
        self.assertEqual(resolve_quality(dict(quality_profile='camera_tolerant',quality_config=config)).min_blur_variance,35.)
        config['min_blur_variance']=float('nan')
        with self.assertRaises(ValueError):resolve_quality(dict(quality_profile='camera_tolerant',quality_config=config))

    def test_job_stays_busy_until_result_publication(self):
        self.controller.worker=object()
        self.controller.worker_finished.clear()
        self.assertTrue(self.controller.busy())
        self.controller.worker_finished.set()
        self.assertFalse(self.controller.busy())

    def test_names_use_existing_ids_and_frozen_session_roster(self):
        with patch.object(self.controller,'spawn'):
            self.controller.start(self.request)
        self.controller.update_roster(dict(roster={'A':'Alice'}))
        self.assertEqual(self.controller.library['roster'],{'A':'Alice'})
        self.assertEqual(self.controller.latest['library']['roster'],{'A':'A'})
        for names in ({'B':'Other'},{'A':''}):
            with self.assertRaises(ValueError):self.controller.update_roster(dict(roster=names))
        with patch.object(self.controller,'busy',return_value=True):
            with self.assertRaises(ValueError):self.controller.update_roster(dict(roster={'A':'Other'}))
            with self.assertRaises(ValueError):self.controller.check_camera(dict(camera=0,camera_resolution='1920x1080'))
            with self.assertRaises(ValueError):self.controller.report()

    def test_preview_cannot_cross_session_contexts(self):
        from app.common import atomic_json
        workspace=self.data/'session'
        self.controller.latest=dict(session_id='new',workspace=str(workspace))
        atomic_json(workspace/'preview.json',dict(context='new',frame_id=4,jpeg='test'))
        self.assertIsNone(self.controller.preview_frame('old',-1))
        self.assertEqual(self.controller.preview_frame('new',4),{})
        self.assertEqual(self.controller.preview_frame('new',-1)['frame_id'],4)

    def test_current_preview_waits_without_resource_errors(self):
        from app.common import atomic_json
        workspace=self.data/'starting-session'
        self.controller.latest=dict(session_id='new',workspace=str(workspace))
        self.assertEqual(self.controller.preview_frame('new',-1),{})
        atomic_json(workspace/'preview.json',dict(context='old',frame_id=4,jpeg='old pixels'))
        self.assertEqual(self.controller.preview_frame('new',-1),{})
        self.assertIsNone(self.controller.preview_frame('old',-1))

    def test_classroom_options_are_validated_and_persisted(self):
        for key,value in (('camera_resolution','4000x2000'),('expected_faces',-1),('expected_faces',True),('diagnostics','yes')):
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                self.controller.start(dict(self.request,**{key:value}))
        with patch.object(self.controller,'spawn') as spawn:
            self.controller.start(dict(self.request,expected_faces=12,diagnostics=False,camera_resolution='1280x720'))
            self.assertEqual(spawn.call_args.args[1]['expected_faces'],12)
            self.assertEqual(self.controller.state()['settings']['camera_resolution'],'1280x720')

    def test_recovery_marks_unfinished_session_interrupted(self):
        database=self.data/'attendance.sqlite'
        engine=AttendanceEngine(database,{'A':'A'},session_id='unfinished');engine.close()
        self.controller.recover_interrupted(dict(database=str(database),session_id='unfinished'))
        from sg5_attendance.engine import read_session
        self.assertEqual(read_session(database,'unfinished')['state'],'interrupted')

    def test_detector_default_selection_and_frozen_session(self):
        with patch.object(self.controller,'spawn') as spawn:
            self.controller.start(self.request)
            config=spawn.call_args.args[1]
            self.assertEqual(config['detector'],'yunet')
            self.assertEqual(self.controller.state()['defaults']['detector'],'yunet')
            self.assertEqual(self.controller.state()['settings']['detector'],'yunet')
            self.controller.settings(detector='scrfd')
            self.assertEqual(config['detector'],'yunet')
            self.controller.start(dict(self.request,detector='scrfd'))
            self.assertEqual(spawn.call_args.args[1]['detector'],'scrfd')
            self.assertEqual(self.controller.state()['settings']['detector'],'scrfd')

    def test_invalid_detector_cannot_spawn_run_or_import(self):
        (self.photos/'A.jpg').write_bytes(b'test')
        for detector in ('mock','SCRFD',None,True,{},['yunet']):
            with self.subTest(detector=detector),patch.object(self.controller,'spawn') as spawn:
                with self.assertRaises(ValueError):self.controller.start(dict(self.request,detector=detector))
                with self.assertRaises(ValueError):self.controller.import_photos(dict(folder=str(self.photos),detector=detector))
                spawn.assert_not_called()

    def test_photo_import_uses_selected_detector(self):
        (self.photos/'A.jpg').write_bytes(b'test')
        with patch.object(self.controller,'spawn') as spawn:
            for detector in ('yunet','yunet_classroom','scrfd'):
                self.controller.import_photos(dict(folder=str(self.photos),detector=detector))
                self.assertEqual(spawn.call_args.args[1]['detector'],detector)
                self.assertEqual(self.controller.state()['settings']['detector'],detector)

    def test_camera_driver_is_validated_forwarded_and_saved(self):
        for backend in ('invalid',True,None,[]):
            with self.subTest(backend=backend),self.assertRaises(ValueError):
                self.controller.check_camera(dict(camera=1,camera_resolution='1920x1080',camera_backend=backend))
        with patch.object(self.controller,'spawn') as spawn:
            self.controller.check_camera(dict(camera=1,camera_resolution='1920x1080',camera_backend='auto'))
            self.assertEqual(spawn.call_args.args[1]['camera_backend'],'auto')
            self.assertEqual(self.controller.state()['settings']['camera'],1)
            self.controller.start(dict(self.request,camera_backend='auto'))
            self.assertEqual(spawn.call_args.args[1]['camera_backend'],'auto')

    def test_hung_camera_open_is_supervised_and_attendance_finalized(self):
        from unittest.mock import Mock
        from app.common import atomic_json
        from sg5_attendance.engine import read_session
        database=self.data/'hung.sqlite'
        engine=AttendanceEngine(database,{'A':'A'},session_id='hung');engine.close()
        workspace=self.data/'hung'
        atomic_json(workspace/'status.json',dict(state='starting',phase='opening_camera',updated_unix_ms=0,tracker_pid=12345))
        process=Mock(returncode=-9);process.poll.return_value=None
        self.controller.worker=process;self.controller.worker_finished.clear()
        job=dict(mode='run',workspace=str(workspace),config=dict(source_type='webcam',database=str(database),session_id='hung'))
        with patch('app.server.os.kill') as kill:
            self.controller.monitor(process,job)
            kill.assert_called_once_with(12345,15)
        process.kill.assert_called_once()
        self.assertFalse(self.controller.busy())
        self.assertEqual(read_session(database,'hung')['state'],'interrupted')
        status=json.loads((workspace/'status.json').read_text())
        self.assertIn('startup timed out',status['error'])


if __name__=='__main__':unittest.main()
