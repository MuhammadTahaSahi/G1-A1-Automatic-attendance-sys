import copy
import csv
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from sg5_attendance import AttendanceEngine, Policy
from sg5_attendance.engine import csv_text
from sg5_attendance.mock import frame, track, scenarios, ROSTER
from sg5_attendance.protocol import parse


class AttendanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/'attendance.sqlite'
        self.engine = AttendanceEngine(self.path, {'A':'Student A','B':'Student B'}, policy=Policy(min_frames=3,min_duration_ms=200))

    def tearDown(self):
        self.engine.close()
        self.temp.cleanup()

    def feed(self, index, identity='A', confidence=.95, track_id=1, **kwargs):
        message = frame(index, [track(track_id, identity, index+1, index*100, confidence=confidence, **kwargs)])
        self.engine.ingest(message)
        return message

    def test_three_observations_and_elapsed_threshold(self):
        self.feed(0); self.feed(1)
        self.assertFalse(self.engine.students['A']['present'])
        self.feed(2)
        self.assertTrue(self.engine.students['A']['present'])
        self.assertEqual(self.engine.students['A']['qualifying_frames'],3)

    def test_inflated_frames_seen_not_credited(self):
        self.engine.ingest(frame(0,[track(1,'A',500,0)]))
        self.assertEqual(self.engine.students['A']['qualifying_frames'],1)
        self.assertFalse(self.engine.students['A']['present'])

    def test_duration_blocks_high_rate_burst(self):
        for i in range(3):
            self.engine.ingest(frame(i,[track(1,'A',i+1,i)],timestamp=i))
        self.assertFalse(self.engine.students['A']['present'])

    def test_low_confidence_resets_streak(self):
        self.feed(0);self.feed(1,confidence=.79);self.feed(2)
        self.assertEqual(self.engine.students['A']['streak_frames'],1)
        self.assertEqual(self.engine.students['A']['qualifying_frames'],2)

    def test_pending_and_unknown_create_no_students(self):
        for i in range(10):self.feed(i,identity=None)
        self.assertEqual(set(self.engine.students),{'A','B'})
        self.assertEqual(self.engine.students['A']['observed_frames'],0)
        self.assertEqual(self.engine.snapshot()['diagnostics']['ignored_unknown'],10)

    def test_unlisted_identity_ignored(self):
        self.feed(0,identity='STRANGER')
        self.assertEqual(self.engine.snapshot()['diagnostics']['ignored_unlisted'],1)
        self.assertEqual(len(self.engine.snapshot()['attendance']),2)

    def test_tentative_track_ineligible(self):
        message=frame(0,[track(1,'A',1,0)])
        message['tracks'][0]['state']='tentative'
        self.engine.ingest(message)
        self.assertFalse(self.engine.students['A']['present'])
        self.assertEqual(self.engine.students['A']['qualifying_frames'],0)

    def test_lost_prediction_never_counts(self):
        self.feed(0)
        lost=track(1,'A',1,0,observed=False)
        self.engine.ingest(frame(1,[lost]))
        self.assertEqual(self.engine.students['A']['qualifying_frames'],1)
        self.assertEqual(self.engine.students['A']['streak_frames'],0)

    def test_duplicate_latest_is_idempotent(self):
        message=self.feed(0)
        self.assertFalse(self.engine.ingest(message))
        self.assertEqual(self.engine.students['A']['qualifying_frames'],1)

    def test_conflicting_duplicate_rejected(self):
        message=self.feed(0)
        message['tracks'][0]['confidence']=.9
        with self.assertRaises(ValueError):self.engine.ingest(message)

    def test_out_of_order_and_stream_change(self):
        self.feed(0);self.feed(1)
        with self.assertRaises(ValueError):self.feed(0)
        message=frame(2,[track(1,'A',3,200)],stream='other')
        with self.assertRaises(ValueError):self.engine.ingest(message)

    def test_missing_frame_resets_strict_consecutive_rule(self):
        self.feed(0);self.feed(2)
        self.assertEqual(self.engine.students['A']['streak_frames'],1)
        self.assertEqual(self.engine.checkpoint['input_gaps'],1)

    def test_time_gap_resets_even_with_continuous_frame_ids(self):
        self.feed(0)
        self.engine.ingest(frame(1,[track(1,'A',2,5000)],timestamp=5000))
        self.assertEqual(self.engine.students['A']['streak_frames'],1)

    def test_fragments_merge_student_but_not_separated_streaks(self):
        self.feed(0);self.feed(1)
        self.engine.ingest(frame(2,deleted=[1]))
        for i in (3,4):self.feed(i,track_id=2)
        self.assertFalse(self.engine.students['A']['present'])
        self.assertEqual(self.engine.students['A']['qualifying_frames'],4)
        self.assertEqual(self.engine.snapshot()['attendance'][0]['track_segments'],2)
        self.feed(5,track_id=2)
        self.assertTrue(self.engine.students['A']['present'])

    def test_contiguous_fragment_can_continue_student_streak(self):
        self.feed(0);self.feed(1)
        message=frame(2,[track(2,'A',1,200,first=200)],deleted=[1])
        self.engine.ingest(message)
        self.assertTrue(self.engine.students['A']['present'])

    def test_present_is_sticky_and_absent_roster_exported(self):
        for i in range(3):self.feed(i)
        self.engine.ingest(frame(3,deleted=[1]))
        self.engine.finalize()
        rows=list(csv.DictReader(io.StringIO(csv_text(self.engine.snapshot()))))
        self.assertEqual([r['status'] for r in rows],['Present','Absent'])
        self.assertAlmostEqual(float(rows[0]['average_confidence']),.95)
        with self.assertRaises(ValueError):self.engine.ingest(frame(4))

    def test_track_id_reuse_rejected_after_flush(self):
        self.feed(0)
        self.engine.ingest(frame(1,deleted=[1]))
        with self.assertRaises(ValueError):self.feed(2)

    def test_track_history_regression_rejected_atomically(self):
        self.feed(0);self.feed(1)
        before=copy.deepcopy(self.engine.students)
        bad=frame(2,[track(1,'A',1,200)])
        with self.assertRaises(ValueError):self.engine.ingest(bad)
        self.assertEqual(self.engine.students,before)
        self.assertEqual(self.engine.checkpoint['processed_frames'],2)

    def test_identity_switch_does_not_transfer_student_streak(self):
        self.feed(0);self.feed(1);self.feed(2,identity='B')
        self.assertFalse(self.engine.students['B']['present'])
        self.assertEqual(self.engine.students['A']['streak_frames'],0)

    def test_restart_preserves_evidence_and_deduplicates(self):
        message=self.feed(0)
        sid=self.engine.session_id
        self.engine.close()
        self.engine=AttendanceEngine(self.path,session_id=sid,resume=True)
        self.assertFalse(self.engine.ingest(message))
        self.feed(1);self.feed(2)
        self.assertTrue(self.engine.students['A']['present'])

    def test_cannot_resume_with_changed_roster_or_policy(self):
        self.engine.close()
        with self.assertRaises(ValueError):AttendanceEngine(self.path,{'C':'C'},session_id=self.engine.session_id,resume=True)

    def test_concurrent_writer_rejected_but_readers_allowed(self):
        with self.assertRaises(ValueError):AttendanceEngine(self.path,{'C':'C'})
        self.assertEqual(len(self.engine.snapshot()['attendance']),2)

    def test_resume_cannot_change_gallery(self):
        sid=self.engine.session_id
        self.engine.close()
        with self.assertRaises(ValueError):AttendanceEngine(self.path,session_id=sid,resume=True,gallery_digest='different')

    def test_failed_transaction_does_not_credit_observation(self):
        self.engine.db.execute("CREATE TRIGGER reject_update BEFORE UPDATE ON attendance BEGIN SELECT RAISE(ABORT,'simulated disk failure'); END")
        self.engine.db.commit()
        with self.assertRaises(sqlite3.IntegrityError):self.feed(0)
        self.assertEqual(self.engine.students['A']['qualifying_frames'],0)
        self.assertEqual(self.engine.checkpoint['processed_frames'],0)

    def test_formula_like_names_are_safe_in_csv(self):
        self.engine.students['A']['name']='=1+1'
        with self.engine.db:
            self.engine.db.execute('UPDATE attendance SET evidence_json=? WHERE student_id=?',(json.dumps(self.engine.students['A']),'A'))
        rows=list(csv.DictReader(io.StringIO(csv_text(self.engine.snapshot()))))
        self.assertEqual(rows[0]['name'],"'=1+1")

    def test_atomic_status_retries_windows_sharing_race(self):
        from sg5_attendance.files import atomic_json
        path=Path(self.temp.name)/'status.json'
        atomic_json(path,dict(state='old'))
        original=Path.replace
        failures=[2]
        def sometimes_locked(temporary,destination):
            if failures[0]:
                failures[0]-=1
                raise PermissionError('Windows reader still holds destination')
            return original(temporary,destination)
        with patch.object(Path,'replace',sometimes_locked):atomic_json(path,dict(state='new'))
        self.assertEqual(json.loads(path.read_text())['state'],'new')
        self.assertEqual(list(path.parent.glob('*.part')),[])

    def test_invalid_policy_and_roster(self):
        for kwargs in (dict(min_frames=True),dict(min_confidence=float('nan')),dict(min_duration_ms=-1)):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):Policy(**kwargs)
        with self.assertRaises(ValueError):AttendanceEngine(Path(self.temp.name)/'bad.sqlite',{'UNKNOWN':'Wrong'})

    def test_contract_mutations(self):
        original=frame(0,[track(1,'A',1,0)])
        mutations=[lambda m:m.update(extra=1),lambda m:m.update(frame_id=True),
                   lambda m:m.update(processing_ms=float('nan')),
                   lambda m:m['tracks'].append(copy.deepcopy(m['tracks'][0])),
                   lambda m:m['tracks'][0].update(student_id='UNKNOWN'),
                   lambda m:m['tracks'][0].update(last_seen_ms=1),
                   lambda m:m['tracks'][0].update(missed_frames=2),
                   lambda m:m['tracks'][0]['bbox'].update(width=0),
                   lambda m:m['tracks'][0]['bbox'].update(x=float('inf')),
                   lambda m:m.update(deleted_track_ids=[1])]
        for mutate in mutations:
            message=copy.deepcopy(original);mutate(message)
            with self.subTest(message=message),self.assertRaises(Exception):self.engine.ingest(message)
        self.assertEqual(self.engine.checkpoint['processed_frames'],0)

    def test_json_duplicate_keys_and_nonfinite(self):
        for data in (b'{"frame_id":1,"frame_id":2}',b'{"score":NaN}'):
            with self.assertRaises(ValueError):parse(data)

    def test_flush_closed_unknown_tracks_is_bounded(self):
        for i in range(500):
            self.engine.ingest(frame(i,[track(i+1,None,1,i*100,first=i*100)]))
        self.assertLessEqual(len(self.engine.checkpoint['active']),51)
        self.assertEqual(self.engine.db.execute('SELECT COUNT(*) FROM track_evidence').fetchone()[0],0)

    def test_cpu_dependency_isolation(self):
        output=subprocess.check_output([sys.executable,'-c',"import sg5_attendance,sys; print([m for m in ('numpy','cv2','onnxruntime','torch','sg1_face_detection','sg2_face_quality','sg3_recognition') if m in sys.modules])"],text=True)
        self.assertEqual(output.strip(),'[]')

    def test_schema_snapshot_matches_sg4(self):
        root=Path(__file__).resolve().parents[3]
        self.assertEqual(json.loads((root/'modules/sg4_tracking/schemas/output.schema.json').read_text()),
                         json.loads((root/'modules/sg5_attendance/sg5_attendance/schemas/sg4.input.schema.json').read_text()))

    def test_requested_mock_scenarios(self):
        engine=AttendanceEngine(Path(self.temp.name)/'mock.sqlite',ROSTER)
        try:
            for message in scenarios():engine.ingest(message)
            engine.finalize()
            rows={s['student_id']:s for s in engine.snapshot()['attendance']}
            self.assertEqual({key for key,row in rows.items() if row['present']},{'SOLID','WANDERER'})
            self.assertEqual(rows['GHOST']['qualifying_frames'],3)
            self.assertEqual(rows['SOLID']['qualifying_frames'],530)
            self.assertEqual(rows['WANDERER']['qualifying_frames'],200)
            self.assertEqual(rows['WANDERER']['track_segments'],2)
        finally:engine.close()


if __name__=='__main__':unittest.main()
