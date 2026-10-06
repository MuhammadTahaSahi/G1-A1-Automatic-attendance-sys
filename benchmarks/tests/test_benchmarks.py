import tempfile
import unittest
from pathlib import Path
import numpy as np
from benchmarks.tracking import messages, window, score, prediction_error
from benchmarks.prepare_scface import index


def track(identity=1, observed=True):
    return dict(track_id=identity,observed=observed,bbox=dict(x=10,y=20,width=40,height=50))


class BenchmarkProtocolTests(unittest.TestCase):
    def test_scface_true_subject_labels_and_disjoint_camera_roles(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ('001_frontal.jpg','001_cam1_1.jpg','001_cam3_3.jpg','002_cam5_2.jpg','001_cam6_1.jpg'):
                (root/name).touch()
            references,probes=index(root,['001'])
            self.assertEqual(len(references),1)
            self.assertEqual(len(probes),3)
            self.assertEqual(probes[0]['phase'],'calibration')
            self.assertEqual(probes[0]['distance_m'],4.2)
            self.assertEqual(probes[1]['phase'],'test')
            self.assertIsNone(probes[2]['student_id'])
            self.assertEqual(probes[1]['student_id'],'SCFACE-001')

    def test_scface_missing_references_are_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                index(Path(d),['001'])
    def test_window_rebases_frames_but_preserves_coordinates_and_labels(self):
        source=np.array([[301,9,10,20,30,40,1,1,1],[302,9,11,21,30,40,1,1,1]],float)
        result=window(source,301,1)
        np.testing.assert_array_equal(result,[[1,9,10,20,30,40,1,1,1]])
        self.assertEqual(source[0,0],301)

    def test_oracle_id_does_not_leak_into_recognition_or_appearance(self):
        gt=np.array([[1,71,10,20,40,50,1,1,1],[2,71,12,20,40,50,1,1,1]],float)
        inputs,_=messages(gt,np.empty((0,10)),14,2,'oracle')
        self.assertEqual(inputs[1]['timestamp_ms'],71)
        d=inputs[0]['detections'][0]
        self.assertIsNone(d['student_id'])
        self.assertEqual(d['similarity'],0)
        self.assertNotIn('appearance',d)

    def test_prediction_scorer_counts_missing_tracks_separately_from_error(self):
        gt=np.array([[f,1,10+f,20,40,50,1,1,1] for f in range(1,86)],float)
        outputs=[]
        for f in range(1,86):
            t=track(); t['bbox']['x']=10+f
            t['observed']=not (f>30 and (f+13)%90<8)
            outputs.append({'tracks':[t]})
        r=prediction_error(gt,outputs)
        self.assertEqual(r['eligible_withheld_boxes'],8)
        self.assertEqual(r['availability'],1)
        self.assertEqual(r['center_error_rmse_in_gt_heights'],0)
        for out in outputs:
            if not out['tracks'][0]['observed']:
                out['tracks']=[]
        r=prediction_error(gt,outputs)
        self.assertEqual(r['availability'],0)
        self.assertEqual(r['missing_predictions'],8)
        self.assertIsNone(r['center_error_rmse_in_gt_heights'])

    def test_official_metrics_perfect_and_known_switch(self):
        gt=np.array([[f,17,10,20,40,50,1,1,1] for f in range(1,4)],float)
        with tempfile.TemporaryDirectory() as d:
            a=score(gt,[{'tracks':[track()]} for _ in range(3)],Path(d)/'perfect','MOT16')
            self.assertEqual(a['MOTA'],1)
            self.assertEqual(a['IDF1'],1)
            self.assertEqual(a['HOTA'],1)
            b=score(gt,[{'tracks':[track(1)]},{'tracks':[track(2)]},{'tracks':[track(2)]}],Path(d)/'switch','MOT16')
            self.assertEqual(b['ID_switches'],1)
            self.assertAlmostEqual(b['MOTA'],2/3)
            self.assertAlmostEqual(b['IDF1'],2/3)

    def test_predicted_lost_tracks_are_not_scored_as_observed(self):
        gt=np.array([[1,17,10,20,40,50,1,1,1]],float)
        with tempfile.TemporaryDirectory() as d:
            r=score(gt,[{'tracks':[track(observed=False)]}],Path(d),'MOT16')
            self.assertEqual(r['recall'],0)
            self.assertEqual(r['IDF1'],0)

    def test_mot_distractor_preprocessing_is_applied(self):
        gt=np.array([[1,17,10,20,40,50,1,1,1],[1,18,100,20,40,50,1,7,1]],float)
        false=track(2); false['bbox']['x']=100
        with tempfile.TemporaryDirectory() as d:
            r=score(gt,[{'tracks':[track(),false]}],Path(d),'MOT16')
            self.assertEqual(r['evaluated_gt_boxes'],1)
            self.assertEqual(r['precision'],1)


if __name__=='__main__':
    unittest.main()
