import unittest
import json
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from benchmarks.wider_detection import annotations,splits,score_image,summarize
from benchmarks.lfw_recognition import make_split
from benchmarks.classroom_coco import load
from benchmarks.extract_dataset_zip import extract


class FaceScoringTests(unittest.TestCase):
    def test_zip_rejects_traversal_and_windows_drive_before_writing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ('../outside.jpg','C:/outside.jpg','..\\outside.jpg'):
                archive = root/'bad.zip'
                with zipfile.ZipFile(archive,'w') as z:
                    z.writestr('test/good.jpg',b'photo')
                    z.writestr(name,b'photo')
                with self.assertRaises(ValueError):extract(archive,root/'output')
                self.assertFalse((root/'output').exists())

    def test_zip_enforces_size_limit_and_extracts_valid_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); archive = root/'data.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('test/photo.jpg',b'photo')
            with self.assertRaises(ValueError):extract(archive,root/'output',max_bytes=4)
            self.assertEqual(extract(archive,root/'output'),1)
            self.assertEqual((root/'output/test/photo.jpg').read_bytes(),b'photo')

    def test_zip_rejects_links_windows_devices_and_alternate_streams(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name,mode in [('test/link',0o120777),('test/NUL',0),('test/photo.jpg:stream',0)]:
                archive = root/'bad.zip'
                entry = zipfile.ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = mode<<16
                with zipfile.ZipFile(archive,'w') as z:z.writestr(entry,b'outside')
                with self.assertRaises(ValueError):extract(archive,root/'output')
                self.assertFalse((root/'output').exists())

    def test_coco_requires_explicit_face_classes_and_filters_other_objects(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'image.jpg').touch()
            document = dict(categories=[dict(id=1,name='face'),dict(id=2,name='desk')],
                            images=[dict(id=1,file_name='image.jpg',width=100,height=100)],
                            annotations=[dict(image_id=1,category_id=1,bbox=[10,10,40,40]),
                                         dict(image_id=1,category_id=2,bbox=[10,60,40,40])])
            path = root/'_annotations.coco.json'
            path.write_text(json.dumps(document))
            with self.assertRaises(ValueError):load(path)
            images,boxes,categories = load(path,[1])
            self.assertEqual(len(boxes[1]),1)
            self.assertEqual(boxes[1][0][:4],[10,10,40,40])

    def test_coco_cannot_read_an_image_outside_export(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'other.jpg').touch()
            folder = root/'export'; folder.mkdir()
            document = dict(categories=[dict(id=1,name='face')],
                            images=[dict(id=1,file_name='../other.jpg',width=100,height=100)],annotations=[])
            path = folder/'_annotations.coco.json'; path.write_text(json.dumps(document))
            with self.assertRaises(ValueError):load(path,[1])

    def test_duplicate_prediction_is_false_positive_and_missing_face_remains_denominator(self):
        rows = [[10,10,40,40,0,0,0,0,0,0],[80,10,40,40,0,0,0,0,0,0]]
        result = score_image(rows,[dict(bbox=[10,10,40,40],confidence=.9),dict(bbox=[10,10,40,40],confidence=.8)])
        summary = summarize([dict(score=result,predictions=[1,2],milliseconds=1)])
        self.assertEqual((summary['tp'],summary['fp'],summary['fn']),(1,1,1))
        self.assertAlmostEqual(summary['recall'],.5)
        self.assertAlmostEqual(summary['precision'],.5)
        self.assertAlmostEqual(summary['ap_iou50_local'],.5)

    def test_invalid_box_absorbs_prediction_but_is_not_a_true_positive(self):
        rows = [[10,10,40,40,0,0,0,1,2,0]]
        result = score_image(rows,[dict(bbox=[10,10,40,40],confidence=.9)])
        self.assertEqual(result['ground_truth'],0)
        self.assertEqual(result['decisions'],[])

    def test_zero_face_dummy_is_discarded_and_next_image_is_parsed(self):
        result = annotations('empty.jpg\n0\n0 0 0 0 0 0 0 0 0 0\nface.jpg\n1\n10 10 40 40 0 0 0 0 0 0\n')
        self.assertEqual(result['empty.jpg'],[])
        self.assertEqual(result['face.jpg'][0][:4],[10,10,40,40])

    def test_wider_split_has_no_overlap_even_for_small_events(self):
        names = {f'{event}/{i}.jpg':[] for event,n in [('small',2),('normal',30)] for i in range(n)}
        first = splits(names)
        self.assertEqual(first,splits(names))
        self.assertFalse(set(first['dev']) & set(first['test']))
        self.assertIn('small/0.jpg',first['dev']+first['test'])
        self.assertIn('small/1.jpg',first['dev']+first['test'])

    def test_lfw_subjects_and_enrollment_probes_are_disjoint(self):
        names = [f'lfw/person{i}/{j}.jpg' for i in range(400) for j in range(8)]
        data = make_split(names)
        self.assertFalse({s['person'] for s in data['calibration']} & {s['person'] for s in data['heldout']})
        for samples in data.values():
            enroll = {s['file'] for s in samples if s['role']=='enrollment'}
            probes = {s['file'] for s in samples if s['role']!='enrollment'}
            known = {s['person'] for s in samples if s['role']=='known_probe'}
            unknown = {s['person'] for s in samples if s['role']=='unknown_probe'}
            self.assertFalse(enroll & probes)
            self.assertFalse(known & unknown)
            self.assertEqual(len(enroll),150)
            self.assertEqual(len(probes),400)


if __name__=='__main__':
    unittest.main()
