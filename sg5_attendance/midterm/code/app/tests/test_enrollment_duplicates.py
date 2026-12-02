from pathlib import Path
import shutil
import tempfile
import unittest
from app.enrollment import import_folder
from app.common import ROOT,read_json
from sg3_recognition.gallery import Gallery
from sg3_recognition.model import default_profile


class EnrollmentDuplicatesTests(unittest.TestCase):
    def test_copies_cannot_inflate_reference_count_or_weight_centroid(self):
        source = ROOT/'app/data/demo_students/DEMO001/portrait.jpg'
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            photos = root/'photos'/'S001'
            photos.mkdir(parents=True)
            for name in ('front.jpg','copy.jpg','another_copy.jpg'):
                shutil.copyfile(source,photos/name)
            library = import_folder(root/'photos',root/'gallery',detector='yunet_classroom')
            self.assertEqual(library['photo_counts'],{'S001':1})
            self.assertEqual(library['accepted_photos'],1)
            self.assertEqual(library['enrollment_detector']['name'],'yunet')
            self.assertEqual(library['detector_config']['max_input_width'],960)
            report = read_json(Path(library['report']))
            self.assertEqual(report['rejection_counts'],{'duplicate_photo':2})
            gallery = Gallery.load(library['gallery'],default_profile())
            self.assertEqual(gallery.sample_counts,{'S001':1})


if __name__=='__main__':
    unittest.main()
