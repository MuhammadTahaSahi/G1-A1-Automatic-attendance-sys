"""Capture provenance and review-frame alignment; no face/model fixtures."""
import copy
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from integration.sg4_real_replay import validate_resume
from integration import sg4_handoff


class ReplayToolTests(unittest.TestCase):
    def test_resume_requires_identical_inputs_and_effective_configuration(self):
        capture = dict(stream_id='clip', start_frame=5, end_frame=100, step=2,
                       chunk_frames=20, profile='classroom', detector='yunet',
                       quality_config={'min_quality': .4}, recognition_config={'threshold': .45},
                       gallery_sha256='gallery-one', frame_id_rule='sequential', timestamp_rule='source',
                       video=dict(path='video.mp4', bytes=100, sha256='video-one', width=64,
                                  height=48, fps=25, presented_frames=100))
        validate_resume(copy.deepcopy(capture), capture)
        for field in ('quality_config', 'recognition_config', 'gallery_sha256', 'step'):
            changed = copy.deepcopy(capture)
            changed[field] = 'different'
            with self.subTest(field=field), self.assertRaisesRegex(SystemExit, field):
                validate_resume(capture, changed)
        for field in capture['video']:
            changed = copy.deepcopy(capture)
            changed['video'][field] = 'different'
            with self.subTest(video_field=field), self.assertRaisesRegex(SystemExit, 'video.'+field):
                validate_resume(capture, changed)

    def render(self, encoder_code=0):
        calls = []
        class Process:
            def __init__(self, command, **kwargs):
                calls.append(command)
                self.stdout = io.BytesIO(bytes(64*48*3))
                self.stdin = io.BytesIO()
                self.returncode = encoder_code if '-c:v' in command else 0
            def wait(self): return self.returncode
            def kill(self): pass
        with tempfile.TemporaryDirectory() as temp:
            tracks = Path(temp)/'tracks.jsonl'
            tracks.write_text(json.dumps(dict(frame_id=0, timestamp_ms=200, tracks=[]))+'\n')
            with patch.object(sg4_handoff.subprocess, 'run', return_value=subprocess.CompletedProcess([], 1, stderr='Video: rawvideo, 64x48, 25 fps')), \
                 patch.object(sg4_handoff.subprocess, 'Popen', side_effect=Process):
                result = sg4_handoff.review_video('input.mp4', tracks, Path(temp)/'review.mp4',
                    25, 2, None, {}, 'ffmpeg', width=64, start_frame=5)
        return result, calls

    def test_review_filter_preserves_nonzero_source_start_and_stride(self):
        frames, calls = self.render()
        self.assertEqual(frames, 1)
        graph = calls[0][calls[0].index('-vf')+1]
        self.assertIn('gte(n\\,5)*not(mod(n-5\\,2))', graph)
        self.assertIn('scale=64:48', graph)

    def test_failed_encoder_is_not_reported_as_success(self):
        with self.assertRaisesRegex(SystemExit, 'encoder failed'):
            self.render(1)

    def test_real_ffmpeg_review_uses_frames_five_seven_and_nine(self):
        import imageio_ffmpeg
        import numpy as np
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video, tracks, review = root/'colors.mkv', root/'tracks.jsonl', root/'review.mp4'
            frames = np.zeros((12, 48, 64, 3), dtype=np.uint8)
            for n in range(12): frames[n, :, :, 2] = n*20
            subprocess.run([ffmpeg, '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                '-s', '64x48', '-r', '10', '-i', '-', '-c:v', 'ffv1', str(video)],
                input=frames.tobytes(), check=True, timeout=30)
            tracks.write_text(''.join(json.dumps(dict(frame_id=i, timestamp_ms=n*100, tracks=[]))+'\n'
                                      for i, n in enumerate((5, 7, 9))))
            count = sg4_handoff.review_video(video, tracks, review, 10, 2, None, {}, ffmpeg,
                                             width=64, start_frame=5)
            self.assertEqual(count, 3)
            raw = subprocess.run([ffmpeg, '-v', 'error', '-i', str(review), '-f', 'rawvideo',
                '-pix_fmt', 'bgr24', '-'], capture_output=True, check=True, timeout=30).stdout
            rendered = np.frombuffer(raw, np.uint8).reshape(-1, 48, 64, 3)
            self.assertEqual(len(rendered), 3)
            for image, expected in zip(rendered, (100, 140, 180)):
                self.assertLess(abs(float(image[:10, :, 2].mean())-expected), 6)


if __name__ == '__main__':
    unittest.main()
