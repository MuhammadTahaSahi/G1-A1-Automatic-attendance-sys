"""Capture a real-recording SG4 input replay (SG1 -> SG2 -> SG3) from a video.

This is the expensive half of the SG-4 handoff. It decodes the recording with
FFmpeg (which honours the MP4 edit list, so frame numbers match presentation
time), runs the real detector, quality gate and recogniser, and writes the
exact version-1 SG-4 input stream in checkpointed gzip chunks. The tracker
itself runs later and cheaply on that stream (see sg4_handoff.py), so tracker
changes can be compared on identical upstream evidence.

Privacy: SG-3 attaches a 512-d face embedding to every recognised face. Those
vectors are biometric data. By default they are written only to the private
chunk files under --output/private/, which you should not share or commit. The
shareable files (counts, manifests, tracks) carry no embeddings.

Example (Windows, from the workspace root, shared .venv active):
  python integration/sg4_real_replay.py ^
     --video "H:\\CV_Video\\CR28_busy_15min_29m06s_to_44m06s.mp4" ^
     --gallery app\\data\\galleries\\cr28_2026_10_22_reference_r3\\gallery.sqlite ^
     --output integration\\output\\sg4_real_replay_cr28_15min
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
# Works with both workspace layouts: modules/<sg> (October) and <sg> at the root (main since 28 Oct).
for module in ('sg1_face_detection', 'sg2_face_quality', 'sg3_face_recognition', 'sg5_attendance'):
    for base in (ROOT/'modules', ROOT):
        if (base/module).is_dir():
            sys.path.insert(0, str(base/module))
            break
sys.path.insert(0, str(ROOT))

# Classroom calibrated settings recorded on 22 Oct 2026 (PROJECT_RECORD R17). Used
# when this checkout's app does not define the profile itself.
CLASSROOM_QUALITY = dict(min_blur_variance=30., min_mean_intensity=30., max_mean_intensity=225.,
                         max_dark_fraction=.8, max_bright_fraction=.6, max_yaw_deg=60., max_pitch_deg=55.,
                         max_roll_deg=40., max_pose_error_ratio=.2, min_quality=.4)
CLASSROOM_RECOGNITION = dict(threshold=.45, margin=.10)


def profile_settings(profile):
    """(QualityConfig, RecognitionConfig) for a session profile, from the app when it has one."""
    from dataclasses import replace
    from sg2_face_quality.config import QualityConfig
    from sg3_recognition.config import RecognitionConfig
    try:
        from app.quality_profiles import quality_config
        quality = QualityConfig(**quality_config(profile))
    except (ImportError, ValueError):
        if profile != 'classroom':
            raise
        quality = replace(QualityConfig(), **CLASSROOM_QUALITY).validate()
    try:
        from app.session_profiles import recognition_config
        recognition = RecognitionConfig(**recognition_config(profile))
    except ImportError:
        recognition = RecognitionConfig(**CLASSROOM_RECOGNITION) if profile == 'classroom' else RecognitionConfig()
    return quality, recognition

import numpy as np  # noqa: E402


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_resume(previous, capture):
    """Never combine completed chunks from different inputs or effective settings."""
    keys = ('stream_id', 'start_frame', 'end_frame', 'step', 'chunk_frames',
            'profile', 'detector', 'quality_config', 'recognition_config',
            'gallery_sha256', 'frame_id_rule', 'timestamp_rule')
    for key in keys:
        if previous.get(key) != capture.get(key):
            raise SystemExit(f'Existing capture differs in {key}; use a new --output')
    for key in ('path', 'bytes', 'sha256', 'width', 'height', 'fps', 'presented_frames'):
        if previous.get('video', {}).get(key) != capture['video'].get(key):
            raise SystemExit(f'Existing capture differs in video.{key}; use a new --output')


def ffmpeg_executable(explicit=None):
    if explicit:
        return explicit
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        found = shutil.which('ffmpeg')
        if not found:
            raise SystemExit('FFmpeg not found; pass --ffmpeg or pip install imageio-ffmpeg')
        return found


def probe(ffmpeg, video):
    """Width/height/fps from FFmpeg's own banner (no ffprobe dependency)."""
    result = subprocess.run([ffmpeg, '-hide_banner', '-i', str(video)], capture_output=True, text=True,
                            encoding='utf-8', errors='replace')
    import re
    for line in result.stderr.splitlines():
        if 'Video:' in line:
            size = re.search(r'(\d{2,5})x(\d{2,5})', line)
            fps = re.search(r'([\d.]+) fps', line)
            if size and fps:
                return int(size.group(1)), int(size.group(2)), float(fps.group(1))
    raise SystemExit('Could not read video stream geometry from FFmpeg')


class Decoder(threading.Thread):
    """Decode presented frames [start, end) with stride; bounded two-frame queue."""
    def __init__(self, ffmpeg, video, width, height, fps, start, end, step):
        super().__init__(daemon=True)
        self.args = ffmpeg, video, width, height, fps, start, end, step
        self.items = queue.Queue(maxsize=3)
        self.error = None

    def run(self):
        ffmpeg, video, width, height, fps, start, end, step = self.args
        command = [ffmpeg, '-v', 'error', '-nostdin', '-ss', f'{start/fps:.6f}', '-i', str(video),
                   '-map', '0:v:0', '-frames:v', str(end-start), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
        size = width*height*3
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for index in range(start, end):
                raw = process.stdout.read(size)
                if len(raw) != size:
                    self.items.put(('short', index))
                    return
                if (index-start) % step == 0:
                    self.items.put((index, np.frombuffer(raw, np.uint8).reshape(height, width, 3)))
        except BaseException as error:  # surfaced to the consumer
            self.error = error
        finally:
            process.stdout.close()
            process.kill()
            self.items.put(None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--video', required=True)
    parser.add_argument('--gallery', required=True, help='Enrolled SG-3 gallery.sqlite')
    parser.add_argument('--output', required=True)
    parser.add_argument('--profile', default='classroom', choices=['standard', 'camera_tolerant', 'classroom'])
    parser.add_argument('--detector', default='yunet', choices=['yunet', 'yunet_classroom', 'scrfd'])
    parser.add_argument('--step', type=int, default=1, help='Process every Nth presented frame (1 = native rate)')
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--end-frame', type=int, default=0, help='Exclusive; 0 = whole video')
    parser.add_argument('--chunk-frames', type=int, default=1500)
    parser.add_argument('--stream-id', default=None)
    parser.add_argument('--ffmpeg', default=None)
    parser.add_argument('--skip-hash', action='store_true', help='Skip SHA-256 of the video (faster restart)')
    args = parser.parse_args()
    if args.step < 1 or args.chunk_frames < 1:
        raise SystemExit('step and chunk-frames must be positive')

    from app.models import Models

    video = Path(args.video).resolve()
    out = Path(args.output).resolve()
    private = out/'private'
    private.mkdir(parents=True, exist_ok=True)
    ffmpeg = ffmpeg_executable(args.ffmpeg)
    width, height, fps = probe(ffmpeg, video)
    # FFmpeg reports presentation duration after the edit list; count frames from it.
    duration = subprocess.run([ffmpeg, '-hide_banner', '-i', str(video)], capture_output=True, text=True,
                              encoding='utf-8', errors='replace').stderr
    import re
    match = re.search(r'Duration: (\d+):(\d+):([\d.]+)', duration)
    total = round((int(match.group(1))*3600+int(match.group(2))*60+float(match.group(3)))*fps) if match else 0
    end = args.end_frame or total
    if not 0 <= args.start_frame < end:
        raise SystemExit('Invalid frame range')
    stream = args.stream_id or ('real-'+video.stem.replace(' ', '_'))[:128]

    quality, recognition = profile_settings(args.profile)
    capture = dict(schema=1, purpose='Real-recording SG-4 input replay (SG1->SG2->SG3, no mocks)',
                   video=dict(path=str(video), name=video.name, bytes=video.stat().st_size,
                              sha256=None if args.skip_hash else sha256(video),
                              width=width, height=height, fps=fps, presented_frames=total),
                   stream_id=stream, start_frame=args.start_frame, end_frame=end, step=args.step,
                   processed_fps=fps/args.step, chunk_frames=args.chunk_frames,
                   frame_id_rule='sequential processed-frame counter from 0 (SG-5 treats frame_id gaps as breaks)',
                   timestamp_rule='round(source_frame*1000/fps) relative to the start of this video file',
                   decoder=dict(tool='ffmpeg', path=ffmpeg, honours_edit_list=True),
                   profile=args.profile, detector=args.detector, quality_config=asdict(quality),
                   recognition_config=recognition.as_dict(), gallery=str(Path(args.gallery).resolve()),
                   gallery_sha256=sha256(args.gallery), machine=dict(platform=sys.platform, cpus=os.cpu_count()),
                   started_unix=time.time())
    manifest_path = out/'capture.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding='utf-8'))
        validate_resume(previous, capture)
        capture['started_unix'] = previous['started_unix']
    manifest_path.write_text(json.dumps(capture, indent=1), encoding='utf-8')

    try:
        models = Models(out/'work', args.gallery, detector=args.detector,
                        quality_config=quality, recognition_config=recognition)
    except TypeError:
        # Older app.models: no recognition_config argument; rebuild SG3 with it.
        from sg3_recognition.pipeline import Pipeline as RecognitionPipeline
        models = Models(out/'work', args.gallery, detector=args.detector, quality_config=quality)
        models.recognition = RecognitionPipeline(models.embedder, models.gallery, recognition, models.faces.root)

    sources = list(range(args.start_frame, end, args.step))
    chunks = [sources[i:i+args.chunk_frames] for i in range(0, len(sources), args.chunk_frames)]
    started = time.monotonic()
    done_frames = 0
    for number, chunk in enumerate(chunks):
        target = private/f'sg4_input_{number:04d}.jsonl.gz'
        counts_target = out/'counts'/f'sg3_counts_{number:04d}.jsonl'
        if target.exists() and counts_target.exists():
            done_frames += len(chunk)
            continue
        counts_target.parent.mkdir(exist_ok=True)
        first_id = number*args.chunk_frames
        decoder = Decoder(ffmpeg, video, width, height, fps, chunk[0], chunk[-1]+1, args.step)
        decoder.start()
        partial, partial_counts = target.with_suffix('.part'), counts_target.with_suffix('.part')
        with gzip.open(partial, 'wt', encoding='utf-8', compresslevel=3) as sink, \
                partial_counts.open('w', encoding='utf-8') as counter:
            position = 0
            while True:
                item = decoder.items.get(timeout=120)
                if item is None:
                    break
                if item[0] == 'short':
                    raise SystemExit(f'Decoder ended early at source frame {item[1]}')
                source_frame, image = item
                if source_frame != chunk[position]:
                    raise SystemExit(f'Decoder order mismatch: {source_frame} != {chunk[position]}')
                frame_id = first_id+position
                timestamp = round(source_frame*1000/fps)
                t0 = time.perf_counter()
                sg1, sg2 = models.detect_and_filter(image, frame_id, timestamp, stream)
                t1 = time.perf_counter()
                sg3, audit = models.recognition.process(sg2)
                t2 = time.perf_counter()
                sink.write(json.dumps(sg3, separators=(',', ':'), allow_nan=False)+'\n')
                statuses = [face['status'] for face in audit['faces']]
                counter.write(json.dumps(dict(
                    frame_id=frame_id, source_frame=source_frame, timestamp_ms=timestamp,
                    detections=len(sg1['faces']), accepted=sum(f['accepted'] for f in sg2['faces']),
                    known=statuses.count('known'), unknown=statuses.count('unknown'), skipped=statuses.count('skipped'),
                    proposals=[[d['student_id'], round(d['similarity'], 4)] for d in sg3['detections']
                               if d['student_id'] not in (None, 'UNKNOWN')],
                    sg1_ms=round((t1-t0)*1000, 1), sg3_ms=round((t2-t1)*1000, 1)), separators=(',', ':'))+'\n')
                position += 1
            if decoder.error:
                raise decoder.error
            if position != len(chunk):
                raise SystemExit(f'Chunk {number} incomplete: {position}/{len(chunk)}')
        os.replace(partial, target)
        os.replace(partial_counts, counts_target)
        done_frames += len(chunk)
        rate = done_frames/max(1e-6, time.monotonic()-started)
        print(f'chunk {number+1}/{len(chunks)} done, {done_frames}/{len(sources)} frames, '
              f'{rate:.2f} fps, eta {(len(sources)-done_frames)/max(rate, 1e-6)/60:.1f} min', flush=True)
    models.close()
    capture.update(completed_unix=time.time(), processed_frames=len(sources), chunks=len(chunks))
    manifest_path.write_text(json.dumps(capture, indent=1), encoding='utf-8')
    print('capture complete', flush=True)


if __name__ == '__main__':
    main()
