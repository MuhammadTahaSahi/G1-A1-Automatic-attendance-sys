"""Local pipeline adapter: validated JSON interfaces, bounded files, native SG4 process."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from .common import ROOT, TRACKER, atomic_json, read_json
from .capture import LatestCamera, open_camera
from .diagnostics import DiagnosticLog, observations, save_preview
from .trackers import TRACKER_ALGORITHMS, validate_tracker, tracker_config
from .quality_profiles import DEFAULT_QUALITY_PROFILE, resolve_quality


def probe(config,workspace):
    """Explicit camera check, isolated from models and attendance."""
    import cv2
    workspace=Path(workspace)
    capture=reader=None
    atomic_json(workspace/'status.json',dict(state='starting',frames=0))
    try:
        capture,camera_info=open_camera(config['camera'],config['camera_resolution'],config.get('camera_backend','auto'))
        reader=LatestCamera(capture)
        item=reader.next(0,timeout=9.)
        if item is None:
            raise RuntimeError(reader.error or 'Camera opened but did not deliver an image within 9 seconds. Try DirectShow or another camera index.')
        _,image,_=item
        fps=capture.get(cv2.CAP_PROP_FPS)
        source=dict(width=image.shape[1],height=image.shape[0],fps=fps if math.isfinite(fps) and fps>0 else 0.,
                    **camera_info,type='webcam')
        save_preview(workspace,image,frame_id=0,timestamp_ms=0,context=config['context'],
                     details=dict(tracks=[],faces=[],live={},source=source))
        atomic_json(workspace/'status.json',dict(state='completed',frames=1,source=source))
        return 0
    except Exception as error:
        atomic_json(workspace/'status.json',dict(state='failed',error=str(error),frames=0))
        return 1
    finally:
        if reader is not None:
            reader.close()
        elif capture is not None:
            capture.release()


def run(config, workspace):
    import cv2
    from sg5_attendance import AttendanceEngine, Policy
    from sg5_attendance.engine import csv_text
    from .models import Models, tracker_for_recognizer
    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    capture = models = tracker = engine = latest_camera = diagnostic = None
    state, error, frames = 'completed', None, 0
    counts = [dict(frames=0, detections=0), dict(frames=0, accepted=0, rejected=0),
              dict(frames=0, known=0, unknown=0, skipped=0), dict(frames=0, observed=0), dict(frames=0, present=0)]
    timings = [0.]*5
    last_publish = 0.
    started = time.monotonic()
    provenance, source_info, live, rejection_totals = {}, {}, {}, {}
    dropped, source_sequence, last_frame = 0, 0, None
    last_latency = 0.
    phase='loading_models'
    def publish(state):
        if state in ('starting','running') and (workspace/'stop').exists():
            state='stopping'
        atomic_json(workspace/'status.json', dict(state=state, frames=frames, stages=counts,
                   mean_stage_ms=[v/max(1,frames) for v in timings], elapsed_seconds=time.monotonic()-started,
                   processing_fps=frames/max(.001,time.monotonic()-started), error=error,
                   tracker_pid=tracker.pid if tracker else None, provenance=provenance, source=source_info,
                   live=live, quality_reasons=rejection_totals, dropped_capture_frames=dropped,
                   preview_latency_ms=last_latency, phase=phase, updated_unix_ms=round(time.time()*1000)))
    try:
        if not TRACKER.is_file():
            raise RuntimeError('Native SG4 tracker is not built: '+str(TRACKER))
        publish('starting')
        # Old saved configurations predate selection and used SCRFD.
        effective_quality = resolve_quality(config)
        models = Models(workspace, config['library']['gallery'], detector=config.get('detector','scrfd'),
                        quality_config=effective_quality)
        if models.gallery.digest != config['library']['gallery_digest']:
            raise ValueError('Selected gallery changed; import photos again before starting')
        if set(models.gallery.ids) != set(config['library']['roster']):
            raise ValueError('Roster and recognition gallery disagree')
        # Older saved sessions reproduce the original algorithm. New sessions
        # freeze the chosen profile in their config rather than reading a mutable
        # default midway through the run.
        selected_tracker=validate_tracker(config.get('tracker','legacy'))
        effective_tracker=config.get('tracker_config',tracker_for_recognizer(tracker_config(selected_tracker),config['library'].get('recognizer','mobilefacenet_w600k')))
        if effective_tracker.get('association_algorithm','legacy')!=TRACKER_ALGORITHMS[selected_tracker]:
            raise ValueError('Tracker profile and configuration disagree')
        tracker_path=workspace/'tracker_config.json'
        atomic_json(tracker_path,effective_tracker)
        provenance = dict(detector=models.provenance, detector_config=models.detector_config, recognition=models.embedder.profile,
                          recognition_provider=models.embedder.provider,
                          recognition_config=models.recognition_config.as_dict(),
                          quality_profile=config.get('quality_profile',DEFAULT_QUALITY_PROFILE),
                          quality_config=asdict(effective_quality),
                          gallery_digest=models.gallery.digest, tracker_sha256=hashlib.sha256(TRACKER.read_bytes()).hexdigest(),
                          tracker_algorithm=selected_tracker,tracker_config=effective_tracker,
                          attendance_backend='CPU / Python / SQLite', integration_transport='validated JSON + native SG4 stdin/stdout')
        engine = AttendanceEngine(config['database'], config['library']['roster'],
                                  policy=Policy(**config['policy']), session_id=config['session_id'],
                                  label=config['label'], gallery_digest=models.gallery.digest)
        with (workspace/'tracker.log').open('w', encoding='utf-8') as stderr:
            tracker = subprocess.Popen([str(TRACKER), 'replay', '--config', str(tracker_path)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True, encoding='utf-8', bufsize=1,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            responses = queue.Queue(maxsize=2)
            def read_tracker():
                for line in tracker.stdout:
                    responses.put(line)
                responses.put(None)
            reader = threading.Thread(target=read_tracker, daemon=True)
            reader.start()
            publish('starting')
            camera = config['source_type'] == 'webcam'
            camera_info={}
            if camera:
                phase='opening_camera'
                publish('starting')
                capture,camera_info=open_camera(config['camera'],config.get('camera_resolution','1920x1080'),config.get('camera_backend','auto'))
            else:
                capture = cv2.VideoCapture(config['source'])
            if not capture.isOpened():
                raise RuntimeError('Cannot open selected camera or video')
            reported_fps = capture.get(cv2.CAP_PROP_FPS)
            fps = reported_fps
            fps = fps if 0 < fps <= 1000 else 30.
            previous_time, start_capture = -1, time.monotonic()
            if camera:
                latest_camera=LatestCamera(capture)
            if config.get('diagnostics',True):
                diagnostic=DiagnosticLog(workspace)
            while not config.get('max_frames', 0) or frames < config['max_frames']:
                if (workspace/'stop').exists():
                    state = 'stopped'
                    break
                if camera:
                    item=latest_camera.next(source_sequence,timeout=9. if frames==0 else 3.)
                    okay=item is not None
                    if okay:
                        sequence,image,captured_at=item
                        dropped+=max(0,sequence-source_sequence-1)
                        source_sequence=sequence
                else:
                    okay,image=capture.read()
                    captured_at=time.monotonic()
                if not okay:
                    if (workspace/'stop').exists():
                        state='stopped'
                        break
                    if camera or frames == 0:
                        raise RuntimeError((latest_camera.error if camera else None) or 'Source stopped delivering frames. Check the camera connection, index and driver.')
                    break
                timestamp = round((captured_at-start_capture)*1000) if camera else round(frames*1000/fps)
                timestamp = max(timestamp, previous_time+1)
                previous_time = timestamp
                source_info=dict(type=config['source_type'],width=image.shape[1],height=image.shape[0],
                                 fps=reported_fps if math.isfinite(reported_fps) and reported_fps>0 else 0.,**camera_info)
                phase='processing'
                if frames==0:
                    publish('running')
                sg1, sg2 = models.detect_and_filter(image, frames, timestamp, config['session_id'])
                timings[0] += sg1['inference_ms']
                timings[1] += sg2['processing_ms']
                sg3, audit = models.recognition.process(sg2)
                provenance['recognition_provider'] = models.embedder.provider
                timings[2] += audit['processing_ms']
                tracker.stdin.write(json.dumps(sg3, separators=(',', ':'), allow_nan=False)+'\n')
                tracker.stdin.flush()
                try:
                    line = responses.get(timeout=10)
                except queue.Empty as failure:
                    raise RuntimeError('SG4 did not respond within 10 seconds') from failure
                if line is None:
                    raise RuntimeError('SG4 exited unexpectedly; see tracker.log')
                sg4 = json.loads(line)
                timings[3] += sg4['processing_ms']
                before_attendance = time.perf_counter()
                engine.ingest(sg4)
                timings[4] += (time.perf_counter()-before_attendance)*1000
                frames += 1
                for stage in counts:
                    stage['frames'] = frames
                counts[0]['detections'] += len(sg1['faces'])
                counts[1]['accepted'] += sum(f['accepted'] for f in sg2['faces'])
                counts[1]['rejected'] += sum(not f['accepted'] for f in sg2['faces'])
                for item in audit['faces']:
                    counts[2][item['status']] += 1
                counts[3]['observed'] += sum(t['observed'] for t in sg4['tracks'])
                counts[4]['present'] = sum(s['present'] for s in engine.students.values())
                details=observations(sg2,audit,sg4,engine,min_blur_variance=effective_quality.min_blur_variance)
                live=details['live']
                for reason,count in details['quality_reasons'].items():
                    rejection_totals[reason]=rejection_totals.get(reason,0)+count
                last_latency=(time.monotonic()-captured_at)*1000
                last_frame=(image,dict(frame_id=sg4['frame_id'],timestamp_ms=timestamp,
                            context=config['session_id'],details=dict(**details,source=source_info)))
                if diagnostic:
                    diagnostic.append(dict(frame_id=sg4['frame_id'],timestamp_ms=timestamp,
                        source_sequence=source_sequence if camera else frames,
                        latency_ms=last_latency,**details))
                if frames == 1:
                    for name, message in (('sg1', sg1), ('sg2', sg2), ('sg3', sg3), ('sg4', sg4)):
                        atomic_json(workspace/(name+'_sample.json'), message)
                if time.monotonic()-last_publish >= .2:
                    save_preview(workspace,last_frame[0],**last_frame[1])
                    atomic_json(workspace/'last_tracks.json', sg4)
                    publish('running')
                    last_publish = time.monotonic()
                if config.get('realtime', True) and not camera:
                    delay = max(0., start_capture+frames/fps-time.monotonic())
                    # Short waits respond quickly to Stop; never build up a frame queue.
                    if delay:
                        time.sleep(min(delay, .1))
            tracker.stdin.close()
            tracker.wait(timeout=5)
            if tracker.returncode:
                raise RuntimeError('SG4 exited with a failure')
    except Exception as failure:
        state, error = 'interrupted', str(failure)
    finally:
        if latest_camera:
            latest_camera.close()
        elif capture is not None:
            capture.release()
        if tracker and tracker.poll() is None:
            tracker.terminate()
            try:
                tracker.wait(timeout=3)
            except subprocess.TimeoutExpired:
                tracker.kill()
                tracker.wait()
        if engine:
            engine.finalize(state)
            snapshot = engine.snapshot()
            atomic_json(workspace/'attendance.json', snapshot)
            (workspace/'attendance.csv').write_text(csv_text(snapshot), encoding='utf-8-sig', newline='')
            engine.close()
        if last_frame:
            save_preview(workspace,last_frame[0],**last_frame[1])
        if diagnostic:
            diagnostic.close()
        if models:
            models.close()
        publish(state)
    return 1 if error else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('run','import','probe'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    if args.mode == 'run':
        return run(config, args.workspace)
    if args.mode == 'probe':
        return probe(config,args.workspace)
    from .enrollment import import_folder
    try:
        result = import_folder(config['folder'], args.workspace, args.workspace/'status.json', args.workspace/'stop',
                               detector=config.get('detector','scrfd'))
        if (args.workspace/'stop').exists():
            raise RuntimeError('Photo import cancelled; previous gallery retained')
        atomic_json(args.workspace/'status.json', dict(state='completed', library=result))
        return 0
    except Exception as error:
        atomic_json(args.workspace/'status.json', dict(state='failed', error=str(error)))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
