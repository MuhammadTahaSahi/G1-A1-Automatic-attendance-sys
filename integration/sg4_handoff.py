"""Build the SG-4 -> SG-5 verification handoff from a real-recording capture.

Input is a capture made by sg4_real_replay.py (real SG1 -> SG2 -> SG3 output in
private chunks). This script:

  1. runs the native SG-4 tracker in replay mode over the whole capture,
  2. writes sg4_tracks.jsonl - the SG-4 output replay SG-5 consumes,
  3. summarizes tracking behaviour, frame/timestamp gaps and lost (occluded /
     undetected) episodes, and maps every established track to its confirmed
     student (track_map.csv),
  4. replays the tracks through SG-5 with the chosen policy so its decisions
     can be checked against what really happened,
  5. writes a blank ground-truth sheet for a person who watches the video, and
  6. optionally renders an annotated review video (--review-video).

Nothing here creates ground truth. System outputs are proposals to verify.

Example (Windows, workspace root):
  python integration/sg4_handoff.py --capture integration/output/sg4_real_replay_cr28_15min ^
      --tracker build/attendance_tracker.exe --config sg4_tracking/config/classroom.json ^
      --library app/data/galleries/cr28_2026_10_22_reference_r3/library.json ^
      --clock-start 12:24:07 --recording-note "CR #28, Thursday 8 Oct 2026, 11:55-13:05 lecture" ^
      --output integration/output/sg4_handoff_cr28_15min --review-video
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
# Works with both workspace layouts: modules/<sg> (October) and <sg> at the root (main since 28 Oct).
for module, sub in (('sg4_tracking', 'tools'), ('sg5_attendance', '')):
    for base in (ROOT/'modules', ROOT):
        if (base/module).is_dir():
            sys.path.insert(0, str(base/module/sub) if sub else str(base/module))
            break

from replay_report import analyse, clock, parse_clock, read_lines, write_track_map  # noqa: E402


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run_tracker(tracker, config, chunks, output):
    """Stream every private chunk through one tracker process (one session)."""
    with output.open('w', encoding='utf-8', newline='\n') as sink, (output.parent/'tracker.log').open('w') as log:
        process = subprocess.Popen([str(tracker), 'replay', '--config', str(config), '--input', '-', '--output', '-'],
                                   stdin=subprocess.PIPE, stdout=sink, stderr=log)
        def feed():
            try:
                for chunk in chunks:
                    with gzip.open(chunk, 'rb') as source:
                        shutil.copyfileobj(source, process.stdin, 4*1024*1024)
            finally:
                process.stdin.close()
        feeder = threading.Thread(target=feed)
        feeder.start()
        feeder.join()
        if process.wait() != 0:
            raise SystemExit('SG-4 replay failed; see tracker.log')


def capture_gaps(counts_files, fps, step):
    """Frames and timestamps from the capture side, and detection coverage."""
    rows = [json.loads(line) for path in counts_files for line in Path(path).read_text(encoding='utf-8').splitlines() if line]
    frame_gaps = [dict(after=a['frame_id'], next=b['frame_id']) for a, b in zip(rows, rows[1:]) if b['frame_id'] != a['frame_id']+1]
    source_gaps = [dict(after=a['source_frame'], next=b['source_frame']) for a, b in zip(rows, rows[1:])
                   if b['source_frame'] != a['source_frame']+step]
    detections = [r['detections'] for r in rows]
    minutes = {}
    for r in rows:
        minute = int(r['timestamp_ms']//60000)
        m = minutes.setdefault(minute, dict(frames=0, detections=0, accepted=0, known=0, proposal_ids=set()))
        m['frames'] += 1
        m['detections'] += r['detections']
        m['accepted'] += r['accepted']
        m['known'] += r['known']
        m['proposal_ids'].update(p[0] for p in r['proposals'])
    per_minute = [dict(minute=k, mean_detections=round(v['detections']/v['frames'], 1),
                       mean_quality_accepted=round(v['accepted']/v['frames'], 1),
                       known_proposals=v['known'], distinct_proposed_ids=len(v['proposal_ids']))
                  for k, v in sorted(minutes.items())]
    return rows, dict(processed_frames=len(rows), frame_id_gaps=frame_gaps, source_frame_gaps=source_gaps,
                      frames_without_detections=sum(d == 0 for d in detections),
                      detections_per_frame=dict(mean=round(statistics.fmean(detections), 2), min=min(detections), max=max(detections)),
                      known_proposals=sum(r['known'] for r in rows), unknown_results=sum(r['unknown'] for r in rows),
                      skipped_by_quality=sum(r['skipped'] for r in rows), per_minute=per_minute)


def run_sg5(tracks, roster, policy, out):
    from sg5_attendance import AttendanceEngine, Policy
    from sg5_attendance.engine import csv_text
    database = out/'sg5_attendance.sqlite'
    for suffix in ('', '-wal', '-shm'):
        Path(str(database)+suffix).unlink(missing_ok=True)
    engine = AttendanceEngine(database, roster, policy=Policy(**policy), session_id='sg4-real-replay',
                              label='SG4 real replay verification')
    try:
        for message in read_lines(tracks):
            engine.ingest(message)
        engine.finalize('completed')
        snapshot = engine.snapshot()
    finally:
        engine.close()
    (out/'sg5_attendance.csv').write_text(csv_text(snapshot), encoding='utf-8', newline='')
    return snapshot


def ground_truth_template(path, roster, snapshot, clock_start):
    status = {row['student_id']: row for row in snapshot['attendance']}
    fields = ['student_id', 'name', 'present_in_clip (yes/no/unsure)', 'arrived_clip_time (mm:ss or "before start")',
              'left_clip_time (mm:ss or "after end")', 'out_of_view_periods (mm:ss-mm:ss; ...)',
              'seat_or_position', 'face_visible_most_of_time (yes/no)', 'reviewer_notes',
              'SYSTEM_sg5_status (not truth)', 'SYSTEM_first_qualifying', 'SYSTEM_last_qualifying', 'SYSTEM_track_segments']
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for student, name in sorted(roster.items()):
            row = status.get(student, {})
            first = clock(row['first_seen_ms'], clock_start)[0] if row.get('first_seen_ms') is not None else ''
            last = clock(row['last_seen_ms'], clock_start)[0] if row.get('last_seen_ms') is not None else ''
            writer.writerow([student, name, '', '', '', '', '', '', '', row.get('status', ''), first, last, row.get('track_segments', '')])
        writer.writerow(['UNLISTED-1', '(anyone present who is not on the roster)', '', '', '', '', '', '', '', '', '', '', ''])


def review_video(video, tracks, out_path, fps, step, clock_start, roster, ffmpeg, width=1280, crf=30,
                 start_frame=0):
    """Downscaled annotated copy for a human reviewer: every processed frame, its SG-4 boxes and IDs."""
    import cv2
    import numpy as np
    src_w, src_h = 2560, 1440
    probe = subprocess.run([ffmpeg, '-hide_banner', '-i', str(video)], capture_output=True, text=True, errors='replace').stderr
    import re
    found = re.search(r'Video:.*?(\d{2,5})x(\d{2,5})', probe)
    if found:
        src_w, src_h = int(found.group(1)), int(found.group(2))
    height = round(width*src_h/src_w/2)*2
    scale = width/src_w
    out_fps = fps/step
    decoder = subprocess.Popen([ffmpeg, '-v', 'error', '-nostdin', '-i', str(video), '-map', '0:v:0',
                                '-vf', f'select=gte(n\\,{start_frame})*not(mod(n-{start_frame}\\,{step})),scale={width}:{height}', '-fps_mode', 'passthrough',
                                '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
    encoder = subprocess.Popen([ffmpeg, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}',
                                '-r', f'{out_fps}', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(crf),
                                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_path)], stdin=subprocess.PIPE)
    size = width*height*3
    frames = 0
    try:
        for message in read_lines(tracks):
            raw = decoder.stdout.read(size)
            if len(raw) != size:
                raise SystemExit(f'Review decode ended early at processed frame {frames}')
            image = np.frombuffer(raw, np.uint8).reshape(height, width, 3).copy()
            for t in message['tracks']:
                if not t['observed'] or t['state'] == 'tentative':
                    continue
                b = t['bbox']
                x, y, w, h = [int(round(v*scale)) for v in (b['x'], b['y'], b['width'], b['height'])]
                sid = t['student_id'] if t['identity_state'] == 'confirmed' else None
                color = (60, 200, 60) if sid else (0, 200, 255)
                label = f"T{t['track_id']} {roster.get(sid, sid)}" if sid else f"T{t['track_id']}"
                cv2.rectangle(image, (x, y), (x+w, y+h), color, 1, cv2.LINE_AA)
                cv2.putText(image, label, (x, max(12, y-3)), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(image, label, (x, max(12, y-3)), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1, cv2.LINE_AA)
            video_t, wall = clock(message['timestamp_ms'], clock_start)
            banner = f"clip {video_t}" + (f"  ~{wall}" if wall else '') + f"  frame {message['frame_id']}  " \
                     f"green=identity confirmed  orange=tracked, identity pending"
            # Bottom banner keeps the camera's own burned-in clock (top right) visible.
            cv2.rectangle(image, (0, height-22), (width, height), (20, 20, 20), -1)
            cv2.putText(image, banner, (6, height-7), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1, cv2.LINE_AA)
            encoder.stdin.write(image.tobytes())
            frames += 1
    finally:
        encoder.stdin.close()
        encoder.wait()
        decoder.kill()
        decoder.wait()
    if encoder.returncode != 0:
        raise SystemExit(f'Review video encoder failed with exit code {encoder.returncode}')
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--capture', required=True, help='Folder written by sg4_real_replay.py')
    parser.add_argument('--tracker', required=True)
    parser.add_argument('--config', required=True, help='SG-4 tracker configuration JSON')
    parser.add_argument('--library', required=True, help='Gallery library.json (roster) used by the capture')
    parser.add_argument('--policy', default=None, help='SG-5 policy JSON; default = classroom calibrated policy')
    parser.add_argument('--clock-start', default=None, help='Approximate wall clock at clip 00:00, e.g. 12:24:06')
    parser.add_argument('--recording-note', default='')
    parser.add_argument('--output', required=True)
    parser.add_argument('--review-video', action='store_true')
    parser.add_argument('--video', default=None, help='Override the capture video path for the review render')
    parser.add_argument('--ffmpeg', default=None)
    args = parser.parse_args()

    capture_dir = Path(args.capture).resolve()
    capture = json.loads((capture_dir/'capture.json').read_text(encoding='utf-8'))
    if 'completed_unix' not in capture:
        raise SystemExit('Capture is not complete; finish sg4_real_replay.py first')
    chunks = sorted((capture_dir/'private').glob('sg4_input_*.jsonl.gz'))
    counts = sorted((capture_dir/'counts').glob('sg3_counts_*.jsonl'))
    if len(chunks) != capture['chunks'] or len(counts) != capture['chunks']:
        raise SystemExit('Capture chunks are missing')
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    library = json.loads(Path(args.library).read_text(encoding='utf-8'))
    roster = library['roster'] if isinstance(library['roster'], dict) else {r['student_id']: r['name'] for r in library['roster']}
    (out/'roster.json').write_text(json.dumps(roster, indent=1), encoding='utf-8')
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    (out/'sg4_config.json').write_text(json.dumps(config, indent=1), encoding='utf-8')
    policy = json.loads(Path(args.policy).read_text(encoding='utf-8')) if args.policy else \
        dict(min_frames=30, min_duration_ms=1500, min_confidence=.85, max_gap_ms=1000, track_ttl_ms=5000, max_active_tracks=512)
    (out/'sg5_policy.json').write_text(json.dumps(policy, indent=1), encoding='utf-8')
    clock_start = parse_clock(args.clock_start)

    started = time.monotonic()
    tracks = out/'sg4_tracks.jsonl'
    run_tracker(Path(args.tracker), out/'sg4_config.json', chunks, tracks)
    tracker_seconds = time.monotonic()-started

    summary, track_rows, per_student = analyse(read_lines(tracks), roster, clock_start)
    write_track_map(out/'track_map.csv', track_rows, roster, clock_start)
    rows, capture_summary = capture_gaps(counts, capture['video']['fps'], capture['step'])
    lost_long = sorted((dict(track_id=r['track_id'], start=clock(e['start_ms'], clock_start)[0],
                             duration_s=round(e['duration_ms']/1000, 2), recovered=e['recovered'])
                        for r in track_rows.values() if r['established'] for e in r['lost_episodes'] if e['duration_ms'] >= 2000),
                       key=lambda x: -x['duration_s'])
    occlusions = dict(
        definition='A lost episode is a period when an established track had no matched detection '
                   '(occlusion, head down/turned away, or detector miss). The tracker cannot tell these apart.',
        lost_episodes=summary['lost_episodes'], recovered=summary['lost_episodes_recovered'],
        expired=summary['lost_episodes_expired'], recovered_gap_ms=summary['recovered_gap_ms'],
        episodes_2s_or_longer=len(lost_long), longest_episodes=lost_long[:40])
    (out/'gaps_and_occlusions.json').write_text(json.dumps(dict(capture=capture_summary, tracker_frame_id_gaps=summary['frame_id_gaps'],
                                                                 timestamp_gaps_over_1_5x=summary['timestamp_gaps_over_1_5x'],
                                                                 occlusions=occlusions), indent=1), encoding='utf-8')
    snapshot = run_sg5(tracks, roster, policy, out)
    ground_truth_template(out/'ground_truth_template.csv', roster, snapshot, clock_start)
    summary['students'] = per_student
    (out/'sg4_replay_report.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')

    review = None
    if args.review_video:
        from sg4_real_replay import ffmpeg_executable
        ffmpeg = ffmpeg_executable(args.ffmpeg)
        video = Path(args.video or capture['video']['path'])
        review = out/'review_annotated.mp4'
        frames = review_video(video, tracks, review, capture['video']['fps'], capture['step'], clock_start, roster, ffmpeg,
                              start_frame=capture['start_frame'])
        if frames != capture['processed_frames']:
            raise SystemExit('Review video frame count mismatch')

    with tracks.open('rb') as source, gzip.open(out/'sg4_tracks.jsonl.gz', 'wb', compresslevel=6) as sink:
        shutil.copyfileobj(source, sink, 4*1024*1024)
    present = [r['student_id'] for r in snapshot['attendance'] if r['status'] == 'Present']
    manifest = dict(
        handoff='SG-4 real-recording replay for SG-5 verification', created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        recording=dict(note=args.recording_note, video=capture['video'], clip_clock_start_approx=args.clock_start,
                       stream_id=capture['stream_id']),
        frames=dict(presented_in_video=capture['video']['presented_frames'], processed=capture['processed_frames'],
                    step=capture['step'], processed_fps=capture['processed_fps'],
                    frame_id_rule=capture['frame_id_rule'], timestamp_rule=capture['timestamp_rule']),
        upstream=dict(real_models=True, mocks=False, detector=capture['detector'], quality_profile=capture['profile'],
                      recognition=capture['recognition_config'], gallery_sha256=capture['gallery_sha256'],
                      gallery_students=len(roster)),
        tracker=dict(binary=str(Path(args.tracker).resolve()), binary_sha256=sha256(args.tracker), config=config,
                     replay_seconds=round(tracker_seconds, 1)),
        sg5=dict(policy=policy, present=present, present_count=len(present), roster_size=len(roster)),
        summary={k: v for k, v in summary.items() if k not in ('students', 'frame_id_gaps')},
        files={p.name: dict(bytes=p.stat().st_size, sha256=sha256(p)) for p in sorted(out.iterdir())
               if p.is_file() and p.suffix in ('.jsonl', '.gz', '.csv', '.json', '.mp4') and p.name != 'manifest.json'},
        limits=['System identities are proposals from the recogniser plus tracker voting; they are not ground truth.',
                'Absent from SG-5 means insufficient camera evidence, not proven physical absence.',
                'Wall-clock times = clip time + --clock-start; check against the camera clock burned into the frame (about 1 s precision).',
                'Per-frame face embeddings stay in the private capture folder and are not part of this handoff.'])
    (out/'manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    print(json.dumps(dict(frames=summary['frames'], tracks_established=summary['tracks_established'],
                          fragmentation_index=summary['fragmentation_index'], present=present,
                          review=str(review) if review else None), indent=1))


if __name__ == '__main__':
    main()
