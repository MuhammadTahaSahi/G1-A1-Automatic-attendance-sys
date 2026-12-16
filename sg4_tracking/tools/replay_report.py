"""Summarize an SG-4 output replay (tracks JSONL) for handoff and comparison.

Reads only the version-1 SG-4 output contract; imports no detector, recognizer
or attendance code. It reports what the tracker did, not whether it was right:
without labelled ground truth, counts such as fragmentation or lost episodes
are stability indicators, not accuracy.

  python tools/replay_report.py --tracks tracks.jsonl --report report.json \
      --track-map track_map.csv [--roster roster.json] [--clock-start 12:24:06]
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import statistics


def read_lines(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def clock(ms, start):
    """Video milliseconds -> 'mm:ss.s' and optional wall clock 'HH:MM:SS'."""
    text = f'{int(ms//60000):02d}:{(ms % 60000)/1000:04.1f}'
    if start is None:
        return text, None
    seconds = start+ms/1000
    return text, f'{int(seconds//3600) % 24:02d}:{int(seconds % 3600//60):02d}:{int(seconds % 60):02d}'


def parse_clock(value):
    if not value:
        return None
    parts = [int(p) for p in value.split(':')]
    while len(parts) < 3:
        parts.append(0)
    return parts[0]*3600+parts[1]*60+parts[2]


def percentiles(values, points=(50, 90, 99)):
    if not values:
        return {f'p{p}': None for p in points}
    ordered = sorted(values)
    return {f'p{p}': ordered[min(len(ordered)-1, int(round(p/100*(len(ordered)-1))))] for p in points}


def analyse(frames_iter, roster=None, clock_start=None):
    tracks = {}
    deleted = set()
    frame_count = 0
    first = last = None
    previous_frame = previous_ms = None
    frame_gaps, time_gaps, intervals = [], [], []
    processing = []
    observed_per_frame, confirmed_identity_per_frame = [], []
    for message in frames_iter:
        frame_count += 1
        fid, ms = message['frame_id'], message['timestamp_ms']
        if first is None:
            first = ms
        last = ms
        if previous_frame is not None:
            if fid != previous_frame+1:
                frame_gaps.append(dict(after_frame=previous_frame, next_frame=fid, missing=fid-previous_frame-1))
            intervals.append(ms-previous_ms)
        previous_frame, previous_ms = fid, ms
        processing.append(message['processing_ms'])
        observed = confirmed = 0
        for t in message['tracks']:
            tid = t['track_id']
            row = tracks.get(tid)
            if row is None:
                row = tracks[tid] = dict(track_id=tid, first_frame=fid, first_ms=t['first_seen_ms'], last_observed_ms=None,
                                         last_frame=fid, observed_frames=0, lost_frames=0, established=False,
                                         frames_seen=0, lost_episodes=[], open_lost=None, identity_segments=[],
                                         open_identity=None, ended='active')
            row['last_frame'] = fid
            row['frames_seen'] = t['frames_seen']
            if t['state'] != 'tentative':
                row['established'] = True
            if t['observed']:
                observed += 1
                row['observed_frames'] += 1
                row['last_observed_ms'] = t['last_seen_ms']
                if row['open_lost'] is not None:
                    episode = row['open_lost']
                    episode.update(end_ms=ms, recovered=True, duration_ms=ms-episode['start_ms'])
                    row['lost_episodes'].append(episode)
                    row['open_lost'] = None
            elif t['state'] == 'lost':
                row['lost_frames'] += 1
                if row['open_lost'] is None:
                    row['open_lost'] = dict(start_ms=t['last_seen_ms'], frames=0)
                row['open_lost']['frames'] += 1
            identity = t['student_id'] if t['identity_state'] == 'confirmed' else None
            segment = row['open_identity']
            if segment and segment['student_id'] != identity:
                row['identity_segments'].append(segment)
                segment = row['open_identity'] = None
            if identity:
                if segment is None:
                    segment = row['open_identity'] = dict(student_id=identity, start_ms=ms, end_ms=ms, frames=0,
                                                          observed_frames=0, confidence_sum=0.)
                segment['end_ms'] = ms
                segment['frames'] += 1
                if t['observed']:
                    confirmed += 1
                    segment['observed_frames'] += 1
                    segment['confidence_sum'] += t['confidence']
        observed_per_frame.append(observed)
        confirmed_identity_per_frame.append(confirmed)
        for tid in message['deleted_track_ids']:
            deleted.add(tid)
            row = tracks.get(tid)
            if row is None:
                continue
            row['ended'] = 'expired'
            if row['open_lost'] is not None:
                episode = row['open_lost']
                episode.update(end_ms=ms, recovered=False, duration_ms=ms-episode['start_ms'])
                row['lost_episodes'].append(episode)
                row['open_lost'] = None
            if row['open_identity']:
                row['identity_segments'].append(row['open_identity'])
                row['open_identity'] = None
    for row in tracks.values():
        if row['open_lost'] is not None:
            episode = row['open_lost']
            episode.update(end_ms=last, recovered=None, duration_ms=last-episode['start_ms'])
            row['lost_episodes'].append(episode)
        if row['open_identity']:
            row['identity_segments'].append(row['open_identity'])
        row.pop('open_lost'), row.pop('open_identity')

    established = [r for r in tracks.values() if r['established']]
    tentative_only = [r for r in tracks.values() if not r['established']]
    episodes = [e for r in established for e in r['lost_episodes']]
    recovered = [e for e in episodes if e['recovered']]
    lifetimes = [((r['last_observed_ms'] or r['first_ms'])-r['first_ms'])/1000 for r in established]
    duration_s = ((last or 0)-(first or 0))/1000
    nominal = statistics.median(intervals) if intervals else 0
    time_gaps = [dict(after_ms=None, interval_ms=i) for i in intervals if nominal and i > 1.5*nominal]
    student_tracks = defaultdict(set)
    identity_switch_tracks = 0
    for r in tracks.values():
        ids = [s['student_id'] for s in r['identity_segments']]
        for i in ids:
            student_tracks[i].add(r['track_id'])
        if len(set(ids)) > 1:
            identity_switch_tracks += 1
    mean_observed = statistics.fmean(observed_per_frame) if observed_per_frame else 0
    summary = dict(
        frames=frame_count, duration_s=round(duration_s, 3), nominal_interval_ms=nominal,
        frame_id_gaps=frame_gaps, timestamp_gaps_over_1_5x=len(time_gaps),
        tracks_created=len(tracks), tracks_established=len(established), tracks_tentative_only=len(tentative_only),
        mean_observed_tracks_per_frame=round(mean_observed, 2),
        established_tracks_per_minute=round(len(established)/max(duration_s/60, 1e-9), 2),
        fragmentation_index=round(len(established)/max(mean_observed, 1e-9), 2),
        established_lifetime_s=dict(mean=round(statistics.fmean(lifetimes), 2) if lifetimes else None,
                                    **{k: round(v, 2) if v is not None else None for k, v in percentiles(lifetimes).items()}),
        lost_episodes=len(episodes), lost_episodes_recovered=len(recovered),
        lost_episodes_expired=sum(e['recovered'] is False for e in episodes),
        recovered_gap_ms=percentiles([e['duration_ms'] for e in recovered]),
        lost_track_frames=sum(r['lost_frames'] for r in established),
        identity_confirmed_tracks=sum(bool(r['identity_segments']) for r in tracks.values()),
        identity_segments=sum(len(r['identity_segments']) for r in tracks.values()),
        tracks_with_identity_change=identity_switch_tracks,
        students_with_confirmed_track=len(student_tracks),
        mean_confirmed_identity_observations_per_frame=round(statistics.fmean(confirmed_identity_per_frame), 3) if confirmed_identity_per_frame else 0,
        processing_ms=dict(mean=round(statistics.fmean(processing), 4) if processing else None,
                           **{k: round(v, 4) if v is not None else None for k, v in percentiles(processing).items()}),
        scope='Tracker behaviour on this input only. No identity or box ground truth was used; '
              'fragmentation/lost counts are stability indicators, not accuracy.')
    per_student = {}
    for student, ids in sorted(student_tracks.items()):
        segments = [dict(s, track_id=r['track_id']) for r in tracks.values() for s in r['identity_segments'] if s['student_id'] == student]
        per_student[student] = dict(name=(roster or {}).get(student, student), tracks=sorted(ids),
                                    confirmed_observed_frames=sum(s['observed_frames'] for s in segments),
                                    first_ms=min(s['start_ms'] for s in segments), last_ms=max(s['end_ms'] for s in segments))
    return summary, tracks, per_student


def write_track_map(path, tracks, roster, clock_start):
    fields = ['track_id', 'status', 'first_seen_video', 'last_seen_video', 'first_seen_clock', 'last_seen_clock',
              'observed_frames', 'lost_frames', 'lost_episodes', 'longest_lost_s', 'ended',
              'confirmed_student_id', 'student_name', 'identity_segments', 'review_label']
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in sorted(tracks.values(), key=lambda x: x['track_id']):
            if not r['established']:
                continue
            first_v, first_c = clock(r['first_ms'], clock_start)
            last_v, last_c = clock(r['last_observed_ms'] or r['first_ms'], clock_start)
            ids = Counter()
            for s in r['identity_segments']:
                ids[s['student_id']] += s['observed_frames']
            student = ids.most_common(1)[0][0] if ids else ''
            segments = '; '.join(f"{s['student_id']} {clock(s['start_ms'], None)[0]}-{clock(s['end_ms'], None)[0]} "
                                 f"({s['observed_frames']} obs, conf {s['confidence_sum']/max(1, s['observed_frames']):.2f})"
                                 for s in r['identity_segments'])
            writer.writerow(dict(track_id=r['track_id'], status='identity confirmed' if ids else 'pending (unknown)',
                                 first_seen_video=first_v, last_seen_video=last_v, first_seen_clock=first_c,
                                 last_seen_clock=last_c, observed_frames=r['observed_frames'], lost_frames=r['lost_frames'],
                                 lost_episodes=len(r['lost_episodes']),
                                 longest_lost_s=round(max([e['duration_ms'] for e in r['lost_episodes']] or [0])/1000, 2),
                                 ended=r['ended'], confirmed_student_id=student,
                                 student_name=(roster or {}).get(student, '') if student else '',
                                 identity_segments=segments, review_label=''))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tracks', required=True, help='SG-4 output JSONL (optionally .gz)')
    parser.add_argument('--report', required=True)
    parser.add_argument('--track-map', help='CSV of established tracks and their confirmed identities')
    parser.add_argument('--roster', help='JSON {student_id: name} or [{student_id,name}]')
    parser.add_argument('--clock-start', help='Wall-clock time of video 00:00, e.g. 12:24:06')
    args = parser.parse_args()
    roster = None
    if args.roster:
        value = json.loads(Path(args.roster).read_text(encoding='utf-8-sig'))
        roster = value if isinstance(value, dict) else {r['student_id']: r['name'] for r in value}
    start = parse_clock(args.clock_start)
    summary, tracks, per_student = analyse(read_lines(args.tracks), roster, start)
    summary['students'] = per_student
    Path(args.report).write_text(json.dumps(summary, indent=1), encoding='utf-8')
    if args.track_map:
        write_track_map(args.track_map, tracks, roster, start)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('students', 'frame_id_gaps')}, indent=1))


if __name__ == '__main__':
    main()
