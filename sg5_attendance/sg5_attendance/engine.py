"""Temporal attendance fusion; no image, embedding, model or GPU dependencies."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import uuid
from .protocol import canonical, roster, validate


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


@dataclass(frozen=True)
class Policy:
    min_frames: int = 60
    min_duration_ms: int = 3000
    min_confidence: float = .8
    max_gap_ms: int = 1000
    track_ttl_ms: int = 5000
    max_active_tracks: int = 512

    def __post_init__(self):
        for key, low, high in (('min_frames', 1, 100000), ('min_duration_ms', 0, 3600000),
                               ('max_gap_ms', 1, 60000), ('track_ttl_ms', 1500, 3600000),
                               ('max_active_tracks', 1, 4096)):
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError('Invalid attendance policy: '+key)
        if isinstance(self.min_confidence, bool) or not isinstance(self.min_confidence, (int, float)) or not math.isfinite(self.min_confidence) or not 0 <= self.min_confidence <= 1:
            raise ValueError('Invalid minimum confidence')


def blank(key, name):
    return dict(student_id=key, name=name, present=False, observed_frames=0, qualifying_frames=0,
                confidence_sum=0., first_seen_ms=None, last_seen_ms=None,
                first_received_utc=None, last_received_utc=None,
                streak_frames=0, streak_start_ms=None, streak_last_frame=None, streak_last_ms=None,
                best_streak_frames=0, best_streak_duration_ms=0, confirmed_at_ms=None)


class AttendanceEngine:
    def __init__(self, database, students=None, *, policy=None, session_id=None, label='Attendance session',
                 gallery_digest=None, resume=False):
        from .lease import WriterLease
        self.db = None
        self.lease = WriterLease(Path(database).resolve())
        try:
            self._initialize(database, students, policy=policy, session_id=session_id, label=label,
                             gallery_digest=gallery_digest, resume=resume)
        except BaseException:
            if self.db:
                self.db.close()
            self.lease.close()
            raise

    def _initialize(self, database, students=None, *, policy=None, session_id=None, label='Attendance session',
                    gallery_digest=None, resume=False):
        self.session_id = session_id or uuid.uuid4().hex
        if not isinstance(self.session_id, str) or not 1 <= len(self.session_id) <= 128:
            raise ValueError('Invalid session ID')
        if not isinstance(label, str) or not 1 <= len(label) <= 128:
            raise ValueError('Session name must be 1..128 characters')
        names = roster(students) if not resume else None
        self.path = Path(database).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=10)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY, label TEXT NOT NULL, started_utc TEXT NOT NULL,
                ended_utc TEXT, state TEXT NOT NULL, policy_json TEXT NOT NULL,
                roster_json TEXT NOT NULL, gallery_digest TEXT, checkpoint_json TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS attendance (
                session_id TEXT NOT NULL, student_id TEXT NOT NULL, evidence_json TEXT NOT NULL,
                PRIMARY KEY(session_id,student_id));
            CREATE TABLE IF NOT EXISTS track_evidence (
                session_id TEXT NOT NULL, track_id INTEGER NOT NULL, student_id TEXT NOT NULL,
                first_ms INTEGER NOT NULL, last_ms INTEGER NOT NULL, qualifying_frames INTEGER NOT NULL,
                confidence_sum REAL NOT NULL, PRIMARY KEY(session_id,track_id,student_id));
        ''')
        existing = self.db.execute('SELECT policy_json,roster_json,state,checkpoint_json,gallery_digest FROM sessions WHERE session_id=?', (self.session_id,)).fetchone()
        if existing:
            if not resume or existing[2] != 'running':
                self.db.close()
                raise ValueError('Session exists or is finalized; use explicit resume for an interrupted running session')
            self.policy = Policy(**json.loads(existing[0]))
            stored_roster = json.loads(existing[1])
            if (students is not None and roster(students) != stored_roster or policy is not None and policy != self.policy or
                    gallery_digest is not None and gallery_digest != existing[4]):
                self.db.close()
                raise ValueError('Cannot change policy, roster or gallery when resuming')
            self.students = {row[0]: json.loads(row[1]) for row in self.db.execute('SELECT student_id,evidence_json FROM attendance WHERE session_id=?', (self.session_id,))}
            self.checkpoint = json.loads(existing[3])
        else:
            if resume:
                self.db.close()
                raise ValueError('Session does not exist')
            self.policy = policy or Policy()
            self.students = {key: blank(key, name) for key, name in names.items()}
            self.checkpoint = dict(stream_id=None, frame_id=None, timestamp_ms=None, last_hash=None,
                                   highest_track_id=0, active={}, processed_frames=0, input_gaps=0,
                                   ignored_unknown=0, ignored_unlisted=0, ignored_unreliable=0)
            with self.db:
                self.db.execute('INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?)',
                                (self.session_id, label, utc_now(), None, 'running', canonical(asdict(self.policy)),
                                 canonical(names), gallery_digest, canonical(self.checkpoint)))
                self.db.executemany('INSERT INTO attendance VALUES (?,?,?)',
                                    [(self.session_id, key, canonical(value)) for key, value in self.students.items()])
        self.state = 'running'

    def ingest(self, message, received_utc=None):
        if self.state != 'running':
            raise ValueError('Cannot ingest into a finalized session')
        validate(message, self.policy.max_active_tracks)
        digest = hashlib.sha256(canonical(message).encode('utf-8')).hexdigest()
        previous = self.checkpoint
        frame, timestamp = message['frame_id'], message['timestamp_ms']
        if previous['stream_id'] is not None:
            if message['stream_id'] != previous['stream_id']:
                raise ValueError('A session supports one camera stream; start a new session')
            if frame == previous['frame_id'] and digest == previous['last_hash']:
                return False  # Latest retransmission is idempotent, including after restart.
            if frame <= previous['frame_id'] or timestamp <= previous['timestamp_ms']:
                raise ValueError('Duplicate, conflicting or out-of-order frame')
        # Prepare all changes off to the side. A rejected frame or failed commit changes no live state.
        cp = dict(previous)
        current_ids = {str(t['track_id']) for t in message['tracks']}
        cp['active'] = {k: dict(v) for k, v in previous['active'].items()
                        if k in current_ids or timestamp-v['updated_ms'] <= self.policy.track_ttl_ms}
        highest = previous['highest_track_id']
        new_ids = []
        for track in message['tracks']:
            key = str(track['track_id'])
            old = cp['active'].get(key)
            if old is None:
                if track['track_id'] <= highest:
                    raise ValueError('Retired track ID was reused; start a new session after tracker restart')
                new_ids.append(track['track_id'])
            elif (track['frames_seen'] < old['hits'] or track['first_seen_ms'] != old['first_ms'] or
                  track['last_seen_ms'] < old['last_ms'] or
                  track['observed'] and track['frames_seen'] <= old['hits']):
                raise ValueError('Track history regressed or an observation did not increase frames_seen')
            cp['active'][key] = dict(hits=track['frames_seen'], first_ms=track['first_seen_ms'],
                                    last_ms=track['last_seen_ms'], updated_ms=timestamp)
        for key in message['deleted_track_ids']:
            cp['active'].pop(str(key), None)
        if len(cp['active']) > self.policy.max_active_tracks:
            raise ValueError('Active track history capacity exceeded')
        cp['highest_track_id'] = max([highest]+new_ids+message['deleted_track_ids'])
        cp.update(stream_id=message['stream_id'], frame_id=frame, timestamp_ms=timestamp, last_hash=digest,
                  processed_frames=previous['processed_frames']+1)
        if previous['frame_id'] is not None:
            cp['input_gaps'] += max(0, frame-previous['frame_id']-1)
        touched, qualified, segments = {}, set(), []
        received = received_utc or utc_now()
        for track in message['tracks']:
            if not track['observed']:
                continue  # Predicted boxes never contribute attendance evidence.
            identity = track['student_id']
            if identity is None or track['identity_state'] != 'confirmed':
                cp['ignored_unknown'] += 1
                continue
            if identity not in self.students:
                cp['ignored_unlisted'] += 1
                continue
            row = touched.setdefault(identity, dict(self.students[identity]))
            row['observed_frames'] += 1
            eligible = track['state'] == 'confirmed' and track['confidence'] >= self.policy.min_confidence
            if not eligible:
                cp['ignored_unreliable'] += 1
                continue
            qualified.add(identity)
            continuous = (row['streak_last_frame'] == frame-1 and row['streak_last_ms'] is not None and
                          timestamp-row['streak_last_ms'] <= self.policy.max_gap_ms)
            if continuous:
                row['streak_frames'] += 1
            else:
                row['streak_frames'], row['streak_start_ms'] = 1, timestamp
            row['streak_last_frame'], row['streak_last_ms'] = frame, timestamp
            row['qualifying_frames'] += 1
            row['confidence_sum'] += track['confidence']
            if row['first_seen_ms'] is None:
                row['first_seen_ms'], row['first_received_utc'] = timestamp, received
            row['last_seen_ms'], row['last_received_utc'] = timestamp, received
            duration = timestamp-row['streak_start_ms']
            row['best_streak_frames'] = max(row['best_streak_frames'], row['streak_frames'])
            row['best_streak_duration_ms'] = max(row['best_streak_duration_ms'], duration)
            if not row['present'] and row['streak_frames'] >= self.policy.min_frames and duration >= self.policy.min_duration_ms:
                row['present'], row['confirmed_at_ms'] = True, timestamp
            segments.append((self.session_id, track['track_id'], identity, timestamp, timestamp, 1, track['confidence']))
        for identity, old in self.students.items():
            if identity not in qualified and old['streak_frames']:
                row = touched.setdefault(identity, dict(old))
                row.update(streak_frames=0, streak_start_ms=None, streak_last_frame=None, streak_last_ms=None)
        with self.db:
            self.db.executemany('UPDATE attendance SET evidence_json=? WHERE session_id=? AND student_id=?',
                                [(canonical(value), self.session_id, key) for key, value in touched.items()])
            self.db.executemany('''INSERT INTO track_evidence VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(session_id,track_id,student_id) DO UPDATE SET
                last_ms=excluded.last_ms, qualifying_frames=qualifying_frames+1,
                confidence_sum=confidence_sum+excluded.confidence_sum''', segments)
            self.db.execute('UPDATE sessions SET checkpoint_json=? WHERE session_id=?', (canonical(cp), self.session_id))
        self.students.update(touched)
        self.checkpoint = cp
        return True

    def snapshot(self):
        return read_session(self.path, self.session_id)

    def finalize(self, state='completed'):
        if state not in ('completed', 'stopped', 'interrupted'):
            raise ValueError('Invalid final state')
        if self.state == 'running':
            checkpoint = dict(self.checkpoint, active={})
            with self.db:
                self.db.execute('UPDATE sessions SET state=?,ended_utc=?,checkpoint_json=? WHERE session_id=?', (state, utc_now(), canonical(checkpoint), self.session_id))
            self.state = state
            self.checkpoint = checkpoint

    def close(self):
        self.db.close()
        self.lease.close()


def read_session(database, session_id):
    connection = sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro', uri=True, timeout=5)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            connection.execute('BEGIN')
            row = connection.execute('SELECT * FROM sessions WHERE session_id=?', (session_id,)).fetchone()
            if row is None:
                raise ValueError('Session does not exist')
            result = dict(row)
            result['policy'] = json.loads(result.pop('policy_json'))
            result['roster'] = json.loads(result.pop('roster_json'))
            result['diagnostics'] = json.loads(result.pop('checkpoint_json'))
            result['active_tracks'] = len(result['diagnostics'].pop('active'))
            result['attendance'] = []
            counts = {r[0]: r[1] for r in connection.execute('SELECT student_id,COUNT(*) FROM track_evidence WHERE session_id=? GROUP BY student_id', (session_id,))}
            for stored in connection.execute('SELECT evidence_json FROM attendance WHERE session_id=? ORDER BY student_id', (session_id,)):
                student = json.loads(stored[0])
                student['average_confidence'] = student['confidence_sum']/student['qualifying_frames'] if student['qualifying_frames'] else None
                student['track_segments'] = counts.get(student['student_id'], 0)
                student['status'] = 'Present' if student['present'] else 'Not yet confirmed' if row['state'] == 'running' else 'Absent'
                result['attendance'].append(student)
            return result
    finally:
        connection.close()


def csv_text(snapshot):
    import io
    output = io.StringIO(newline='')
    fields = ['session_id', 'student_id', 'name', 'status', 'first_seen_ms', 'last_seen_ms',
              'qualifying_frames', 'observed_frames', 'average_confidence', 'best_streak_frames',
              'best_streak_duration_ms', 'track_segments', 'first_received_utc', 'last_received_utc',
              'session_state', 'gallery_digest']
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in snapshot['attendance']:
        item = {key: row.get(key) for key in fields}
        item.update(session_id=snapshot['session_id'], session_state=snapshot['state'], gallery_digest=snapshot['gallery_digest'])
        # Prevent spreadsheet formulas in user-supplied IDs and names.
        for key in ('student_id', 'name'):
            if item[key].startswith(('=', '+', '-', '@', '\t', '\r')):
                item[key] = "'"+item[key]
        writer.writerow(item)
    return output.getvalue()
