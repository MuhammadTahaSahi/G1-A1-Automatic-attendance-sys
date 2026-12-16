"""Local append-only review journal. Automatic snapshots remain read-only."""
import csv
import io
import sqlite3
from contextlib import closing
from datetime import datetime, timezone


def clean(value, limit=128, optional=False):
    if (not isinstance(value, str) or len(value) > limit or
            any(ord(c) < 32 for c in value) or (not optional and not value.strip())):
        raise ValueError('Invalid reviewer, comment or correction reason')
    return value.strip()


def review(path, snapshot, change=None):
    if not snapshot or snapshot['state'] not in ('completed', 'stopped', 'interrupted'):
        raise ValueError('End the session before review')
    sid = snapshot['session_id']
    rows = {r['student_id']: r for r in snapshot['attendance']}
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute('BEGIN IMMEDIATE')
        db.execute("""CREATE TABLE IF NOT EXISTS events(
            revision INTEGER PRIMARY KEY, session TEXT, student TEXT,
            decision TEXT, reviewer TEXT, reason TEXT, comment TEXT, stamp TEXT)""")
        events = [dict(r) for r in db.execute(
            'SELECT * FROM events WHERE session=? ORDER BY revision', (sid,))]
        latest = {e['student']: e for e in events}
        revision = events[-1]['revision'] if events else 0
        if change is not None:
            if (not isinstance(change, dict) or change.get('session') != sid or
                    type(change.get('revision')) is not int or change['revision'] != revision or
                    None in latest):
                raise ValueError('Session changed or finalized. Refresh review.')
            actor = clean(change.get('reviewer'))
            fields = {'session', 'reviewer', 'revision'}
            if set(change) == fields | {'confirm'}:
                if change['confirm'] is not True or set(latest) != set(rows) or not rows:
                    raise ValueError('Confirm finalization after reviewing every student')
                key, decision, reason, comment = None, 'Final', '', ''
            elif set(change) == fields | {'student', 'decision', 'reason', 'comment'}:
                key, decision = change['student'], change['decision']
                if not isinstance(key, str) or key not in rows or decision not in ('Present', 'Absent'):
                    raise ValueError('Invalid student or decision')
                previous = latest[key]['decision'] if key in latest else rows[key]['status']
                reason = clean(change['reason'], 500, decision == previous == rows[key]['status'])
                comment = clean(change['comment'], 1000, True)
            else:
                raise ValueError('Invalid review fields')
            db.execute('INSERT INTO events VALUES(NULL,?,?,?,?,?,?,?)',
                       (sid, key, decision, actor, reason, comment, datetime.now(timezone.utc).isoformat()))
            return {'ok': True}
        flags = {}
        for key, row in rows.items():
            reasons = []
            if snapshot['state'] != 'completed':
                reasons.append('Incomplete session')
            if not row['present']:
                reasons.append('Insufficient evidence')
            if row['track_segments'] > 1:
                reasons.append('Multiple tracks')
            flags[key] = reasons
        return dict(session=sid, revision=revision, flags=flags,
                    final=latest.pop(None, None), decisions=latest, history=events)


def export(snapshot, journal):
    if not journal['final']:
        raise ValueError('Finalize review before export')
    out = io.StringIO(newline='')
    writer = csv.writer(out)
    writer.writerow('session_id session_state student_id name automatic reviewed reviewer reviewed_utc reason comment finalized_by finalized_utc'.split())
    for row in snapshot['attendance']:
        item = journal['decisions'][row['student_id']]
        final = journal['final']
        values = [snapshot['session_id'], snapshot['state'], row['student_id'], row['name'],
                  row['status'], item['decision'], item['reviewer'], item['stamp'],
                  item['reason'], item['comment'], final['reviewer'], final['stamp']]
        writer.writerow("'" + v if v.lstrip().startswith(('=', '+', '-', '@')) else v for v in values)
    return out.getvalue()
