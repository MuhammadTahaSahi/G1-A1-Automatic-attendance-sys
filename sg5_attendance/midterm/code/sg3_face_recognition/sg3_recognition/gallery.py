"""Transactional enrollment storage and exact, normalized per-student centroids."""
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import numpy as np
from .model import normalized_rows, validate_profile

MAX_SAMPLES, MAX_STUDENTS, MAX_PER_STUDENT = 8192, 4096, 32


def valid_id(value):
    if not isinstance(value, str) or not value.strip() or value != value.strip() or value == 'UNKNOWN' or len(value.encode('utf-8')) > 128 or any(ord(c) < 32 for c in value):
        raise ValueError('Student ID must be 1..128 UTF-8 bytes, nonempty and not UNKNOWN')
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def connect(path, readonly=False):
    path = Path(path).resolve()
    if readonly:
        if not path.is_file():
            raise ValueError('Enrollment database missing; initialize it with sg3 enroll')
        connection = sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=10)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=10)
    return connection


def enroll(path, profile, samples):
    """Atomically add/replace explicitly labeled samples. No live auto-enrollment."""
    validate_profile(profile)
    prepared = []
    for student, sample, vector, source_sha in samples:
        valid_id(student)
        if not isinstance(sample, str) or not 1 <= len(sample) <= 128 or not isinstance(source_sha, str) or len(source_sha) != 64:
            raise ValueError('Invalid enrollment sample ID/source checksum')
        vector = normalized_rows(np.asarray(vector, dtype=np.float32).reshape(1, -1), profile['dimension'])[0]
        prepared.append((student, sample, vector.astype('<f4').tobytes(), source_sha))
    connection = connect(path)
    try:
        with connection:
            connection.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            connection.execute('CREATE TABLE IF NOT EXISTS samples (student_id TEXT NOT NULL, sample_id TEXT NOT NULL, embedding BLOB NOT NULL, source_sha256 TEXT NOT NULL, PRIMARY KEY(student_id,sample_id))')
            connection.execute('BEGIN IMMEDIATE')
            expected = canonical({'schema_version': 1, 'profile': profile, 'aggregation': 'l2_normalized_centroid_v1'})
            existing = connection.execute("SELECT value FROM metadata WHERE key='contract'").fetchone()
            if existing is not None and existing[0] != expected:
                raise ValueError('Enrollment model/preprocessing mismatch; re-enroll into a new database')
            connection.execute("INSERT OR IGNORE INTO metadata VALUES ('contract', ?)", (expected,))
            connection.executemany('INSERT OR REPLACE INTO samples VALUES (?,?,?,?)', prepared)
            counts = connection.execute('SELECT student_id,COUNT(*) FROM samples GROUP BY student_id').fetchall()
            if len(counts) > MAX_STUDENTS or sum(c[1] for c in counts) > MAX_SAMPLES or any(c[1] > MAX_PER_STUDENT for c in counts):
                raise ValueError('Enrollment capacity exceeded; transaction rolled back')
            # Reject self-cancelling centroids instead of storing an unusable identity.
            for student in {p[0] for p in prepared}:
                data = [np.frombuffer(row[0], '<f4') for row in connection.execute('SELECT embedding FROM samples WHERE student_id=?', (student,))]
                normalized_rows(np.mean(data, axis=0, keepdims=True), profile['dimension'])
    finally:
        connection.close()


def remove_student(path, student):
    valid_id(student)
    if not Path(path).is_file():
        raise ValueError('Enrollment database missing')
    connection = connect(path)
    try:
        with connection:
            return connection.execute('DELETE FROM samples WHERE student_id=?', (student,)).rowcount
    finally:
        connection.close()


class Gallery:
    def __init__(self, profile, ids, vectors, sample_counts, digest):
        self.profile, self.ids = profile, ids
        self.vectors, self.sample_counts, self.digest = vectors, sample_counts, digest
        self.vectors.flags.writeable = False

    @classmethod
    def load(cls, path, profile):
        validate_profile(profile)
        connection = connect(path, readonly=True)
        try:
            with connection:
                connection.execute('BEGIN')
                contract = connection.execute("SELECT value FROM metadata WHERE key='contract'").fetchone()
                expected = {'schema_version': 1, 'profile': profile, 'aggregation': 'l2_normalized_centroid_v1'}
                if contract is None or json.loads(contract[0]) != expected:
                    raise ValueError('Enrollment model/preprocessing mismatch')
                rows = connection.execute('SELECT student_id,sample_id,embedding,source_sha256 FROM samples ORDER BY student_id,sample_id LIMIT ?', (MAX_SAMPLES+1,)).fetchall()
        finally:
            connection.close()
        if len(rows) > MAX_SAMPLES:
            raise ValueError('Oversized enrollment database')
        grouped, digest = {}, hashlib.sha256(canonical(expected).encode())
        for student, sample, blob, sha in rows:
            valid_id(student)
            if len(blob) != 4*profile['dimension']:
                raise ValueError('Stored embedding dimension mismatch')
            v = np.frombuffer(blob, '<f4')
            if not np.isfinite(v).all() or abs(float(np.linalg.norm(v))-1) > 1e-4:
                raise ValueError('Stored embedding must be finite and unit normalized')
            grouped.setdefault(student, []).append(v)
            digest.update(canonical([student, sample, sha]).encode()); digest.update(blob)
        if len(grouped) > MAX_STUDENTS or any(len(v) > MAX_PER_STUDENT for v in grouped.values()):
            raise ValueError('Enrollment limits exceeded')
        ids = sorted(grouped)
        vectors = normalized_rows(np.asarray([np.mean(grouped[s], axis=0) for s in ids], dtype=np.float32).reshape(-1, profile['dimension']), profile['dimension'])
        return cls(profile, ids, vectors, {s:len(grouped[s]) for s in ids}, digest.hexdigest())

    def match(self, vectors, threshold=.65, margin=.08):
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in (threshold,margin)):
            raise ValueError('Matching thresholds must be finite numbers in [0,1]')
        vectors = normalized_rows(vectors, self.profile['dimension'])
        if not len(self.ids):
            return [{'student_id': 'UNKNOWN', 'cosine': None, 'runner_up': None, 'margin': None, 'reason': 'empty_gallery'} for _ in vectors]
        similarities = np.clip(vectors@self.vectors.T, -1, 1)
        results = []
        for scores in similarities:
            order = np.argsort(-scores, kind='stable')
            first = float(scores[order[0]])
            second = float(scores[order[1]]) if len(order) > 1 else None
            gap = first-second if second is not None else None
            reason = 'below_threshold' if first < threshold else 'ambiguous' if gap is not None and gap < margin else 'matched'
            results.append({'student_id': self.ids[order[0]] if reason == 'matched' else 'UNKNOWN',
                            'cosine': first, 'runner_up': second, 'margin': gap, 'reason': reason})
        return results
