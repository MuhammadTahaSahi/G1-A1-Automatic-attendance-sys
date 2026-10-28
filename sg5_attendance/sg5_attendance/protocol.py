import json
import math
from functools import lru_cache
from pathlib import Path
from jsonschema import Draft202012Validator

MAX_MESSAGE = 4 * 1024 * 1024
MAX_INTEGER = 2**53 - 1


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def student_id(value):
    if (not isinstance(value, str) or value != value.strip() or not value or
            value == 'UNKNOWN' or len(value.encode('utf-8')) > 128 or
            any(ord(c) < 32 for c in value)):
        raise ValueError('Student ID must be nonempty, at most 128 UTF-8 bytes, and not UNKNOWN')
    return value


def roster(value):
    """Explicit roster: [{student_id, name}], or {student_id: display_name}."""
    if isinstance(value, dict):
        value = [{'student_id': k, 'name': v} for k, v in value.items()]
    if not isinstance(value, list) or not 1 <= len(value) <= 4096:
        raise ValueError('An explicit roster of 1..4096 students is required')
    result = {}
    for row in value:
        if not isinstance(row, dict) or set(row) != {'student_id', 'name'}:
            raise ValueError('Roster rows require student_id and name only')
        key = student_id(row['student_id'])
        name = row['name']
        if key in result or not isinstance(name, str) or not name.strip() or len(name) > 128 or any(ord(c) < 32 for c in name):
            raise ValueError('Duplicate student ID or invalid display name')
        result[key] = name
    return result


def finite_tree(value):
    if isinstance(value, dict):
        for v in value.values():
            finite_tree(v)
    elif isinstance(value, list):
        for v in value:
            finite_tree(v)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value) or abs(value) > MAX_INTEGER:
            raise ValueError('Numbers must be finite and within exact JSON integer range')


@lru_cache(maxsize=1)
def validator():
    schema = json.loads((Path(__file__).parent/'schemas/sg4.input.schema.json').read_text(encoding='utf-8'))
    return Draft202012Validator(schema)


def validate(message, capacity=512):
    validator().validate(message)
    finite_tree(message)
    if len(message['tracks']) > capacity or len(message['deleted_track_ids']) > capacity:
        raise ValueError('SG-4 message exceeds track capacity')
    if len(message['stream_id'].encode('utf-8')) > 128 or any(ord(c) < 32 for c in message['stream_id']):
        raise ValueError('Invalid stream ID')
    ids, owners = set(), set()
    deleted = set(message['deleted_track_ids'])
    for track in message['tracks']:
        key, identity = track['track_id'], track['student_id']
        if key in ids or key in deleted:
            raise ValueError('Duplicate track or a track both active and deleted')
        ids.add(key)
        if identity is not None:
            student_id(identity)
            if identity in owners:
                raise ValueError('SG-4 assigned a student to more than one track')
            owners.add(identity)
        if not track['first_seen_ms'] <= track['last_seen_ms'] <= message['timestamp_ms']:
            raise ValueError('Invalid track evidence timestamps')
        if track['observed'] and track['last_seen_ms'] != message['timestamp_ms']:
            raise ValueError('Observed track must have the current timestamp')
    return message


def parse(data):
    if len(data) > MAX_MESSAGE:
        raise ValueError('Input exceeds 4 MiB')
    def reject(value):
        raise ValueError('Non-finite JSON constant: '+value)
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key: '+key)
            result[key] = value
        return result
    return json.loads(data, parse_constant=reject, object_pairs_hook=unique)
