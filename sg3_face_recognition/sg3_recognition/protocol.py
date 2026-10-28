"""Owned contract snapshots and semantic checks; no adjacent-module imports."""
from functools import lru_cache
import json
import math
from pathlib import Path
import numpy as np
from jsonschema import Draft202012Validator


@lru_cache(maxsize=2)
def validator(kind):
    return Draft202012Validator(json.loads((Path(__file__).parent/'schemas'/f'{kind}.schema.json').read_text(encoding='utf-8')))


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite wire value')
    if isinstance(value, dict):
        for item in value.values(): finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value: finite(item)


def validate_input(message):
    validator('input').validate(message)
    finite(message)
    seen, size = set(), message['normalization']['size']
    if message['processor']['mode'] == 'quality' and message['source_frame'] is None:
        raise ValueError('Real quality input requires original provenance')
    for face in message['faces']:
        if face['face_index'] in seen:
            raise ValueError('Duplicate source face index')
        seen.add(face['face_index'])
        if face['accepted']:
            if message['input_status'] != 'ok':
                raise ValueError('Accepted face from unavailable input')
            if message['processor']['mode'] == 'quality' and any(face[name] is None for name in ('metrics', 'pose', 'landmarks', 'alignment')):
                raise ValueError('Accepted real face requires quality/alignment evidence')
            for key, shape in (('tensor', [3,size,size]), ('aligned_face', [size,size,3])):
                if face[key]['shape'] != shape or not Path(face[key]['path']).is_absolute():
                    raise ValueError('Invalid normalized artifact descriptor')
        if message['source_frame'] is not None:
            x,y,w,h = face['bbox']
            frame = message['source_frame']
            if x+w > frame['width']+1e-5 or y+h > frame['height']+1e-5:
                raise ValueError('Box exceeds original source')
    return message


def validate_output(message):
    # Embeddings have 512 numbers per face. Validate their schema constraints
    # with bounded vector math instead of thousands of Python schema callbacks.
    if not isinstance(message,dict) or not isinstance(message.get('detections'),list) or any(not isinstance(d,dict) for d in message['detections']):
        validator('output').validate(message)
    without_appearance = {**message,'detections':[{k:v for k,v in d.items() if k!='appearance'} for d in message['detections']]}
    validator('output').validate(without_appearance)
    finite(message)
    if any(type(message[k]) is not int for k in ('schema_version','frame_id','timestamp_ms')) or len(message['stream_id'].encode('utf-8'))>128:
        raise ValueError('SG-4 requires integer IDs/timestamps and a 128-byte stream identifier')
    for detection in message['detections']:
        student = detection['student_id']
        if student is not None and len(student.encode('utf-8')) > 128:
            raise ValueError('Student ID exceeds C++ byte limit')
        if 'appearance' in detection:
            vector = detection['appearance']
            if not isinstance(vector,list) or not 1 <= len(vector) <= 4096 or any(type(v) not in (int,float) or abs(v)>1e6 for v in vector):
                raise ValueError('Appearance must be a bounded array of numbers')
            values = np.asarray(vector,dtype=np.float64)
            if not np.isfinite(values).all() or (np.abs(values)>1e6).any() or float(values@values) <= 1e-12:
                raise ValueError('Invalid/zero appearance embedding')
    return message


class StreamOrder:
    """SG-4 owns one camera stream per tracker process; enforce this at the handoff."""
    def __init__(self):
        self.previous = None

    def observe(self, message):
        current = (message['stream_id'], message['frame_id'], message['timestamp_ms'])
        gap = 0
        if self.previous:
            old = self.previous
            if current[0] != old[0] or current[1] <= old[1] or current[2] <= old[2]:
                raise ValueError('Use one ordered camera stream per SG-3/SG-4 process; duplicate/restart rejected')
            gap = current[1]-old[1]-1
        self.previous = current
        return gap
