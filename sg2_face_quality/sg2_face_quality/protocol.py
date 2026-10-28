from functools import lru_cache
import json
import math
from pathlib import Path
from jsonschema import Draft202012Validator


@lru_cache(maxsize=2)
def validator(kind):
    schema = json.loads((Path(__file__).parent/'schemas'/f'{kind}.schema.json').read_text(encoding='utf-8'))
    return Draft202012Validator(schema)


def finite_values(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite message value')
    if isinstance(value, dict):
        for item in value.values():
            finite_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            finite_values(item)


def validate_input(message):
    validator('input').validate(message)
    finite_values(message)
    frame = message['frame']
    if not Path(frame['path']).is_absolute():
        raise ValueError('Source frame path must be absolute')
    for face in message['faces']:
        x, y, w, h = face['bbox']
        if x+w > frame['width']+1e-5 or y+h > frame['height']+1e-5:
            raise ValueError('SG-1 box outside source dimensions')


def validate_output(message):
    validator('output').validate(message)
    finite_values(message)
    if message['processor']['mode'] == 'quality' and message['source_frame'] is None:
        raise ValueError('Real quality output requires original-frame provenance')
    seen = set()
    size = message['normalization']['size']
    for face in message['faces']:
        if face['face_index'] in seen:
            raise ValueError('Duplicate source face index')
        seen.add(face['face_index'])
        if face['accepted']:
            if message['input_status'] != 'ok':
                raise ValueError('Cannot accept a face from an unavailable source')
            if message['processor']['mode'] == 'quality' and any(face[name] is None for name in ('metrics', 'pose', 'landmarks', 'alignment')):
                raise ValueError('Real accepted faces need quality, pose, landmarks and alignment evidence')
            for key, shape in [('aligned_face', [size, size, 3]), ('tensor', [3, size, size])]:
                artifact = face[key]
                if artifact['shape'] != shape or not Path(artifact['path']).is_absolute():
                    raise ValueError('Invalid aligned image/tensor shape or path')
        if message['source_frame'] is not None:
            x, y, w, h = face['bbox']
            frame = message['source_frame']
            if x+w > frame['width']+1e-5 or y+h > frame['height']+1e-5:
                raise ValueError('SG-2 box outside original frame')
    return message
