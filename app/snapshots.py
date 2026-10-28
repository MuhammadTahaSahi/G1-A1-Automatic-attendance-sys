"""Keep one annotated snapshot per context, bounded to 8 MiB."""
import base64
from pathlib import Path
import struct
import uuid
from .common import atomic_json
from sg5_attendance.files import replace_file


def save_snapshot(workspace,value,preview):
    if not isinstance(value,dict) or set(value)!={'context','frame_id','mode','png'}:
        raise ValueError('Invalid snapshot fields')
    if value['context']!=preview['context'] or type(value['frame_id']) is not int or not 0<=value['frame_id']<=preview['frame_id']:
        raise ValueError('Snapshot belongs to a different source or frame')
    if value['mode'] not in ('names','quality','clean') or not isinstance(value['png'],str) or len(value['png'])>12*1024*1024:
        raise ValueError('Invalid snapshot mode or image size')
    pixels=base64.b64decode(value['png'],validate=True)
    if len(pixels)>8*1024*1024 or len(pixels)<33 or not pixels.startswith(b'\x89PNG\r\n\x1a\n') or pixels[12:16]!=b'IHDR':
        raise ValueError('Snapshot must be a PNG of at most 8 MiB')
    width,height=struct.unpack('>II',pixels[16:24])
    if (width,height)!=(preview['width'],preview['height']) or width*height>16_000_000:
        raise ValueError('Snapshot dimensions do not match the source')
    import cv2
    import numpy as np
    decoded=cv2.imdecode(np.frombuffer(pixels,np.uint8),cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape[:2]!=(height,width):
        raise ValueError('Snapshot PNG is unreadable')
    root=Path(workspace)
    temporary=root/('snapshot-'+uuid.uuid4().hex+'.part')
    try:
        temporary.write_bytes(pixels)
        replace_file(temporary,root/'last_snapshot.png')
    finally:
        temporary.unlink(missing_ok=True)
    metadata={key:value[key] for key in ('context','frame_id','mode')}
    atomic_json(root/'last_snapshot.json',metadata)
    return metadata
