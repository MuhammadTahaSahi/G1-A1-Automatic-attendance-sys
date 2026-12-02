"""Promptly copy SG-2 leased tensors into bounded local memory."""
import os
from pathlib import Path
import tempfile
import time
import numpy as np


class TensorUnavailable(RuntimeError):
    pass


def shared_root():
    ram = Path('/dev/shm')
    return (ram if os.name != 'nt' and ram.is_dir() else Path(tempfile.gettempdir()))/'attendance_sg2_faces'


def load_tensor(descriptor, root, profile):
    path = Path(descriptor['path'])
    if not path.is_absolute() or not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Normalized tensor outside allowed shared directory')
    expiry = descriptor['expires_at_unix_ms']
    if expiry is not None and round(time.time()*1000) >= expiry:
        raise TensorUnavailable('Normalized tensor lease expired')
    size = profile['size']
    if descriptor['format'] != 'npy' or descriptor['dtype'] != 'float32' or descriptor['layout'] != 'CHW' or descriptor['color_space'] != 'RGB' or descriptor['shape'] != [3,size,size]:
        raise ValueError('Tensor descriptor differs from model profile')
    try:
        if path.stat().st_size > 3*size*size*4+4096:
            raise ValueError('Tensor file exceeds expected size')
        with path.open('rb') as file:
            array = np.load(file, allow_pickle=False)
    except FileNotFoundError as error:
        raise TensorUnavailable('Normalized tensor missing') from error
    if array.dtype != np.float32 or array.shape != (3,size,size) or not np.isfinite(array).all():
        raise ValueError('Invalid normalized tensor content')
    lower = -np.asarray(profile['mean'])/profile['std']
    upper = (255-np.asarray(profile['mean']))/profile['std']
    if (array < lower[:,None,None]-1e-4).any() or (array > upper[:,None,None]+1e-4).any():
        raise ValueError('Tensor outside the declared normalized pixel range')
    return np.ascontiguousarray(array)


def load_aligned_rgb(descriptor,root,profile):
    """Enrollment accepts SG-2's approved original alignment without re-detecting."""
    path=Path(descriptor['path'])
    if not path.is_absolute() or not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Aligned face outside allowed shared directory')
    expiry=descriptor['expires_at_unix_ms']
    if expiry is not None and round(time.time()*1000)>=expiry:
        raise TensorUnavailable('Aligned face lease expired; use archived enrollment inputs')
    size=profile['size']
    if descriptor['format']!='npy' or descriptor['dtype']!='uint8' or descriptor['layout']!='HWC' or descriptor['color_space']!='RGB' or descriptor['shape']!=[size,size,3]:
        raise ValueError('Enrollment alignment descriptor differs from model')
    if path.stat().st_size>3*size*size+4096:
        raise ValueError('Aligned face file too large')
    with path.open('rb') as file:rgb=np.load(file,allow_pickle=False)
    if rgb.dtype!=np.uint8 or rgb.shape!=(size,size,3):
        raise ValueError('Invalid aligned RGB content')
    return rgb
