"""Independent SG-2 artifact leases, atomic NumPy files and bounded storage."""
from collections import deque
import os
from pathlib import Path
import re
import tempfile
import time
import uuid
import numpy as np


class FrameUnavailable(RuntimeError):
    pass


class ArtifactCapacityError(RuntimeError):
    pass


def shared_root(name):
    ram = Path('/dev/shm')
    return (ram if os.name != 'nt' and ram.is_dir() else Path(tempfile.gettempdir())) / name


def load_original(metadata, allowed_root):
    path = Path(metadata['path'])
    if not path.is_absolute():
        raise ValueError('Source frame path must be absolute')
    path = path.resolve()
    if not path.is_relative_to(Path(allowed_root).resolve()):
        raise ValueError('Source frame is outside the configured shared directory')
    expiry = metadata['expires_at_unix_ms']
    if expiry is not None and round(time.time()*1000) >= expiry:
        raise FrameUnavailable('Source frame lease expired')
    if metadata['format'] != 'npy' or metadata['dtype'] != 'uint8' or metadata['color_space'] != 'BGR':
        raise ValueError('Unsupported source frame format')
    try:
        if path.stat().st_size > 64*1024*1024+4096:
            raise ValueError('Source frame too large')
        with path.open('rb') as file:
            image = np.load(file, allow_pickle=False)
    except FileNotFoundError as error:
        raise FrameUnavailable('Source frame file is missing') from error
    if image.dtype != np.uint8 or image.shape != (metadata['height'], metadata['width'], 3):
        raise ValueError('Source dimensions/type disagree with metadata')
    return image


def load_artifact(metadata, allowed_root):
    path = Path(metadata['path'])
    if not path.is_absolute() or not path.resolve().is_relative_to(Path(allowed_root).resolve()):
        raise ValueError('Artifact outside the configured shared directory')
    expiry = metadata['expires_at_unix_ms']
    if expiry is not None and round(time.time()*1000) >= expiry:
        raise FrameUnavailable('Normalized face lease expired')
    if metadata['format'] != 'npy' or metadata['color_space'] != 'RGB':
        raise ValueError('Unsupported normalized artifact format')
    try:
        if path.stat().st_size > 16*1024*1024:
            raise ValueError('Normalized artifact too large')
        with path.open('rb') as file:
            array = np.load(file, allow_pickle=False)
    except FileNotFoundError as error:
        raise FrameUnavailable('Normalized artifact missing') from error
    if list(array.shape) != metadata['shape'] or str(array.dtype) != metadata['dtype'] or not np.isfinite(array).all():
        raise ValueError('Artifact type/shape/finiteness disagrees with metadata')
    if metadata['layout'] not in ('HWC', 'CHW'):
        raise ValueError('Unsupported artifact layout')
    return array


class ArtifactStore:
    def __init__(self, root=None, *, archive=False, retention_seconds=2., max_files=4096, max_bytes=256*1024*1024):
        if not np.isfinite(retention_seconds) or not .05 <= retention_seconds <= 600 or not 2 <= max_files <= 100000 or max_bytes < 1024:
            raise ValueError('Invalid normalized-artifact storage limits')
        self.root = Path(root or shared_root('attendance_sg2_faces')).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.archive, self.retention_ms = archive, round(retention_seconds*1000)
        self.max_files, self.max_bytes = max_files, max_bytes
        self._files, self._bytes, self._next = deque(), 0, 0
        self.cleanup_expired()
        self.session = self.root / ('sg2-'+uuid.uuid4().hex)
        self.session.mkdir()

    def cleanup_expired(self):
        now = round(time.time()*1000)
        for directory in self.root.glob('sg2-*'):
            if directory.is_symlink() or not directory.is_dir() or not re.fullmatch(r'sg2-[0-9a-f]{32}', directory.name):
                continue
            for path in directory.glob('face-*.npy'):
                match = re.fullmatch(r'face-(\d+)-(\d+)-(rgb|tensor)\.npy', path.name)
                if match and 0 < int(match[1]) <= now and not path.is_symlink():
                    path.unlink(missing_ok=True)
            try:
                directory.rmdir()
            except OSError:
                pass

    def prune(self):
        now = round(time.time()*1000)
        while self._files and (not self._files[0][0].exists() or (self._files[0][2] is not None and self._files[0][2] <= now)):
            path, size, _ = self._files.popleft()
            path.unlink(missing_ok=True)
            self._bytes -= size

    def put_pair(self, rgb, tensor):
        groups, duration = self.put_batch([(rgb, tensor)])
        return groups[0], duration

    def put_batch(self, pairs):
        """Reserve an entire message before writing; all faces get a common lease.

        Never expire an early face while waiting to finish the same output frame.
        Oversized single messages fail immediately rather than deadlocking.
        """
        for rgb, tensor in pairs:
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or tensor.dtype != np.float32 or tensor.shape != (3, rgb.shape[0], rgb.shape[1]) or not np.isfinite(tensor).all():
                raise ValueError('Expected uint8 HWC RGB and finite float32 CHW tensor')
        estimated = sum(rgb.nbytes+tensor.nbytes+256 for rgb, tensor in pairs)
        required_files = len(pairs)*2
        if estimated > self.max_bytes or required_files > self.max_files:
            raise ArtifactCapacityError('One output frame exceeds storage quota; increase the explicit limits')
        started = time.perf_counter()
        while True:
            self.prune()
            if len(self._files)+required_files <= self.max_files and self._bytes+estimated <= self.max_bytes:
                break
            if self.archive:
                raise ArtifactCapacityError('Archive full; existing normalized faces retained')
            time.sleep(.01)
        # Lease starts after the complete batch is on disk, just before publication.
        # Filenames use a conservative later deadline for restart cleanup.
        expiry = None if self.archive else round(time.time()*1000)+self.retention_ms
        paths, groups = [], []
        try:
            for offset, (rgb, tensor) in enumerate(pairs):
                descriptors = []
                for label, array, layout in [('rgb', rgb, 'HWC'), ('tensor', tensor, 'CHW')]:
                    path = self.session / f'face-0-{self._next+offset}-{label}.npy'
                    paths.append(path)
                    temporary = path.with_suffix('.part')
                    try:
                        with temporary.open('xb') as file:
                            np.save(file, array, allow_pickle=False)
                        temporary.replace(path)
                    finally:
                        temporary.unlink(missing_ok=True)
                    descriptors.append({'path': str(path), 'format': 'npy', 'dtype': str(array.dtype),
                                        'shape': list(array.shape), 'layout': layout, 'color_space': 'RGB',
                                        'expires_at_unix_ms': None})
                groups.append(descriptors)
            expiry = None if self.archive else round(time.time()*1000)+self.retention_ms
            for index, descriptors in enumerate(groups):
                for number, descriptor in enumerate(descriptors):
                    old_path = paths[index*2+number]
                    path = self.session / f"face-{expiry or 0}-{self._next+index}-{'rgb' if number==0 else 'tensor'}.npy"
                    if path != old_path:
                        old_path.replace(path)
                    paths[index*2+number] = path
                    descriptor.update(path=str(path), expires_at_unix_ms=expiry)
        except Exception:
            for path in paths:
                path.unlink(missing_ok=True)
            raise
        for path in paths:
            size = path.stat().st_size
            self._files.append((path, size, expiry))
            self._bytes += size
        self._next += len(pairs)
        return groups, (time.perf_counter()-started)*1000

    @property
    def usage(self):
        return {'files': len(self._files), 'bytes': self._bytes, 'max_files': self.max_files, 'max_bytes': self.max_bytes}

    def close(self, wait_seconds=2.05):
        if self.archive:
            return
        deadline = time.monotonic()+wait_seconds
        while self._files and time.monotonic() < deadline:
            self.prune()
            if self._files:
                time.sleep(.01)
        self.prune()
        try:
            self.session.rmdir()
        except OSError:
            pass
