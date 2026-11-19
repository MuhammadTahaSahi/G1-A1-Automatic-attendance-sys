"""Immutable, lossless frame files with bounded live leases for local IPC."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import os
import re
import tempfile
import time
import uuid
import numpy as np
from .detector import validate_image


class FrameUnavailable(RuntimeError):
    pass


class FrameCapacityError(RuntimeError):
    pass


def default_frame_root() -> Path:
    shared_memory = Path("/dev/shm")
    return (shared_memory if os.name != "nt" and shared_memory.is_dir() else Path(tempfile.gettempdir())) / "attendance_sg1_frames"


@dataclass(frozen=True)
class FrameFile:
    path: str
    width: int
    height: int
    expires_at_unix_ms: int | None

    def to_dict(self):
        return {"path": self.path, "width": self.width, "height": self.height, "format": "npy",
                "color_space": "BGR", "dtype": "uint8", "expires_at_unix_ms": self.expires_at_unix_ms}


class FrameStore:
    def __init__(self, root: Path | None = None, *, retention_seconds: float = 2.0,
                 max_frames: int = 128, max_bytes: int = 512 * 1024 * 1024, archive: bool = False):
        if not np.isfinite(retention_seconds) or not .05 <= retention_seconds <= 600:
            raise ValueError("frame retention must be between .05 and 600 seconds")
        if not 1 <= max_frames <= 100000 or max_bytes < 1024:
            raise ValueError("invalid frame store limits")
        self.root = (root or default_frame_root()).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.retention_ms = round(retention_seconds * 1000)
        self.max_frames, self.max_bytes, self.archive = max_frames, max_bytes, archive
        self._files = deque()
        self._bytes = 0
        self._last_frame = -1
        self.cleanup_expired()
        self.session = self.root / ("sg1-" + uuid.uuid4().hex)
        self.session.mkdir()

    def cleanup_expired(self):
        now = round(time.time() * 1000)
        for directory in self.root.glob("sg1-*"):
            if directory.is_symlink() or not directory.is_dir() or not re.fullmatch(r"sg1-[0-9a-f]{32}", directory.name):
                continue
            for path in directory.glob("frame-*.npy"):
                match = re.fullmatch(r"frame-(\d+)-(\d+).npy", path.name)
                if match and int(match[1]) != 0 and int(match[1]) <= now and not path.is_symlink():
                    path.unlink(missing_ok=True)
            try:
                directory.rmdir()  # Empty owned directories only; never recursive deletion.
            except OSError:
                pass

    def prune(self):
        now = round(time.time() * 1000)
        while self._files and (not self._files[0][0].exists() or (self._files[0][2] is not None and self._files[0][2] <= now)):
            path, size, _ = self._files.popleft()
            path.unlink(missing_ok=True)
            self._bytes -= size

    def put(self, image: np.ndarray, frame_id: int) -> FrameFile:
        validate_image(image)
        self.prune()
        estimated_size = image.nbytes + 128
        if not isinstance(frame_id, int) or isinstance(frame_id, bool) or frame_id <= self._last_frame:
            raise ValueError("invalid frame ID")
        if estimated_size > self.max_bytes:
            raise FrameCapacityError("one frame exceeds the configured frame-store byte limit")
        if len(self._files) >= self.max_frames or self._bytes + estimated_size > self.max_bytes:
            raise FrameCapacityError("frame store full; wait for live leases to expire, or raise archive capacity")
        expiry = None if self.archive else round(time.time() * 1000) + self.retention_ms
        path = self.session / f"frame-{expiry or 0}-{frame_id}.npy"
        if path.exists():
            raise ValueError("frame IDs cannot overwrite an existing snapshot")
        temporary = path.with_suffix(".part")
        try:
            with temporary.open("xb") as file:
                np.save(file, image, allow_pickle=False)
            size = temporary.stat().st_size
            if self._bytes + size > self.max_bytes:
                raise FrameCapacityError("frame file exceeds the remaining byte limit")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        self._files.append((path, size, expiry))
        self._bytes += size
        self._last_frame = frame_id
        return FrameFile(str(path.resolve()), image.shape[1], image.shape[0], expiry)

    def wait_for_capacity(self, image: np.ndarray, frame_id: int) -> tuple[FrameFile, float]:
        start = time.perf_counter()
        while True:
            try:
                return self.put(image, frame_id), (time.perf_counter() - start) * 1000
            except FrameCapacityError:
                if self.archive or image.nbytes + 128 > self.max_bytes:
                    raise
                # Live backpressure never invalidates an unexpired published path.
                time.sleep(.01)

    @property
    def usage(self):
        return {"files": len(self._files), "bytes": self._bytes, "max_files": self.max_frames, "max_bytes": self.max_bytes}

    def close(self, wait_seconds: float = 0):
        if self.archive:
            return
        deadline = time.monotonic() + wait_seconds
        while self._files and time.monotonic() < deadline:
            self.prune()
            if self._files:
                time.sleep(.01)
        self.prune()
        try:
            self.session.rmdir()
        except OSError:
            pass  # Remaining leases stay valid; next SG-1 launch removes expired files.


def read_frame(frame: dict, allowed_root: Path | None = None) -> np.ndarray:
    if frame.get("format") != "npy" or frame.get("color_space") != "BGR" or frame.get("dtype") != "uint8":
        raise ValueError("unsupported frame format")
    path = Path(frame["path"])
    if not path.is_absolute():
        raise ValueError("frame path must be absolute")
    path = path.resolve()
    if allowed_root:
        try:
            path.relative_to(allowed_root.resolve())
        except ValueError as error:
            raise ValueError("frame path is outside the allowed shared directory") from error
    expiry = frame.get("expires_at_unix_ms")
    if expiry is not None and round(time.time() * 1000) >= expiry:
        raise FrameUnavailable("frame lease expired; discard this observation")
    try:
        if path.stat().st_size > 64 * 1024 * 1024 + 4096:
            raise ValueError("frame file too large")
        with path.open("rb") as file:
            image = np.load(file, allow_pickle=False)
    except FileNotFoundError as error:
        raise FrameUnavailable("frame file unavailable; discard this observation") from error
    validate_image(image)
    if image.shape[:2] != (frame["height"], frame["width"]):
        raise ValueError("frame dimensions do not match message metadata")
    return image
