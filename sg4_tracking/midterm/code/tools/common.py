"""Shared paths and wire helpers; importing this module never opens a camera."""
from __future__ import annotations
import json
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = ROOT.parents[1]


def tracker_binary(value: str | None = None) -> Path:
    if value:
        result = Path(value).resolve()
    else:
        name = "attendance_tracker.exe" if sys.platform == "win32" else "attendance_tracker"
        candidates = [ROOT / "build" / name, ROOT / "build" / "Release" / name,
                      WORKSPACE_ROOT / "build" / name, WORKSPACE_ROOT / "build" / "Release" / name]
        result = next((p for p in candidates if p.exists()), candidates[0])
    if not result.exists():
        raise FileNotFoundError(f"Build the C++ tracker first; expected {result}")
    return result


def free_endpoint() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"tcp://127.0.0.1:{sock.getsockname()[1]}"


def start_tracker(binary: Path, input_endpoint: str, output_endpoint: str, *, max_frames: int = 0,
                  output: Path | None = None, config: Path | None = None) -> subprocess.Popen:
    args = [str(binary), "ipc", "--input-pattern", "pull", "--output-pattern", "push",
            "--input-endpoint", input_endpoint, "--output-endpoint", output_endpoint,
            "--config", str(config or ROOT / "config" / "default.json"), "--max-frames", str(max_frames)]
    if output:
        args += ["--output", str(output)]
    return subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)


def stop_tracker(process: subprocess.Popen) -> str:
    if process.poll() is None:
        process.terminate()
    try:
        _, errors = process.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        _, errors = process.communicate()
    return errors or ""


def validator(name: str):
    from jsonschema import Draft202012Validator
    return Draft202012Validator(json.loads((ROOT / "schemas" / name).read_text(encoding="utf-8")))

