# SG-4 code — how to run

Snapshot of `modules/sg4_tracking/` taken for the midterm submission (28 Nov 2026).
The C++17 tracker reads face boxes, quality scores and SG-3 recognition matches,
and outputs track IDs and confirmed student IDs for SG-5.

## Required packages

- C++17 compiler (tested: MSYS2 UCRT64 GCC on Windows; GCC on Linux/Jetson)
- CMake ≥ 3.24 and Ninja (`requirements-build.txt`)
- Python 3.10+ with `requirements.txt` (pyzmq, jsonschema; numpy/opencv only for the camera demo)
- Internet on the first build: CMake downloads pinned Eigen 3.4.0, nlohmann/json 3.12.0,
  libzmq 4.3.5 and cppzmq 4.11.0 (SHA-256 checked)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-build.txt
```

## Build and test (run inside this `code/` folder)

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

On Linux/Jetson the commands are the same; the binary is `build/attendance_tracker`.

## Run

```powershell
# End-to-end demo: 180 synthetic frames, Python -> ZeroMQ -> C++ tracker -> ZeroMQ
python tools\run_demo.py            # add --video to also write output\demo\demo.mp4

# Python integration tests
python -m unittest discover -s tests -p "test_*.py" -v

# Latency benchmark (tracker core only)
.\build\attendance_tracker.exe benchmark --faces 30 --benchmark-frames 1000 --config config\observation.json

# Replay a JSONL file through the tracker
python tools\mock_upstream.py --output output\mock.jsonl
.\build\attendance_tracker.exe replay --input output\mock.jsonl --output output\tracks.jsonl --config config\observation.json

# Webcam / recorded video (press Q to quit)
python tools\camera_demo.py --source 0
```

## Choosing the algorithm

| Config | Algorithm |
|---|---|
| `config/observation.json` | **Primary**: Observation tracker |
| `config/default.json` | **Backup**: Legacy tracker |
| `config/observation_reentry.json` | Primary + optional re-entry memory |

## Verified on 28 Nov 2026 (Intel i5-8400H, Windows 11, CPU only)

Clean build from this folder: 51/51 C++ tests passed; Python integration tests
5 passed, 1 skipped (it needs `run_demo.py --video` first); `run_demo.py` passed
all 8 checks. Interface details: [docs/interface.md](docs/interface.md) ·
Design: [docs/design.md](docs/design.md).
