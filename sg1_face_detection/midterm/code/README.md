# SG-1 executable code (midterm snapshot)

This folder is a **frozen copy of the SG-1 code as evaluated for the midterm** (19 Nov 2026), so it can be run on its own.
The live, maintained code is in `sg1_face_detection/` at the repository root — make future changes there, not here.

| Path | Contents |
|---|---|
| `sg1_face_detection/` | SG-1 package: SCRFD + YuNet detectors, CLI, frame sharing, SG-1 → SG-2 message schema, profiler |
| `tools/compare_configs.py` | Compares 5 detector settings on a folder of images (week-5 task) |
| `tools/test_source.py` | Runs the real SG-1 publisher on a video/webcam and checks the SG-2 handoff, FPS, latency |
| `assets/` | Model download/provenance info (the `.onnx` weights are not stored in Git) |
| `requirements.txt` | Python packages |

## 1. Install (run inside `sg1_face_detection/midterm/code`)
```powershell
cd sg1_face_detection\midterm\code
pip install -r requirements.txt
```

## 2. Model weights (not in Git)
Copy them from the main module if you already have them:
```powershell
Copy-Item ..\..\assets\*.onnx assets\
```
or download (checksum-verified; the SCRFD pack is ~276 MB):
```powershell
python -m sg1_face_detection download-model                    # SCRFD-2.5G (primary)
python -m sg1_face_detection download-model --detector yunet   # YuNet (backup)
```

## 3. Run
All commands from `sg1_face_detection/midterm/code`, with `$env:PYTHONPATH = "."` set once per terminal.
```powershell
$env:PYTHONPATH = "."

# Detect faces in an image or video (writes boxes + annotated output)
python -m sg1_face_detection detect --source path\to\video.mp4 --output output\det.jsonl --annotated-output output\annotated.mp4
python -m sg1_face_detection detect --detector yunet --source path\to\video.mp4 --annotated-output output\annotated_yunet.mp4

# Classroom video test used for latency.md (whole video, SG-2 handoff checks, FPS/latency summary)
python tools\test_source.py --source path\to\classroom.mp4 --max-frames 0 --output-dir output\scrfd
python tools\test_source.py --source path\to\classroom.mp4 --max-frames 0 --detector yunet --output-dir output\yunet

# Compare detector settings on a folder of images
python tools\compare_configs.py --images path\to\images --output output\compare --runs 3

# Webcam with live preview
python -m sg1_face_detection detect --camera 0 --show --max-frames 300 --profile output\webcam_profile.json
```
`output/` is ignored by Git (videos, images and frame snapshots stay local).
