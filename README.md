# Attendance system modules

## Recognition fix — ArcFace R50 (16 Dec 2026)

MobileFaceNet never matched the small classroom faces: its best cosine on CR-28 was
0.637 against a 0.65 threshold, so every face was UNKNOWN. SG3 now also offers
ArcFace ResNet-50 (`arcface_r50_w600k`, InsightFace buffalo_l; the weights download
and are checksum-verified on first use). On the first five minutes of the busy CR-28
excerpt it marked 17 of 20 enrolled students Present, 1 for review and 2 absent. See
the 16 December R50 entry in [PROJECT_RECORD](PROJECT_RECORD.md).

- **Attendance Studio:** new photo imports use R50, and the existing galleries keep
  their recognizer. With the app stopped, `.venv\Scripts\python.exe integration\activate_r50_gallery.py resources\Class_dataset\pictures`
  re-enrolls a folder with R50 and makes it the active gallery.
- **Standalone video check:** `.venv\Scripts\python.exe integration\r50_attendance.py --video <video> --photos resources\Class_dataset\pictures --max-seconds 300 --fps 1`
  writes `attendance.csv`, `evidence_sheet.jpg` (enrolment photo beside matched video
  crops), `review.mp4` and `summary.json` under `integration\output\`.

The complete project is on `main`; SG1–SG5 each have a module-only branch.
See the [GitHub branch map and checkout guide](docs/GIT_BRANCHES.md). The
repository's original instructions are preserved in
[docs/ORIGINAL_INTERFACE.md](docs/ORIGINAL_INTERFACE.md).

## Final deliverables

| Deliverable | Path |
|---|---|
| Complete end-to-end demo video | [deliverables/End_to_End_Demo_Video_FINAL.mp4](deliverables/End_to_End_Demo_Video_FINAL.mp4) |
| System Engineering Document | [deliverables/System_Engineering_Document_FINAL.docx](deliverables/System_Engineering_Document_FINAL.docx) |
| SG-4 demo video | [sg4_tracking/midterm/SG4_Demo_Video_FINAL.mp4](sg4_tracking/midterm/SG4_Demo_Video_FINAL.mp4) |
| SG-6 demo video | [sg6_jetson_deployment/midterm/SG-6.mp4](sg6_jetson_deployment/midterm/SG-6.mp4) |

The implementation is divided into named modules. Each module owns its code, schema, tools, tests, documentation, and generated output.

The living [project implementation and testing record](PROJECT_RECORD.md) collects
SG1–SG5 tools/model sources, datasets and access limits, test results, fixes and
remaining work. Update it after future implementation and testing changes.

The [6 October SG4 stability comparison](integration/sg4_stability_2026-10-06.md)
adds an Observation tracker for face-box jitter while preserving Legacy tracker
in the app and standalone CLI. New app sessions default to Observation; existing
wire contracts are unchanged. Tests and mixed benchmark results are recorded,
including the failed fresh external-camera acquisition attempt.

The latest [four-module deployment audit](integration/deployment_readiness.md) passed 135 module checks, seeded tracking/fault/load tests, complete video handoffs and final-binary rechecks. Three SG4 tracking regressions are fixed. The integrated research prototype is operational; classroom image coverage, real enrollment/calibration and actual Jetson runtime validation still block dependable deployment. [Test orchestration](integration/README.md) lives separately from the production modules.

| Module | Folder | Role | Status |
|---|---|---|---|
| **SG-1** | [sg1_face_detection](sg1_face_detection/README.md) | Frame → face boxes, detector confidence, original-frame path | SCRFD default, YuNet baseline and mock; new-video handoff tests pass; measured accuracy limits documented |
| **SG-2** | [sg2_face_quality](sg2_face_quality/README.md) | Face ROI → quality/accept-reject and normalized RGB/tensor paths | Isolated baseline and mock implemented; 23 tests and concurrent handoffs pass; calibration/Jetson pending |
| **SG-3** | [sg3_face_recognition](sg3_face_recognition/README.md) | Enrollment matching, unknown rejection and unchanged metadata → SG-4 | Isolated MobileFaceNet baseline, SQLite enrollment, mock/replay and open-set reports; four-module integration tested |
| **SG-4** | [sg4_tracking](sg4_tracking/README.md) | Recognition observations → persistent tracks and confirmed identities | C++ tracking/identity module implemented |
| **SG-5** | [sg5_attendance](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/main/sg5_attendance) | Confirmed track observations → temporal attendance and evidence | CPU-only, SQLite/CSV, independent mock/replay/ZMQ and five-stage UI verified |
| SG-6 | Reserved | Jetson integration and deployment | Hardware verification pending |

SG-1 publishes to SG-2 on port **5501** by default. SG-2 publishes normalized-face descriptors to SG-3 on **5502**. SG-4 receives SG-3 observations on **5555** and publishes to SG-5 on **5556**. SG-1 detector confidence cannot replace SG-2 quality or SG-3 similarity; those are separate signals and contracts.

## Run SG-1

The historical 45-frame portrait demo is retained as point-in-time evidence but
is retired from future testing. Use a connected camera or representative labeled
data instead. On the Jetson, run the bounded privacy-preserving diagnostic:

```bash
.venv/bin/python Hardware_testing/camera_face_detection.py --camera 0 --frames 120
```

For direct SG1 publishing on Windows with user-provided camera data:

```powershell
.\.venv\Scripts\python.exe -m sg1_face_detection detect --camera 0 --publish --show --max-frames 300 --profile sg1_face_detection\output\webcam_profile.json
```

Offline mode keeps snapshots for replay. For sustained live publishing with expiring temporary snapshots, use `--publish`. Full instructions and the SG-2 consumer example are in the [SG-1 guide](sg1_face_detection/README.md).

The [detector upgrade report](sg1_face_detection/docs/detector_upgrade_2026-10-04.md) covers all 1,564 frames of the two new 1080p clips, the new SCRFD default, baseline comparisons, saved recordings, and remaining misses. Selected review checks improved from 13/20 to 18/20; full classroom accuracy and Jetson real-time performance remain unverified. The earlier 830-frame classroom/street findings remain in the [historical report](sg1_face_detection/docs/user_video_testing_2026-10-04.md).

## Run SG-2

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps -e sg2_face_quality
.\.venv\Scripts\python.exe -m sg2_face_quality download-model
.\.venv\Scripts\python.exe sg2_face_quality\tools\test_pipeline.py --source sg1_face_detection\output\samples\faces_demo.mp4 --max-frames 0 --output-dir sg2_face_quality\output\demo
```

This runs SG-1 → SG-2 → a validating SG-3 input consumer. The [SG-2 guide](sg2_face_quality/README.md) covers real subscription, mock publication, raw ROI viewing, configurable quality/tensor settings, and memory lifetimes. [Measured results](sg2_face_quality/docs/verification.md) include 50 controlled decisions, 100 street frames and all 257 classroom frames. Quality thresholds and generic five-point pose still need classroom/camera calibration.

SG-1 already has SCRFD ONNX weights. Its [Jetson deployment checklist](sg1_face_detection/docs/JETSON_DEPLOYMENT_TODO.md) preserves target engine compilation, TensorRT inference and numerical/performance tests. `tools/build_scrfd_tensorrt.py --dry-run` validates the build plan here without changing CPU detection.

## Run SG-3 and all four modules

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps -e sg3_face_recognition
.\.venv\Scripts\python.exe -m sg3_recognition download-model
.\.venv\Scripts\python.exe sg3_face_recognition\tools\test_pipeline.py --source sg3_face_recognition\output\samples\recognition_demo.mp4 --gallery sg3_face_recognition\output\samples\demo_gallery.sqlite --output-dir sg3_face_recognition\output\pipeline_review --max-frames 0 --expect-known DEMO-001
```

The test starts **SG-1 → SG-2 → SG-3 → C++ SG-4** as four independent processes. It verifies every ordered frame, box, quality score and recognition skip. The demo database contains one explicitly named sample identity; it is not a real student database. The [SG-3 guide](sg3_face_recognition/README.md) covers standalone mocks/replay, reference enrollment, normal live startup and socket roles. The [integration report](sg3_face_recognition/docs/verification.md) covers 45 known-demo, 100 street and all 257 classroom frames with actual two-second artifact leases. [Fact-checked decisions](sg3_face_recognition/docs/decisions.md) and [SG-3 Jetson tasks](sg3_face_recognition/docs/JETSON_DEPLOYMENT_TODO.md) distinguish prototype checks from classroom accuracy and target GPU validation.

SG-3 preserves rejected boxes with a null identity to keep tracking observations. Completed nonmatches use `UNKNOWN`. Model/preprocessing/database compatibility is enforced. One camera stream runs per chain; SG-3 and SG-4 default to 256 detections per frame. Tune their limits, SG-1's cap, recognition threshold and SG-4 vote thresholds together. SG-2's default tensor profile now matches the implemented SG-3 baseline.

## Run SG-4

Safe synthetic geometry integration check from the repository root:

```bash
.venv/bin/python tools/run_demo.py
```

Optional historical Windows renderer:

```powershell
.\.venv\Scripts\python.exe sg4_tracking\tools\run_demo.py --video
```

The existing SG-4 C++ binary stays at `build\attendance_tracker.exe` for compatibility. Its source and outputs are now under `sg4_tracking`. The root CMake file builds SG-4 only. Each module can be developed independently; SG-1 has no SG-4 imports or build dependency.

`.venv` and `.tools` are shared development runtimes, separate from the module source. The first SG-1 install is:

```powershell
.\.venv\Scripts\python.exe -m pip install -r sg1_face_detection\requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e sg1_face_detection
.\.venv\Scripts\python.exe -m sg1_face_detection download-model
```
# SG5 and the local testing UI

Double-click **Start Attendance App.cmd** to open Attendance Studio. It supports
local video and webcam sources; importing a student-photo folder; named
face boxes with Present/waiting status; camera checks and resolution selection;
attendance filters/progress; snapshots and bounded diagnostic reports.
See [app/README.md](app/README.md)
and the independent [SG5 module](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/main/sg5_attendance).



