# Attendance Studio

**6 October 2026:** choose **Face tracker → Observation tracker** for new tests.
It tolerates face-box jitter and brief detection gaps and follows current boxes.
**Legacy tracker** keeps the previous algorithm for comparison; choose between
runs. Session configuration/diagnostics record the actual tracker and frozen
settings. Old saved sessions retain legacy behavior. Restart the app after this
update. [Comparison and test limits](../integration/sg4_stability_2026-10-06.md).

Double-click **Start Attendance App.cmd** in the project root. It starts the
local server without a terminal window and opens `http://127.0.0.1:8765`.
The current workspace already has the Python modules, native SG4 binary and
built UI. Alternatively, from the project root:

```powershell
.\.venv\Scripts\python.exe -m app.server --open-browser
```

The retired prepared portrait demo is not created or offered by the live app.
Import a labeled student-photo folder before starting a video or webcam session.
Camera access starts only when **Check camera** or **Start session** is pressed. Choose index 0 first;
try 1 for a second camera. Select 1080p, 720p or 640×480. **Check camera** shows
one image, reports the actual resolution and releases the device without
recording attendance. The actual mode is chosen by the camera driver; OpenCV
[documents driver-dependent capture properties](https://docs.opencv.org/4.12.0/d8/dfe/classcv_1_1VideoCapture.html).
No browser camera permission is needed: capture
uses OpenCV in the local worker. Stop releases the capture and tracker.

For the external USB webcam on this Windows computer, choose **camera index 1**,
**Camera driver → DirectShow** (Auto also uses DirectShow on Windows), and 1080p.
Press **Check camera** before starting: the UI now shows the actual resolution
and driver. Camera indices can differ across drivers or after reconnecting a
device. Close Windows Camera and other programs using the webcam first.
The old automatically selected Media Foundation path stalled during local
testing; DirectShow delivered a 1920×1080 frame. Both checks and sessions now
share the same driver and MJPEG format negotiation. Resolution changes reset
this USB camera to slow raw YUY2; the app reapplies MJPG after setting dimensions.
Diagnostics reports the actual negotiated format. The app allows delayed
initial frames, retries brief empty reads, and interrupts a blocked live camera
startup after 15 seconds with a useful error. It does not change camera privacy
settings or drivers. Auto retains platform-default capture on Linux/Jetson.
See the [OpenCV capture backend definitions](https://docs.opencv.org/4.12.0/d4/d15/group__videoio__flags__base.html)
and [upstream Media Foundation startup report](https://github.com/opencv/opencv/issues/27917).
Source FPS is shown as unavailable when the driver does not report it; live
timestamps always use monotonic capture time.

Choose **Face quality for recognition → Camera tolerant** if the feed detects
your face but diagnostics reports every frame rejected as blurred. Standard
uses the original blur cutoff 80; Camera tolerant uses 30. Other quality checks
and recognition similarity thresholds retain their settings. Photo import always
uses Standard. The chosen session configuration is frozen and reported; older
sessions retain Standard. Diagnostics now shows blur/cutoff and match similarity,
and explains when quality rejection prevented recognition from running.
This option resolved the observed room-camera gate failure; classroom validation
is still required. See the [investigation](../integration/recognition_quality_2026-10-06.md).

For videos choose Video and enter the full local file path. The UI shows real
stage totals, annotated SG4 tracks, attendance evidence and Export CSV. Controls
are disabled during a run/import. Stop can also cancel a photo import.

Choose **Face detector** in Session setup. New app requests default to **YuNet**,
using a 640-pixel input-width cap for faster CPU detection. Source video and
overlays retain their original resolution, including 1080p. Smaller input can
miss distant faces. **SCRFD-2.5G** remains available with its existing 1920-pixel
long-side cap; its code, weights and Jetson deployment plan are retained.

**YuNet → classroom detail (960 px)** is an additional option for small/distant
faces. The default remains the fast 640 profile. In 488 held-out WIDER validation
images, local small-face recall improved from 28.8% to 43.4%; native face-width
and height ≥32 recall improved from 86.7% to 88.8%. This costs more CPU time:
the same three 1080p street frames took a median 13.0 ms at 640, 27.3 ms at 960,
and 150.5 ms with SCRFD. These are detector timings, not whole-app FPS. Original
pixels, box coordinates and SG1..SG5 contracts stay the same. Compare camera
coverage and processing FPS in Classroom diagnostics before choosing a profile.
In the downloaded classroom COCO test excluding shared source images (14 images,
527 face boxes), detection recall at IoU .5 was 78.6% / 84.3% / 95.8% for fast
YuNet / YuNet classroom / SCRFD. This is native 720p detection evidence, not
student recognition accuracy. Full protocols and remaining limitations are in
[the face dataset audit](../benchmarks/FACE_DATASET_RESULTS.md).

Use 3–5 **different** accepted photos per student, including frontal and slight
left/right views. In the local LFW held-out protocol, three requested references
raised end-to-end known-person recall from 22% to 52% at unchanged recognition
thresholds. This remains insufficient for deployment. Imports now deduplicate
exact file bytes within each student so copied files cannot overweight a
centroid or inflate reference counts. The UI shows how many students have fewer
than three accepted photos. Existing galleries remain readable; re-import when
adding references or removing previously enrolled duplicates.
Stop the current task before changing detectors. Starting a session or importing
photos saves the choice. Classroom diagnostics reports the detector actually
used by that session, even if you select another detector for the next run.

The selected detector also handles photo import. Existing galleries remain
usable because SG2 alignment and SG3 embedding profiles are unchanged. Switching
does not automatically replace a gallery. Import again only when you want a
new enrollment revision; crop differences should be checked with real students.
Session reports record the detector/model checksum and complete detector profile.
Older saved configurations without a detector field continue to replay with
SCRFD. Standalone SG1 defaults and downstream quality/attendance rules are unchanged.

## Classroom test workflow

1. Import the student photo folder and expand **Student names** to save real
   display names against the enrolled IDs. Names support Unicode. They are
   explicit metadata; recognition still matches the original student IDs.
2. Choose **Webcam**, camera index and resolution. Press **Check camera** to
   inspect framing before starting. Close other applications using the camera.
3. Set a session name. Under **Classroom test options**, enter your manual count
   of visible faces if useful; keep diagnostic observations enabled.
4. Press **Start session**. In **Names & attendance** mode, gray boxes are
   unidentified tracks, amber boxes show confirmed names waiting for enough
   attendance evidence, and green boxes mean **Present**. Only currently
   observed SG4 tracks have boxes. The attendance table retains marked students
   even when they leave the view. Filter **Present** to see who has been marked,
   or search by name/ID. Marked time and last-seen time are elapsed source times.
5. Switch **Show → Face quality** to locate small, blurred, dark or badly posed
   faces excluded from recognition. **Clean feed** hides boxes. Quality boxes
   do not claim a student identity. Rejection totals and stage timings appear in
   **Classroom diagnostics**. The expected count is a visual comparison, not an
   accuracy score or attendance rule.
6. Use **Full screen** for the live viewer. **Stop & save** stays available there;
   Escape exits. If the browser refuses fullscreen, an expanded viewer opens.
   [Fullscreen availability depends on browser policy and a user gesture](https://developer.mozilla.org/en-US/docs/Web/API/Element/requestFullscreen).
7. **Save snapshot** keeps the current image and selected overlay locally and
   offers a PNG download. One latest snapshot is retained per session/check.
   After **Stop & save**, download the **test report** ZIP and **Export CSV**.
   Compare them with your manual roll call and note missed faces, incorrect
   identities, camera placement, lighting and motion when reporting results.

Live camera capture continuously drains into one latest-frame slot so a slow
inference cycle does not accumulate a queue of old frames. Capture skips are
shown separately from processed frames. Video tests still process every frame.
Names and boxes are delivered atomically with their exact JPEG frame, and SVG
overlays preserve source coordinates and Unicode text. A warning appears when
the running pipeline stops publishing results. Processing FPS includes startup
and finalization time; latency measures capture/read return to inference result,
excluding browser transport/render time. Camera-reported FPS can be unavailable.

The report includes session settings/model provenance, attendance, retained
observations, the last raw preview with box metadata, and the latest annotated
snapshot when saved. Observation logs rotate over four files with a combined
32 MiB limit; the manifest lists retained frame ranges. It excludes enrollment
embeddings, original student photos and model files. It contains names and a
recent source image. No full classroom video is recorded by this UI.

## Use your student photo database later

Enter the source photo folder and press **Import photos**. Recommended layout:

```text
H:\Students\
  S001\
    front.jpg
    another-clear-photo.png
  S002\
    front.jpg
```

Folder names are student IDs. A flat folder with `S001.jpg`, `S002.png` also
works. Formats: JPG/JPEG, PNG, BMP and WEBP. Limit 32 photos/student, 4096
students, 8192 photos total; images must be <=16 MiB and <=16 megapixels.

For bulk display names, put an optional UTF-8 **students.csv** at the photo root:

```csv
student_id,name
S001,Amina Khan
S002,Ali Ahmed
```

Use these exact columns. IDs must have photos; duplicate IDs, empty names and
extra fields are rejected. Missing names fall back to student IDs. You can
also edit names in the UI between sessions. Saved names apply to future runs;
earlier attendance records retain their original names.

Photos pass through real SCRFD detection, SG2 quality/pose/alignment and SG3
embedding enrollment. A photo must contain **exactly one detected face**.
Ambiguous group photos, unreadable files and unsuitable quality are rejected.
Every requested student needs at least one accepted photo. Import failure or
cancellation retains the previous gallery; successful import replaces the
active gallery atomically with a new revision. Original source photos are
read-only and never overwritten. Detailed rejection reasons are in the import
report named in the job result. Changing the path requires importing it before
starting, preventing an accidental run with the previous database.

The session freezes the roster, gallery digest and attendance policy. Import
the next revision between sessions. Recognition never enrolls unknown faces.
After replacing the demo gallery, use a matching video/webcam source; the demo
portrait will correctly remain unknown if DEMO001 is no longer enrolled.

Defaults are 60 consecutive confirmed observations, at least 3 seconds and
minimum SG4 confidence 0.80. Expand Attendance rules to change them for testing.
For deployment calibrate them using actual camera/frame rate and labeled data.
Absent means insufficient reliable camera evidence; see the SG5 README.

## Local outputs and architecture

`app/data/attendance.sqlite` stores all sessions and attendance evidence.
`app/data/galleries/<revision>/` contains generated galleries and import reports.
`app/data/sessions/<session>/` contains configuration/provenance, bounded live
frame/face leases, status, a recent preview, sample contracts, CSV and final JSON.
The database contains reception UTC times and source elapsed milliseconds.
The app retains session outputs; manage/backup them as part of deployment.
It does not record an entire webcam video or archive every face/frame.

SG1, SG2, SG3 and SG5 retain their standalone CLI/API interfaces. The app is
the explicit integration layer. In its isolated model worker, SG1 → SG2 → SG3
use their validated versioned contracts and leased files; SG3 → native C++ SG4
uses JSONL stdin/stdout; SG4 → CPU-only SG5 uses its JSON contract. Sequential
processing bounds queued images, makes source timing explicit and keeps model
work away from the web-server process. No model code was copied into the UI.
SG5 also supports ZMQ SUB/PULL for the multi-process deployment topology, tested
against SG4's native PUSH output. The UI is intentionally a local prototype and
binds only 127.0.0.1. It is not an Internet-facing service. Python's
[HTTP server documentation](https://docs.python.org/3/library/http.server.html)
describes the underlying server's production limitations.

For a clean checkout install SG1/SG2/SG3/SG5 in your Python environment, prepare
their model files, build the native SG4 target, then build the frontend:

```powershell
cd app\frontend
npm ci
npm run build
```

Node is needed for frontend development/building, not for running the built UI.
Frontend uses pinned React/Vite dependencies and a lockfile. Rebuild after edits.
Do not point this testing app at a public network interface. On Jetson run the
same local Python server after building SG4 for ARM/Linux and configuring the
upstream inference backends; SG5 remains CPU only.

Verification: `python -m unittest discover -s app/tests -v`,
`python -m unittest discover -s sg5_attendance/tests -v`, and
`python -m integration.test_sg5`. The last command runs real five-stage fixtures
and the 10,000-frame attendance soak. It does not open your webcam.
Detector selection checks: `python -m integration.test_detector_selection` and
`python -m integration.test_live_capture --detector yunet`. These use real models,
native SG4 and demo/negative fixtures; the live test simulates capture without
opening a physical webcam. The selection test requires DEMO001 in the active
gallery and the existing user street recording. Outputs go to
`integration/output/detector_selection/`.

## Proposed attendance review

After a session, review every proposal, record corrections and finalize before exporting reviewed attendance. Automatic results remain separate. Teacher approval is pending. See the [walkthrough and limitations](../sg5_attendance/final-validation/README.md#teacher-walkthrough).
