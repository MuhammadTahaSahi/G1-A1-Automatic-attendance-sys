# Classroom UI verification — 4 October 2026

The tested flow is: open Attendance Studio → save explicit demo names → choose
a source → run real SG1–SG5 → inspect named boxes and attendance → save a
snapshot → download the attendance CSV and diagnostic report.

## Environment and result

Windows, local Python 3.11 / CPU ONNX Runtime, native C++ SG4, React/Vite build.
URL: http://127.0.0.1:8765/. Verification used Codex's in-app browser through
`cua_repl`, with its Playwright locator interface. No external browser fallback
was used. Desktop layout: 1505×1045. Narrow layout: 390×844.

| Check | Result | Evidence |
|---|---|---|
| App identity / meaningful render | Pass | Attendance Studio title, setup, feed, attendance and diagnostics |
| Framework overlay / console | Pass | No framework error overlay; no relevant console warnings/errors |
| Explicit student names | Pass | `Amina (demo) · آمنہ` saved against DEMO001, displayed on the face and in exports |
| Box / image correspondence | Pass | One atomic JPEG+metadata bundle; original coordinates preserved; quality mode uses SG2 x/y/width/height |
| Present behavior | Pass | Full 180-frame demo: 176 qualifying observations, Present at 4.2s |
| Insufficient evidence | Pass | 40-frame recording: 36-frame best streak, Absent; amber identified box shows 36/60 |
| Filters / search / clean feed | Pass | Present filter and ID search retain marked student; Waiting filter excludes Present; clean mode removes boxes |
| Source error | Pass | Missing video produces a visible error; corrected source starts successfully |
| Initial setup loading | Fixed | Fields stay disabled until saved settings are loaded, preventing early edits from being overwritten |
| Fullscreen / stop | Pass | Fullscreen entered/exited using controls; Stop & save retained and finalized a 124-frame session |
| Camera controls | Pass in simulation | Index/resolution selectors rendered; probe success/failure releases capture and reports actual 640×480 despite 1080p request |
| Latest camera frame | Pass in simulation | Real five-stage 30-frame run skipped 167 producer frames, used increasing capture timestamps and released capture |
| Snapshot | Pass | PNG includes the selected boxes and Unicode name; retained locally with frame/context metadata |
| Report / CSV | Pass | Downloaded ZIP/CSV/PNG inspected; brief result Absent with 40 rows; final result Present with 180 rows and preview/snapshot frame 179; Unicode CSV has a UTF-8 BOM |
| Desktop / narrow layout | Pass for tested views | Desktop names/table readable; narrow setup controls wrap and table has its own horizontal scroll |

## Automated checks

- `python -m unittest discover -s app/tests -v`: **25 passed**. Includes name/CSV
  validation, session roster freezing, busy-task guards, cross-context preview
  rejection, image/coordinate dimensions, bounded log rotation, safe report
  contents, live capture behavior, probe cleanup and PNG snapshot validation.
- `python -m unittest discover -s modules/sg5_attendance/tests -v`: **35 passed**.
- `python -m integration.test_sg5 --output integration/output/classroom_ui_validation`:
  **4 cases passed, 310 real-model frames**. Positive portrait Present; short
  portrait, empty room and unknown street Absent. The **10,000-frame soak**
  retained 51 active unknown tracks and persisted no unknown attendance segments.
- `python -m integration.test_live_capture`: **passed**, 30 frames through actual
  SG1–SG5 with a simulated camera. This fixture uses explicit test rules of
  10 frames / 300 ms; the separate video tests use the default 60 frames / 3s.
- `npm run build`: successful production bundle, no new dependencies.

Detailed numerical reports:
[video/soak report](../integration/output/classroom_ui_validation/report.json),
[simulated live report](../integration/output/classroom_live_validation/report.json).

## Scope and remaining checks

This is ready for supervised classroom testing. These fixtures prove module
handoffs, display behavior and temporal rules, not real classroom recognition
accuracy. The demo identity is explicitly artificial. Physical camera drivers,
real classroom enrollment, seating coverage, illumination, identity confusion,
multi-student UI crowding and Jetson throughput remain to be measured.

Snapshot downloads in the in-app browser did not produce a usable generic
download-event notification. The app now saves the annotated PNG locally before
offering its ordinary download link, and the stored PNG and HTTP download/report
paths were verified. No physical webcam was opened during this verification.

Fullscreen controls and Escape were exercised in the final build. Other
browser fullscreen policies remain untested; the app supports a large-view
fallback.

The initial design's white workspace, setup rail and teal controls are retained.
Functional additions intentionally expand the preview toolbar, attendance
summary and diagnostics. Screenshot evidence is saved in the Codex task's
visualizations folder, with a final desktop view and a narrow setup view.

For the classroom run, follow [the app guide](README.md#classroom-test-workflow).
After Stop & save, keep the CSV and test report with a manual roll call and
notes about missed faces or incorrect names.
