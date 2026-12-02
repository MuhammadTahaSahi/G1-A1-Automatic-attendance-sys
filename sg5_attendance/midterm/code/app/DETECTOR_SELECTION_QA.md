# Detector selection verification — 2026-10-04

YuNet is the default for new app sessions/imports. SCRFD-2.5G remains selectable;
the standalone SG1 implementations, SCRFD weights and Jetson deployment plan
were retained. The selector freezes during a task and persists when starting a
session or import. The worker records the selected model hash and full profile.
SG1's strict output contract is unchanged; all downstream modules consume it.

## Automated checks

- `python -m unittest discover -s app/tests -v`: **28 passed**. Includes default
  selection, both valid choices, rejection of invalid choices before spawning,
  import forwarding, saved settings, frozen sessions and existing UI safeguards.
- `python -m integration.test_detector_selection`: **6 cases / 580 frames passed**
  through real SG1–SG3, native C++ SG4 and SQLite SG5. Both detectors recognized
  DEMO001 on all 180 portrait frames and marked it after the default evidence
  thresholds. YuNet reused the existing SCRFD enrollment gallery successfully.
  A fresh YuNet enrollment also passed a 90-frame run. Forty portrait frames
  stayed unmarked, 30 empty frames produced zero detections, and 60 user street
  frames produced zero known identities and no false attendance marks. Other
  enrolled identities stayed absent; the active gallery was preserved.
- `python -m integration.test_live_capture --detector yunet`: **30 frames passed**
  with simulated live capture and real models/tracker/attendance. Latest-frame
  capture skipped 275 superseded images, released capture, kept timestamps
  increasing and produced named Present boxes. Its explicit test policy was
  10 frames / 300 ms; app defaults remain 60 frames / 3 seconds.

Reports: `integration/output/detector_selection/2333af439eea4b169056963703be6835/report.json`
and `integration/output/classroom_live_validation/a69eb45babd345419ae461c890c0f6f4/`.

## Local CPU measurements

Three identical 1920×1080 street frames at indices 0/30/60, warm-up then twelve
timed calls per detector, on this Windows computer. YuNet uses a 640-pixel input
width cap, threshold 0.6; SCRFD retains a 1920-pixel long-side cap, threshold 0.5.

| Detector | Median detection time | Detections on the three frames |
| --- | ---: | --- |
| YuNet | 25.5 ms | 9 / 8 / 7 |
| SCRFD-2.5G | 347.1 ms | 21 / 24 / 22 |

This is about 13.6× faster for SG1 at these profiles, not a whole-app FPS claim.
There are no labeled face counts for the street recording; these detection
counts do not establish precision or recall. The smaller input clearly changes
coverage. With YuNet, the street integration run averaged SG1 29.6 ms, SG2 71.7 ms,
SG3 178.6 ms and SG5 14.3 ms per frame. Remaining stages, file handoff and preview
work limit total throughput. Measurements reflect current local workstation load.
They are not Jetson or crowded-classroom deployment benchmarks.

## Browser verification

Verified `http://127.0.0.1:8765/`, title **Attendance Studio**, through the supplied
`cua_repl` browser APIs and their scoped Playwright locators. Three UI demo runs
completed (YuNet, SCRFD, YuNet), each processing 180 frames across all five stages,
with 180 known identities, 176 qualifying observations and one Present mark at
4.2 seconds. Named green boxes matched the saved final frame; the other enrolled
identity stayed absent. The detector selector was disabled during a run. Changing
the next-run selector did not relabel the saved session's detector. After the
final run, reload and waiting for initialized controls confirmed saved YuNet
selection. No relevant console warnings/errors, alerts or framework overlay.

Desktop screenshot and 390×844 narrow-screen screenshot show readable controls
without clipping/overlap. The temporary viewport was reset. Screenshots:
`C:/Users/hamza/.codex/visualizations/2026/10/03/01a102fe-0582-7322-bf20-3ef549de8ebf/detector-selector.png`
and `detector-selector-phone.png` in that directory. The active two-student
gallery was preserved, and original webcam index 1 / requested 1080p settings
were restored with YuNet selected for the next session.

Physical webcam and classroom coverage were not retested in this change. Use
diagnostics to compare actual source size, stage timing, missed faces, quality
rejections and attendance with manual observations. Deployment accuracy remains
unestablished by these demo fixtures.

## Build repair

The initial Rollup tree-shaking pass stayed in transformation for over six
minutes, using about 2.7 GiB RAM. With tree shaking disabled and minification
retained, `npm run build` completed in 1.2 seconds. The resulting JS bundle is
216 kB / 68 kB gzipped. The Vite config now uses this setting for repeatable builds.
Also corrected empty-source diagnostics so sessions with zero frames show
“Waiting for source” instead of undefined dimensions / NaN FPS.
