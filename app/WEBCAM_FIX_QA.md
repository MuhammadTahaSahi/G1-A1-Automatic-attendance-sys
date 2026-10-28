# External webcam verification — 2026-10-04

## Reproduction and change

The machine reports two cameras: `onn USB 2.0 webcam` and `USB Camera`.
Windows Camera was not running during these checks. Before the fix, bounded
subprocess tests at requested 1080p found:

| Index / backend | First frame |
| --- | --- |
| 1 / DirectShow | 1920×1080, successful, 5.17 seconds |
| 0 / DirectShow | 1280×720, successful, 2.23 seconds |
| 1 / Media Foundation | Open/read timed out after 12 seconds |
| 0 / Media Foundation | Opened, read failed with MSMF error -1072875772 |

Raw results: `integration/output/camera_backend_probe/before.json`.
This reproduces a backend/format issue rather than lack of a connected camera.
Device indices are backend-specific; no permanent name-to-index mapping is claimed.

Checks and live sessions share `app.capture.open_camera`. Windows Auto uses
DirectShow; Linux Auto retains CAP_ANY. DirectShow and Media Foundation can be
chosen explicitly on Windows. MJPG is requested before and after dimensions; drivers may
negotiate another format, and reported format is retained in source metadata.
First-frame warm-up allows eight seconds, with a nine-second initial wait;
brief empty reads are retried. The supervisor terminates blocked live camera
startup after 15 seconds and finalizes attendance as interrupted. Stops and
disconnects release capture. No camera privacy settings or drivers were changed.

UI additions: Camera driver selector, saved check settings, connection feedback,
actual dimensions/backend/index and truthful “Source FPS unavailable” for drivers
that report zero FPS. Camera-check diagnostics use the check's source, rather
than the previous attendance session's source.

The upstream documents [backend selection and properties](https://docs.opencv.org/4.12.0/d4/d15/group__videoio__flags__base.html)
and reports [MSMF initial-frame delays](https://github.com/opencv/opencv/issues/27917)
and [high-resolution MSMF problems](https://github.com/opencv/opencv/issues/25243).
Local tests establish this machine's behavior; those reports do not establish
a universal fix for every Windows camera.

## Verification

- `python -m unittest discover -s app/tests -v`: **35 passed**, including backend
  selection/validation, negotiation order, failure cleanup, warm-up empty reads,
  disconnects, camera-startup watchdog, frozen settings and existing UI safeguards.
- `python -m integration.test_live_capture --detector yunet`: **30 frames passed**
  through real SG1–SG3, native SG4 and SG5 with simulated capture; 273 superseded
  captures skipped, correct Present boxes, timestamps and resource release.
  Output: `integration/output/classroom_live_validation/d3bc8e4c5312423f89ce4b629408c2c3/`.
- `npm run build`: successful, 1.18 seconds.
- Real UI **Check camera**: index 1 / DirectShow / requested 1080p returned
  **1920×1080**, then released the camera. Reported source format was YUY2 despite
  the MJPG request; source FPS was unavailable. This was shown accurately in UI.
- Initial physical-camera UI run processed **141 frames** through all five stages
  at 1920×1080, then **Stop & save** finalized and released capture. No visible
  faces were in the camera image, so no identities or attendance were recorded.
  It exposed a remaining format issue: requesting dimensions reset the camera
  from MJPG to raw YUY2, reducing capture/processing to about 1.8 FPS.
- Format-order experiments (`integration/output/camera_backend_probe/format_order.json`)
  confirmed that applying MJPG after dimensions retains **MJPG** at 1920×1080.
  Eight-frame checks gave median steady read times of 47–62 ms. The final shared
  capture helper requests MJPG both before and after dimensions. It allows the
  driver to pick a supported format and reports what was actually negotiated.
- Final physical-camera MJPG session processed **716 frames** at 1920×1080 through
  all five stages without capture errors, averaging **9.16 whole-app frames/s**
  including startup/finalization. It skipped 697 superseded captures to retain
  the newest image. **Stop & save** finalized the session and released capture.
  Output: `app/data/sessions/0e2a38c69f2d4dda92ac2bea7084e73f/` and
  `integration/output/camera_backend_probe/after.json`.
- After stopping, **Check camera** reopened the same physical camera at
  1920×1080 / DirectShow / **MJPG**, delivered an image and released it again.
  Result: `integration/output/camera_backend_probe/reopen.json`. Reload preserved
  camera index 1, DirectShow, requested 1080p and YuNet.

Browser checks used the provided `cua_repl` APIs: correct app URL/title, readable
desktop and narrow layouts, working check/start/stop controls, no framework error
overlay, and no relevant console warnings/errors. Camera-check diagnostics now
hide saved-session timing/capture counters. Final screenshots are saved beside
the detector screenshots under the Codex visualizations directory as
`external-webcam-working.png` and `external-webcam-phone.png`.

The tests verify capture/integration; classroom recognition and attendance
accuracy still require labeled observations in the real room.
