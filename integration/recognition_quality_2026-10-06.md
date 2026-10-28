# Recognition blockage investigation — 6 October 2026

The uploaded enrollment was valid. In the failing 166-frame webcam session,
SG1 detected 166 faces, SG2 rejected all 166 for blur, and SG3 skipped all 166.
There were no completed unknown matches: the quality gate prevented recognition
inference. First-frame blur variance was 50.4 against a cutoff of 80.
[Original status](H:/CV_Project/app/data/sessions/b237336aa986411c801d208daf7e58ba/status.json),
[SG2 sample](H:/CV_Project/app/data/sessions/b237336aa986411c801d208daf7e58ba/sg2_sample.json).

## Change

The app offers **Standard** (existing blur cutoff 80) and **Camera tolerant**
(cutoff 30). Only SG2's hard blur rejection changes. Continuous quality scoring,
exposure, size, pose, alignment, SG3 cosine threshold 0.65/margin 0.08, SG4 voting
and SG5 rules retain their settings. Enrollment and standalone SG2 remain Standard.
Sessions freeze/report the quality configuration; old sessions retain Standard.
Camera tolerant is selected in the user's saved settings; it is a provisional
option, not a classroom-calibrated default.

Diagnostics show blur/cutoff, cosine and matched/unknown/skipped status. Sessions
with all detected faces rejected explain why recognition has not run. No model
was replaced/retrained, no enrollment changed, and no Amina/Lena fixture was run.

Source: [profiles](../app/quality_profiles.py),
[adapter](../app/models.py), [worker](../app/worker.py),
[server](../app/server.py), [diagnostics](../app/diagnostics.py),
[setup UI](../app/frontend/src/Setup.jsx),
[diagnostics UI](../app/frontend/src/Diagnostics.jsx).

## Tests and results

| Input/scope | Standard | Camera tolerant | Meaning |
|---|---|---|---|
| Two user-provided enrollment files | Both accepted/matched | Both accepted/matched | Both decode to identical pixels: one unique enrollment view. Enrollment self-check, not held-out accuracy. |
| One saved webcam JPEG | Blur 38.01; rejected/skipped | Accepted; quality 0.669; known cosine 0.7426 | Paired reproduction of the gate failure and fix. JPEG is a lossy proxy; original raw frames have expired. |
| Strong blur control on that JPEG, Gaussian kernel 41/sigma 8 | Blur 2.11; rejected | Blur 2.11; rejected | This heavily blurred face still fails quality. |
| Empty image control | No detections | No detections | No recognition inference. |
| 20 fresh camera frames | No detected faces | No detected faces | Acquisition succeeded, but no positive recognition validation or face ground truth. |

Five fixed cases plus 20 captured frames were evaluated under two profiles:
**50 input/profile evaluations**, not 50 people. Actual camera index 0/DirectShow
supplied **1280×720/YUY2**, despite requested 1920×1080. No production attendance
was written by this diagnostic; temporary artifacts were removed. Names, images
and embeddings are omitted from its report.
[Numeric evidence](H:/CV_Project/integration/output/recognition_quality_2026_10_06/report.json).

During verification, the user operated a new live session with Camera tolerant
and Legacy tracking: **377 frames /439 detections**, **365 quality accepts /74
rejects**, **292 known /73 unknown /74 skipped** SG3 observations, and **one Present
student** in SG5. The last frame has one known cosine 0.738 and one below-threshold
unknown cosine -0.069. The gallery contains one enrolled identity; additional
faces have no independent labels. These are operational observations, not
measured accuracy or unique-person counts. This was a new capture, not a
controlled replay of the original 166 frames. Reason counts overlap.
[Anonymous live summary](H:/CV_Project/integration/output/recognition_quality_2026_10_06/user_live_session.json).
The session averaged about 6.4 processed FPS and skipped 497 capture frames while
using the newest frame: Windows CPU full-session readings, not Jetson benchmarks.

Selected app suites passed **42 checks**, including four new regression cases
for profile validation/freezing/compatibility and skipped-vs-unknown diagnostics.
Existing HTTP/security, preview, camera supervision, names and attendance checks
passed. The portrait-based SG2 test and enrollment-duplicate fixture were not run.
Vite production build passed.
[Verification summary](H:/CV_Project/integration/output/recognition_quality_2026_10_06/verification.json).

Reproduction from workspace root:

```powershell
.\.venv\Scripts\python.exe -m integration.check_recognition_quality --live-frames 20
.\.venv\Scripts\python.exe -m unittest app.tests.test_app app.tests.test_classroom app.tests.test_http -v
# Run in app/frontend:
npm.cmd run build
```

[Diagnostic harness](check_recognition_quality.py).
It requires an idle app and uses actual user enrollment/session inputs.

## Rendered UI verification

Running URL `http://127.0.0.1:8765`; existing Playwright with installed Chrome,
because the Browser plugin was not available. Flow: load the stopped real user
session → read numeric quality/recognition diagnostics → select Standard → select
Camera tolerant. Desktop 1280×1000 and mobile 390×844 passed identity, meaningful
content, no framework overlay, console health (zero errors/warnings), screenshots,
control selection and mobile overflow checks. Browser QA did not start capture
or import photos.
[QA results](C:/Users/hamza/.codex/visualizations/2026/10/03/01a102fe-0582-7322-bf20-3ef549de8ebf/recognition-quality-ui-qa.json),
[desktop diagnostics](C:/Users/hamza/.codex/visualizations/2026/10/03/01a102fe-0582-7322-bf20-3ef549de8ebf/recognition-quality-diagnostics.png),
[mobile control](C:/Users/hamza/.codex/visualizations/2026/10/03/01a102fe-0582-7322-bf20-3ef549de8ebf/recognition-quality-mobile.png).

Initial QA attempts failed when a concurrent user session disabled controls,
when an assertion raced setup initialization, and when a text locator selected
a hidden option. The harness now waits for initialized/enabled setup and scopes
diagnostic locators. Final checks passed; these were QA issues, not additional
recognition failures.

## Limits and next test

Collect distinct enrollment views and separately captured, labeled known/unknown
classroom frames. Cutoff 30 was selected for this demonstrated camera blockage;
it needs representative validation. Softer accepted frames may have less reliable
recognition evidence. Improve focus/front lighting and check actual camera mode.
The fix restores recognition and live attendance operation but does not establish
classroom accuracy or Jetson readiness. Server remains running for user testing.
