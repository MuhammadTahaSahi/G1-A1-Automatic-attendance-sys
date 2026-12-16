# PR 61 review — 16 December 2026

Reviewed the 15-file SG4 change against main `22e592a`; original PR head
`7519afa8a5b97ae5b15275edc3a8737b3d8177d3`. The user authorized review and merge.

Two replay-tool defects were corrected during review:

- Capture resume checked only selection settings. It now checks the effective
  quality/recognition configuration, gallery fingerprint, source-video identity,
  geometry and timing before reusing existing chunks. `--skip-hash` still
  explicitly omits content hashing and cannot detect every same-size edit.
- Review rendering started at source frame zero even for a nonzero capture
  start. It now selects `start_frame + n * step`, passes the capture start from
  the handoff command, handles two-digit source dimensions, and reports encoder
  failure instead of returning a successful frame count.

Validation uses Windows, Python 3.11.9, w64devkit GCC 15.2, CMake/Ninja and the
project's pinned Eigen/JSON/ZeroMQ sources. No face images, enrollment galleries,
recognition models or camera/Jetson execution were used in this review.

- [Native tests](native-tests.txt): CTest 1/1, covering 64 native cases.
- [Python tests](python-tests.txt): 23 app cases and four focused replay-tool
  regressions. The FFmpeg regression creates 12 plain-color frames and verifies
  that the rendered review contains source frames 5, 7 and 9, rather than 0, 2
  and 4. Other regressions cover incompatible resume inputs and encoder failure.
- The first focused test run had one failure: the 64×48 fixture exposed the
  renderer's three-digit-only geometry parser. The parser was corrected and
  the complete focused/app selection passed afterward.

- [IPC tests](ipc-tests.txt): five passed, one skipped because the optional
  synthetic video-camera fixture was not generated.
- [Synthetic IPC demo](ipc-demo.txt): 180 frames, all eight contract/behavior
  checks passed. This uses geometry/identity controls, not real biometrics.

Historical
classroom accuracy, real-recording results and target deployment claims retain
their original scope. GitHub had no check runs/status contexts at the reviewed
head; the desktop diagnostics connection was unavailable, so check status was
inspected using authenticated GitHub REST instead.
