# Four-module audit

Test orchestration lives here. SG1 detection, SG2 quality/alignment, SG3 recognition and SG4 tracking retain independent production packages and entry points.

Run from `H:\CV_Project`, after rebuilding the C++ tracker:

```powershell
.\.venv\Scripts\python.exe integration\run_audit.py --output-dir integration\output\audit_2026-10-04
```

This runs the four module suites, C++ tests, 32 seeded tracking scenes, a 3,000-frame/30-person soak with 512-value embeddings, real model boundary faults, transport backpressure, a known demo, 50 controlled quality cases, 30 empty frames, both complete supplied street videos and the retained 1080p classroom recording. Benchmarks run after the pipeline workers exit. The files and model assets already exist locally; this command does not open a webcam, enroll real students, or download new media.

Individual scripts can also run with `--output-dir`. `audit_tracking.py` takes `--binary`, `--seeds` and `--soak-frames`; the saved `tracker_before.exe` is only a reproducible reference for the three original failures. Use the rebuilt `build/attendance_tracker.exe` for application runs.

After a C++-only regression fix, verify every saved real SG3 message and repeat real process tests:

```powershell
.\.venv\Scripts\python.exe integration\verify_final_tracker.py --audit-dir integration\output\audit_2026-10-04
.\.venv\Scripts\python.exe integration\verify_final_processes.py --audit-dir integration\output\audit_2026-10-04
.\.venv\Scripts\python.exe integration\write_report.py --audit-dir integration\output\audit_2026-10-04
```

`write_report.py` consolidates recorded checks, verifies final executable fingerprints and measures standalone dense core performance. For a new audit directory, retain original regression evidence as `tracking_before/summary.json` when before/after comparison is required.

The synthetic scenes use ideal orthogonal signatures and public demo identities. Cases containing ambiguous boxes less than four pixels apart are excluded from spatial identity scoring. Successful synthetic association, input validation and file transfer tests cannot establish classroom detection/recognition accuracy, camera coverage, spoof resistance or Jetson speed.

See [the deployment audit](deployment_readiness.md) for the measured result and remaining gates.
