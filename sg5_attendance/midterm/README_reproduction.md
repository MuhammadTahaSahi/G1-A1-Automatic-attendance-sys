# SG5 advisory follow-up — 22 November 2026

This is an additive reproduction guide, not a replacement for Bahram's
[evaluation README](README_mid_evaluation.md), [submitted runtime](latency.md),
[demo link](demo_link.md), or [code snapshot](code/).
Those files remain unchanged. The original submission is recorded in commits
`e535bca`, `3ef6a1a`, and `f99baf4` by `bahr4mm` on 17 November 2026.

## Fresh setup and executable snapshot

Run from the repository root with Python 3.12 (package supports >=3.10).
No face images, model downloads, camera or GPU are needed for SG5 validation.
The new dependency file isolates SG5 from the original full-pipeline pins.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r sg5_attendance/midterm/code/requirements_sg5.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe sg5_attendance/midterm/reproduce.py test
.\.venv\Scripts\python.exe sg5_attendance/midterm/reproduce.py benchmark --repeats 5 --output sg5_attendance/midterm/output/my-run
```

On Linux/macOS replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.
The benchmark refuses to overwrite a nonempty output directory. It imports only
the preserved SG5 snapshot and verifies the imported engine path. JSON records
source hashes, dependencies, environment, raw per-call times, and decisions.

Run the original submitted CLI and all its existing SG5 tests from `code/`:

```powershell
Push-Location sg5_attendance/midterm/code
../../../.venv/Scripts/python.exe -m unittest discover -s sg5_attendance/tests -v
../../../.venv/Scripts/python.exe -m sg5_attendance mock --database ../output/primary.sqlite --policy ../policies/primary.json --export ../output/primary.csv
../../../.venv/Scripts/python.exe -m sg5_attendance mock --database ../output/backup.sqlite --policy ../policies/backup.json --export ../output/backup.csv
Pop-Location
# Also validate the production copy, from repository root:
.\.venv\Scripts\python.exe -m unittest discover -s sg5_attendance/tests -v
```

Use a fresh database path/session for each replay. To replay real SG4 output,
replace `mock` with `process --input tracks.jsonl --roster roster.json` and use
the same policy/database/export options. Keep student evidence out of Git.
The native IPC test explicitly skips when `build/attendance_tracker(.exe)` is
absent relative to the code tree under test; a skip is not a native handoff pass.
Building SG4 is optional for standalone SG5 tests. Use the root CMake project
with a C++17 compiler, CMake >=3.24, and the pinned dependencies declared in
`sg4_tracking/CMakeLists.txt`; no SG4 source changes are needed.

## Algorithm selection and explicit backup

The submitted primary and backup are two configurations of the same temporal
consecutive-streak algorithm, not two different algorithm families. The advisory
does not prescribe a distinct family. This follow-up retains Bahram's selection.

| Setting | Primary (unchanged default) | Backup (opt-in experiment) |
|---|---:|---:|
| Consecutive eligible observations | 60 | 15 |
| Minimum source-time duration | 3000 ms | 3000 ms |
| SG4 vote confidence | 0.80 | 0.80 |
| Maximum source-time gap | 1000 ms | 2000 ms |
| Track-history TTL / capacity | 5000 ms / 512 | 5000 ms / 512 |

Primary rejects short identity flicker and brief appearances. Backup reduces the
observation-count burden for low-rate input while retaining duration, confidence,
roster, duplicate, and persistence checks. At 4 Hz, 15 observations span 3.5 s;
the default needs at least 59 intervals (14.75 s). This is a policy illustration,
not a measured camera rate. Both configurations still reset on missing frame IDs,
lost/pending/weak observations, or excessive time gaps. A larger `max_gap_ms`
does **not** bridge missing frame IDs or solve occlusion by itself.

The backup is uncalibrated and can admit sustained wrong identities sooner.
It must not replace the production default without held-out classroom evidence
and teacher review. No automatic switch is implemented. Existing SG5 issues
#33 (calibration), #34 (manual attendance comparison), and #35 (teacher review)
remain open. SG4 vote confidence is not recognition probability; cached identities
are not fresh biometric matches on every counted observation.

## Evidence and known limitations

See [verification](verification_2026-11-22.md) for actual tests/timing and
[audit](advisory_audit.md) for requirements, ownership and blockers.
The new runs use synthetic track messages only. They do not verify camera FPS,
recognition accuracy, classroom attendance accuracy, Jetson latency, or the
contents/accessibility of the submitted Drive video.

Preserved behavior: stopped/interrupted sessions also label unconfirmed rows
Absent, and malformed input terminates streaming. Treat these outputs as
incomplete evidence requiring review, not final attendance. Uncommitted local
experiments addressing these behaviors were inspected but are not part of this
branch and have not been published or claimed as validated here.

## AI and open-source disclosure

The original evaluation README reports Claude (Anthropic) assistance and no
copied/adapted open-source implementation. That historical statement is preserved
as the author's disclosure; this audit cannot independently establish its origin.

OpenAI Codex generated this follow-up's reproduction runner, policy controls,
configuration examples, documentation and audit artifacts, and ran the reported
commands. Human review is pending. No third-party algorithm implementation was
copied into these additions. They call the existing repository SG5 engine.

Open-source runtime dependencies are [Python](https://www.python.org/), its
[SQLite interface](https://docs.python.org/3/library/sqlite3.html),
[SQLite](https://www.sqlite.org/), [pyzmq](https://github.com/zeromq/pyzmq), and
[jsonschema](https://github.com/python-jsonschema/jsonschema). Transitive
dependencies are attrs, jsonschema-specifications, referencing, rpds-py, and
typing_extensions, pinned in `code/requirements_sg5.txt`. Installed package
metadata records their versions; upstream license terms continue to apply.
