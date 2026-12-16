# SG5 — attendance decisions

Implementation files: [Python package source](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/main/sg5_attendance/sg5_attendance).

Canonical navigation: [SG5 on main](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/main/sg5_attendance).
Use `main` for current source and documentation. The historical branch uses
`modules/sg5_attendance/`; see the [branch guide](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/docs/GIT_BRANCHES.md).

Post-midterm submission: [preserved evaluation README](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/sg5_attendance/midterm/README_mid_evaluation.md).
For the additive 22 November advisory audit, explicit primary/backup policies,
SG5-only setup, tests, measured synthetic latency and AI/dependency disclosure,
see [reproduction guide](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/sg5_attendance/midterm/README_reproduction.md). Bahram's original
submission remains unchanged; the production default below is unchanged.

Independent CPU-only Python module. It consumes the exact SG4 v1 JSON contract
and imports no camera, face detection, recognition, NumPy, OpenCV, ONNX or GPU
runtime. It runs alone with mocks/replays or connects to SG4 with ZeroMQ.

```powershell
.\.venv\Scripts\python.exe -m pip install -e sg5_attendance
.\.venv\Scripts\python.exe -m sg5_attendance mock --database sg5_attendance\output\demo.sqlite --export sg5_attendance\output\demo.csv
.\.venv\Scripts\python.exe -m unittest discover -s sg5_attendance\tests -v
```

Use a different `--session-id` for each new run (omitting it generates one).
The roster is explicit: `{"S001":"Student name","S002":"Another student"}`,
or a list of `{"student_id":"S001","name":"Student name"}` objects.

## Policy

Default Present rule: **60 consecutive eligible observations AND 3 seconds**.
Each counted observation must be current (`observed=true`), geometrically
confirmed, identity-confirmed, in the roster, and have SG4 confidence >= 0.80.
Every accepted frame increments attendance by at most one per student. SG4's
cumulative `frames_seen` is validated for consistency, never added to the count.
It includes pre-confirmation hits and cannot establish attendance by itself.

A frame-ID gap, lost/pending/low-confidence observation, or source-time gap
over 1 second resets the current streak. Cumulative qualifying evidence remains.
A new track ID for the same student merges into one attendance row. Continuous
confirmed fragments can continue a streak; separated fragments cannot add
short streaks to satisfy the consecutive-frame requirement. Present remains
Present for that session after qualification. Unknown/unlisted identities never
create roster entries or attendance rows.

SG4 confidence is identity-vote agreement, **not a probability of correctness**.
Its cached identity can survive a frame without a new recognition result; the
v1 output does not expose recognition freshness. SG5's counters therefore
describe confirmed track observations, not fresh biometric matches on every
frame. Recognition thresholds, camera coverage and deployment acceptance still
need evaluation with real labeled classroom recordings.

## Interfaces and independent operation

`sg5_attendance/schemas/sg4.input.schema.json` is a local snapshot of SG4's
output schema. A regression test compares both schemas. Ingestion rejects
non-finite numbers, invalid lifecycle/time transitions, duplicate ownership,
reused retired IDs, conflicting duplicates and out-of-order streams.
Exact retransmission of the latest frame is idempotent, even after restart.
One session accepts one ordered camera stream. Restarting SG4 requires a new
session because its geometry/history belongs to the previous process.

```powershell
# SG4 PUB binds its output; SG5 SUB connects (default pattern).
.\.venv\Scripts\python.exe -m sg5_attendance serve --database app\data\attendance.sqlite --roster roster.json --endpoint tcp://127.0.0.1:5556 --status sg5-status.json
# Reliable PUSH/PULL option: SG4 PUSH binds; SG5 PULL connects.
.\.venv\Scripts\python.exe -m sg5_attendance serve --database attendance.sqlite --roster roster.json --input-pattern pull --endpoint tcp://127.0.0.1:5556
# Offline replay.
.\.venv\Scripts\python.exe -m sg5_attendance process --database replay.sqlite --roster roster.json --input sg4-tracks.jsonl --export replay.csv
# Independent mock generator, also capable of PUB/PUSH publishing.
.\.venv\Scripts\python.exe sg5_attendance\tools\mock_tracker.py --output mock-tracks.jsonl
```

`serve` polls Stop every 100ms (`--stop-file`), limits messages to 4 MiB and
queues to 16, and finalizes as interrupted after an input timeout. Timeout
defaults to 30 seconds; `--idle-timeout 0` disables it. Stop creates a stopped
session; EOF/max-frames completes a session. A malformed input interrupts the
session instead of silently generating a complete attendance sheet.

An optional `--policy policy.json` accepts the fields in `Policy`: min_frames,
min_duration_ms, min_confidence, max_gap_ms, track_ttl_ms, max_active_tracks.
Use configuration appropriate to your sampling rate and SG4 lifetime settings.
The default track-history TTL is 5 seconds and capacity 512; expired missing
tracks are flushed. Unknown tracks leave no track-evidence rows on disk.

## Persistence and evidence

SQLite tables: `sessions`, `attendance` and `track_evidence`. Each input frame
commits evidence and the source checkpoint in one transaction. One OS-level
writer lease per database prevents concurrent resume/writer races; readers are
allowed. The OS releases the lease after a process crash. Resume is explicit:
`--session-id existing-id --resume`, and cannot change a stored roster or policy.
The UI always starts a new session; it never resumes an old camera automatically.

Evidence includes first/last qualifying source timestamps, total qualifying
and observed frames, average qualifying confidence, best streak/duration, track
segments, confirmation time, UTC reception times and gallery digest. Source
milliseconds represent time inside the video/capture, not the date the video
was recorded. All roster students appear in the sheet. Until finalization the
unqualified status is Not yet confirmed; afterward it is Absent. Absent means
insufficient collected evidence, not proof of physical absence.

SQLite WAL permits the UI to read while SG5 writes; synchronous FULL is chosen
for committed attendance durability. Keep the database on a local filesystem.
See [SQLite's WAL documentation](https://www.sqlite.org/wal.html) for concurrency,
local-filesystem requirements and synchronization behavior. Exported CSV escapes
formula-like student IDs/names. `sg5 export --database ... --session-id ...
--output ...` exports any stored session.

The five-stage UI/orchestration lives separately in [app](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/app/README.md).
The verification report is [integration/sg5_verification.md](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/integration/sg5_verification.md).

See [final validation](final-validation/README.md) for policy replay, independent roll-call scoring, synthetic results and the proposed teacher workflow.
