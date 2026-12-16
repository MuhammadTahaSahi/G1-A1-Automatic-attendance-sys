# SG5 validation and proposed teacher review

Based on main 1cc89ea (SG4 handoff PR #61). Issues #10, #48 and #58 already covered the evidence engine, reproducible package and policy comparison. Their artifacts, automatic API, CSV and database schema remain unchanged. This work adds offline replay, roll-call scoring and a separate review journal. All published examples here are synthetic.

|Issue|Implemented and exercised|Still required for acceptance|
|---|---|---|
|#33|Two-policy replay, controls and per-student evidence|Consented representative SG4 streams and roster, independent labels, development and held-out evaluation, approved policy choice|
|#34|ID-based comparison, validation, confusion matrix and diagnostic rows|Independent roll call covering the same students and time interval, real disagreement analysis|
|#35|Local review, corrections, history, locking and export|Teacher walkthrough and explicit approval before operational use|

## Reproduce from repository root

Use PowerShell with Python 3.12 activated. Choose a fresh run directory each time. SG5 uses CPU comparisons, counters and SQLite transactions on SG4 metadata. No image inference or GPU dependency is needed for replay.

```powershell
python -m pip install -e ./sg5_attendance
python -m unittest discover -s sg5_attendance/tests
$v='sg5_attendance/final-validation'
$p='sg5_attendance/midterm/policies'
$run='app/data/validation-example'
New-Item -ItemType Directory -Path $run -ErrorAction Stop
python -c "from sg5_attendance.mock import ROSTER,scenarios; import json,pathlib; d=pathlib.Path('$run'); (d/'roster.json').write_bytes(json.dumps(ROSTER).encode()); (d/'tracks.jsonl').write_bytes(b''.join(json.dumps(x).encode()+b'\n' for x in scenarios()))"
python -m sg5_attendance.evaluate --tracks $run/tracks.jsonl --roster $run/roster.json --primary $p/primary.json --backup $p/backup.json --session synthetic --scope full --kind Synthetic --manual $v/synthetic-manual.csv --output $run/results
(Get-Content $v/synthetic-manual.csv) -replace '^synthetic,','synthetic-primary,' | Set-Content -Encoding ascii $run/example.csv
python -m sg5_attendance.evaluate --automatic $run/results/primary/automatic.csv --manual $run/example.csv --session synthetic-primary --scope full --kind Synthetic --roster $run/roster.json --output $run/scored
```

The synthetic manual file deliberately tests all four outcomes. Its labels have no classroom meaning. The second command path uses the generated primary session ID to exercise automatic CSV import. Never relabel a real roll call to force a match.

For real replay substitute one ordered SG4 JSON message per line, a JSON roster mapping string IDs to names, policy JSON files, a source session ID, an exact interval and a data description. Omit --manual when labels are unavailable. Both runs use identical hashed bytes, distinct session suffixes and separate run.sqlite files. Compare policies on development sessions first, freeze the choice, then evaluate on separate sessions. Keep all identifiable inputs and outputs private.

For an existing export use --automatic instead of --tracks and supply --manual. Copy [the template](manual-template.csv) and independently record one row per registered ID. Use exact session_id and scope throughout, and Present, Absent or Unresolved. Confirm the capture interval independently when the automatic CSV lacks scope. Missing, duplicated, unknown or mismatched IDs and incomplete lists fail validation. Unresolved rows are excluded and counted. Undefined ratios are JSON null. Optional --evidence takes a JSON object keyed by ID containing retained SG4 or recognition diagnostics for that interval. Causes remain unknown until supported by evidence.

[Summary](summary.json) records configuration, hashes, runtime, confirmation times, evidence and metrics. [Policy rows](policies.csv) and [primary comparison](comparison.csv) accompany the [report](report.md). Each replay folder also contains automatic.csv, evidence.csv and, with labels, comparison.csv. Reset counts measure nonzero streaks that stop growing on accepted frames. Mean CPU-host wall time covers ingest including SQLite, excluding parsing and report writing. Timing and receipt timestamps vary.

## Interpretation and checks

Only observed, confirmed geometry and confirmed roster identities with SG4 vote confidence at least 0.80 qualify. Primary needs 60 consecutive observations spanning at least 3000 ms with gaps at most 1000 ms. Backup needs 15 over 3000 ms with gaps at most 2000 ms. This confirms initial presence only. It cannot measure full lecture participation. A gap breaks continuity. Confirmed attendance survives temporary absence and reentry, with one row per student across tracks.

The 13 controls per policy in tests/test_final.py cover sustained reports, brief appearances, weak, unknown and unlisted observations, frame loss, excessive gaps, track changes, retransmission, five-minute reentry, slow input and incorrect or cached identity. Only backup confirms the 20-frame slow case. Sustained wrong IDs can confirm the wrong student. Repeated cached reports look identical to fresh confirmations in this contract. The test simulates that observable input and cannot establish recognition freshness.

Windows 11, Python 3.12.10. [SG5](sg5.log) passed 38 tests including native IPC. Two sandbox reruns timed out waiting for SG4. Unchanged outside-sandbox reruns passed. [Application](app.log) passed 46 tests including HTTP origin rejection, save, finalize and reviewed export. An initial missing portrait fixture, missing local models, stale editable imports and Windows test database cleanup were resolved locally. The native executable was an existing local build predating #61. Rebuild before qualifying current SG4. No Python 3.11 or physical Jetson run.

With the [Studio prerequisites](../../app/README.md), matching editable packages, models, native tracker and a local test portrait for the duplicate check, run

```powershell
python -m unittest discover -s app/tests
Push-Location app/frontend
npm ci
npm run build
Pop-Location
python -m app.server --open-browser
```

The Vite build passed. Browser inspection showed four pending synthetic rows with insufficient-evidence and multiple-track flags. A separate local YuNet worker smoke test repeated one enrolled test image over 70 frames. All 70 had a detection, quality acceptance, known recognition and observed track. One student reached Present. This checks wiring only. The standard integration fixture and SCRFD setup were unavailable. No classroom accuracy, Jetson result or teacher approval is claimed.

## Teacher walkthrough

1. End the local session. Review the latest session before starting another. Stopped and interrupted sessions stay labeled incomplete. An automatic Absent means insufficient qualifying evidence. It cannot establish physical absence.
2. In Attendance review enter a reviewer ID. Search by ID or name, filter pending or flagged rows and expand each for times, counts, confidence, streaks and track changes. Check independent records. Leave uncertain rows pending.
3. Select Present or Absent, add a reason for corrections and an optional comment, then save. Both directions are supported. Refresh on stale revisions. All rows require explicit review, including incomplete sessions.
4. Only after reconciliation, confirm Finalize review. This locks the review permanently in the UI. Export reviewed attendance includes both decisions, reviewer and finalizer metadata. Existing automatic export remains available separately.

GET and POST /api/review use the current session. GET /api/reviewed.csv?session=ID requires a locked review. The append-only app/data/reviews.sqlite journal is keyed by unique session ID. Keep it with the session files and never reuse IDs. No migration is needed. Reviewer IDs are self-declared. Local file access can change the journal. Keep the server on loopback and restrict device access. Finalization is a proposed local workflow and requires institutional approval for official use.

Codex generated the new implementation, tests and documentation using existing project interfaces, Python standard library, React and Vite. Existing open-source dependencies retain their licenses. No new external runtime package or private fixture is included.
