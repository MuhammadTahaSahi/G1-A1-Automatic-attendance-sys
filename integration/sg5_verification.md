# SG5 and Attendance Studio verification — 2026-10-04

SG5 is operational as an independent CPU-only module and with SG1–SG4.
Attendance Studio provides a local UI for demo/video/webcam selection, explicit
photo-folder enrollment, session start/stop, stage readouts and SQLite/CSV evidence.

## Automated checks

**35 SG5 tests and 12 application/HTTP tests pass.** Coverage includes temporal
thresholds and elapsed duration; inflated upstream frame counts; pending/lost/
tentative/low-confidence/unlisted identities; fragmented tracks and student
deduplication; gaps and out-of-order frames; exact duplicate idempotency; invalid
contracts/numbers; retired ID reuse; bounded unknown-track history; transactional
rollback; restart/recovery; immutable roster/policy/gallery; exclusive database
writers; spreadsheet formula escaping; Windows status-file sharing races; folder
limits/layout; source validation; HTTP host/origin controls and path traversal.

Two tests exercise actual ZeroMQ ingestion: SG4 native PUSH → SG5 PULL (80
frames, 76 eligible identity observations, Present) and mock PUB → SG5 SUB.
SG5's schema snapshot equals SG4's current output schema. A subprocess confirms
SG5 imports none of NumPy, OpenCV, ONNX Runtime, Torch or upstream Python modules.

Independent mock: 530 frames. SOLID and WANDERER become Present; GHOST and the
unseen roster entry remain Absent. WANDERER has one attendance record, 200
qualifying observations and two track segments, including a five-minute reentry.

## Real five-stage fixtures

The photo-folder importer runs real SCRFD detection, SG2 quality/alignment and
MobileFaceNet embedding enrollment. The demo uses an explicitly labeled public
portrait, not a real student. No detector, identity, tracker or quality stage is
mocked in these four integration runs.

| Case | Frames in every stage | SG3 results | SG5 result |
|---|---:|---|---|
| Sustained demo portrait | 180 | 180 known | Present, 176 qualifying observations |
| Brief appearance | 40 | 40 known | Absent, 36 qualifying observations |
| Empty source | 30 | No faces | Absent, zero evidence |
| User-provided street clip | 60 | 308 unknown, 981 skipped; zero known | Absent, zero qualifying observations |

The four runs total **310 video frames**. SQLite rows, sample contracts, native
tracker/model hashes, final CSVs and stage counts are retained in
`integration/output/sg5_validation/`. Machine-readable results are a local-only artifact at `output/sg5_validation/report.json`, not a file published on GitHub.
The native SG4 binary SHA256 is
`bda26352e070a4886c60d419ce4c9c5b19213cf73f639fa55507b632deff9cca`.
Its implementation is unchanged by this SG5/UI build.

A **10,000-frame** unknown-track soak finished with 51 cached track histories,
zero persisted unknown segments and about 361 KiB traced Python heap growth.
The measured average/p95 ingest time with tracemalloc enabled was 5.10/8.92ms
on this Windows machine. These are instrumented local measurements, not Jetson
benchmarks or a general throughput guarantee. Known attendance evidence remains
on disk; active track history and diagnostic counters remain bounded.

A real two-face group photo was rejected from enrollment, and its source checksum
was unchanged. Failed imports leave the previous active gallery intact.
An additional folder with one valid reference, one empty file and one corrupt
PNG enrolled the valid reference and reported both bad files as rejected.

## Browser verification

In-app browser, `http://127.0.0.1:8765/`, desktop 1505×1045 and mobile 390×844.

| Check | Result |
|---|---|
| Page title, URL and meaningful first screen | Pass |
| No framework error overlay on final build | Pass |
| Console health on final build | Pass; initial missing JSX runtime import was fixed with automatic JSX transform |
| Photo import success and failure feedback | Pass; imported demo, missing folder, ambiguous group photo |
| Start → all five stages → Present | Pass; 180 frames, 176 qualifying observations |
| Stop during processing | Pass; 14-frame run finalized as stopped/Absent with 10 qualifying observations |
| Invalid and valid video sources | Pass; missing path rejected, 40-frame source completed/Absent |
| Export CSV | Pass; browser downloaded one demo attendance row with matching evidence |
| Webcam setup controls | Pass; source selection and camera index; capture not opened |
| Responsive layout | Pass; no page-width overflow; evidence table scrolls inside its region |
| Concept/render comparison | Pass after correcting rail width and table type scale |

The UI run found a real Windows rename/read-sharing race. Atomic status files and
previews now retry temporary permission failures for a bounded interval; a
regression test reproduces the race. A subsequent complete browser demo passed.
The frontend production build passes, and `npm audit` reports zero vulnerabilities
for the installed lockfile. React components split setup, preview, attendance,
polling/actions and shell; polling requests do not overlap and clean up on unmount.

Visual comparison points: true-white page and teal actions; 58px quiet header;
left open setup rail and matching content gutter; single pale preview without
an overlay; five-stage strip; native form controls and evidence table. Required
running/error/final states extend the concept using the same typography/colors.
Concept generated with built-in ImageGen: `app/design/concept.png`; the design
brief/tokens are recorded in `app/design/design.md`. Browser screenshots are
outside the source tree in the task's visualization folder.

## Practical limits

This passes functional prototype checks. It is not validated for dependable
classroom deployment yet. The demo repeats its enrollment portrait, so its match
rate does not estimate real identification accuracy. The brief recording proves
the temporal rule; a physical quick walk in the actual classroom remains untested.
Real roster photos, independent labeled classroom videos, camera placement,
recognition/attendance calibration and Jetson runtime checks are still required.
The earlier classroom clip's face-size/pose/coverage limitations still apply.

SG4 confidence describes vote agreement rather than a probability. SG5 v1 cannot
distinguish a fresh recognition from a cached confirmed identity because that
freshness is not in the SG4 output contract. Evidence explicitly counts confirmed
track observations. Absent means insufficient evidence, not proven physical absence.

SG5 uses no GPU. The local UI currently uses upstream CPU inference plus native
SG4. TensorRT/Jetson optimization remains a separate deployment task; see the
existing SG1 deployment notes. The UI binds to loopback and is a local testing
tool, not a publicly hosted service.

## Run it

Double-click **Start Attendance App.cmd**. For your future database, select a
folder containing `student-ID/*.jpg` or `student-ID/*.png`, press Import photos,
then choose Video or Webcam and Start session. See [app guide](../app/README.md)
and [independent SG5 guide](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/sg5_attendance/README.md).
