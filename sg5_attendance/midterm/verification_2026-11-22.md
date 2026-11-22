# SG5 verification — 22 November 2026

Base: `774709c4335dbe805ea6892530a2b245b05d3f22`. Tests use the committed
production/snapshot code, not the other checkout's unpublished experiments.
No existing implementation or historical submission file was modified.

## Executed checks

| Check | Result | Evidence |
|---|---|---|
| Fresh isolated Python 3.12.10 venv; pinned SG5 packages | Installed successfully; `pip check` clean | [pins](code/requirements_sg5.txt), [check](evidence/2026-11-22/pip-check.txt) |
| Production SG5 suite | 35/35 pass, zero skips | [log](evidence/2026-11-22/production-tests.txt) |
| Preserved midterm SG5 suite | 35/35 pass, zero skips | [log](evidence/2026-11-22/snapshot-tests.txt) |
| New explicit primary/backup controls | 7/7 pass | [log](evidence/2026-11-22/policy-tests.txt) |
| Fresh native Release build / CTest | Build succeeds; 1/1 CTest target passes | [build](evidence/2026-11-22/native-build.txt), [CTest](evidence/2026-11-22/ctest.txt), [provenance](evidence/2026-11-22/native-provenance.json) |
| Documented primary / backup CLI mock commands | Both complete 530 frames; 2 Present | [primary](evidence/2026-11-22/primary-cli.txt), [backup](evidence/2026-11-22/backup-cli.txt) |
| Synthetic benchmark | Five measured 530-frame runs per policy; expected SOLID/WANDERER Present, GHOST/ABSENT unconfirmed | [raw JSON, configuration, hashes](evidence/2026-11-22/benchmark/benchmark.json) |

The two 35-test runs exercise the same implementation in separate locations;
do not add them together as 70 distinct test cases. Native IPC uses a newly built
SG4 executable, 80 synthetic upstream messages and actual local PUSH/PULL sockets.
Both SG5 suites assert 80 processed frames, 76 eligible observations and Present.
PUB/SUB is separately exercised. No real images/biometrics are used.

Initial sandboxed runs passed the 33 non-socket tests in each copy and failed the
two ZeroMQ tests with `Permission denied` on context construction. These attempts
are retained in [production](evidence/2026-11-22/production-tests-sandbox-denied.txt)
and [snapshot](evidence/2026-11-22/snapshot-tests-sandbox-denied.txt) logs. Rerunning
with localhost sockets permitted passed; no code changes were made to obtain it.

Native build used CMake 3.31.6, Ninja, GNU 14.2.0 from MSYS2 UCRT64 and the existing
cached Eigen/json/libzmq/cppzmq source directories specified by the repository's
CMake files. Root and snapshot compiled source files were compared before using
the same executable for both suites. `C:/msys64/ucrt64/bin` was added to PATH for
runtime DLL resolution. The executable is ignored, not committed. Full build
logs retain upstream warnings; missing optional AsciiDoc did not prevent build.

## Measured CPU latency

Windows 11 x64, Intel64 Family 6 Model 141 Stepping 1, 12 logical CPUs;
Python 3.12.10, SQLite 3.49.1. Exact package versions and timer/environment are
in the JSON. Each policy has one separate discarded 530-frame warmup database
and five measured fresh databases: **2,650 measured ingest calls per policy**.

| Policy | Mean ms/call | Median ms/call | p95 ms/call | Ingest calls/s |
|---|---:|---:|---:|---:|
| Primary | 1.3535 | 1.2657 | 2.0013 | 738.80 |
| Backup | 1.5385 | 1.4802 | 2.2733 | 649.99 |

Timed region: `AttendanceEngine.ingest` includes input validation, policy,
checkpoint/evidence updates and SQLite WAL + synchronous FULL commit. Excludes
startup/imports, fixture construction, database initialization/finalization,
export, network transport, and SG1–SG4. p95 uses nearest rank; throughput is
the reciprocal of mean call duration, **not video FPS**. Databases use the host
temporary filesystem. The desktop was not isolated; these are observed host measurements, not controlled comparative
performance claims or a claim that one policy is faster.

The original `latency.md` Mac 0.57 s wall / 0.28 s user-time statement remains
untouched. Its missing detailed method/hardware/raw samples mean it cannot be
directly compared with these per-ingest measurements or converted to camera FPS.

## Not verified

- Full SG1–SG5 video/model tests, classroom attendance accuracy, camera FPS,
  physical-camera operation and Jetson performance were not executed.
- `integration/test_sg5.py` calls `app.demo.prepare()` for the retired portrait
  fixture. It was inspected but not executed, consistent with root `AGENTS.md`.
  Other subgroup/model suites are outside this additive SG5 change; their older
  recorded passes are not presented as new verification.
- The submitted Drive demo's accessibility/content and evaluation presentation
  cannot be established by these tests. No replacement demo was fabricated.
- Project V2 fields could not be read/written without project scopes. Issue
  updates are separate from Project Board verification.
- Backup settings need classroom calibration; teacher review remains pending.
  No email was sent and no PR merge is authorized by this work.

Final diff review found doubled CR characters in the new runner's Windows CSV
exports. Setting `newline=""` corrected the export without changing the engine.
The benchmark was rerun after that fix; the table and tracked raw samples are
from the final run. The earlier run (primary mean/p95 1.4251/2.1919 ms, backup
1.4949/2.1336 ms) is retained locally under ignored
`output/initial-benchmark-csv-newlines/`; it is not combined with final results.
All ten final CSV files were parsed and verified to contain four synthetic
roster rows with exactly SOLID and WANDERER Present.
