# GitHub branches and source checkout

Repository: [G1-A1-Automatic-attendance-sys](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys).

The complete integrated source lives on `main`. Since 28 October 2026, its five
module directories live directly in the repository root. Each implemented SG
module also has a separate, point-in-time branch containing only that module
plus repository housekeeping, its branch README, and the preserved original
interface instructions. Those 7 October module-branch snapshots retain their
original `modules/` paths and do not update automatically with `main`.

| Branch | Module source | Role |
|---|---|---|
| [`main`](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/main) | Root `sg1_face_detection/` through `sg5_attendance/`, app, integration and benchmark tooling | Integrated development and cross-stage tests |
| [`sg1-face-detection`](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/sg1-face-detection) | `modules/sg1_face_detection/` | Face detection |
| [`sg2-face-quality`](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/sg2-face-quality) | `modules/sg2_face_quality/` | Face quality, alignment and preprocessing |
| [`sg3-face-recognition`](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/sg3-face-recognition) | `modules/sg3_face_recognition/` | Face recognition and enrollment |
| [`sg4-tracking`](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/sg4-tracking) | `modules/sg4_tracking/` and root CMake entry point | Tracking and identity association |
| [SG5 on `main`](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/main/sg5_attendance) | `sg5_attendance/` | Current attendance implementation and documentation; use this by default |

SG6 is reserved for Jetson deployment; there is no implemented SG6 module to
upload. The original repository README is preserved verbatim in
[ORIGINAL_INTERFACE.md](ORIGINAL_INTERFACE.md), and the original Git history is
retained. The implemented contracts and limitations are described in each
module's current documentation and the [project record](../PROJECT_RECORD.md).

## SG5 navigation

Use [current SG5 source](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/main/sg5_attendance) and the
[current SG5 README](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/blob/main/sg5_attendance/README.md)
for implementation, setup and advisory evidence. The repository default is `main`.

The preserved [historical SG5 snapshot](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/sg5-attendance/modules/sg5_attendance)
lives at `modules/sg5_attendance/` on `sg5-attendance`. It is not the current
implementation entry point. Switching GitHub's branch selector while viewing
`sg5_attendance/` can retain that path and produce a 404: open the historical
link above instead. No redirect or duplicate folder is needed.

All 14 original SG5 files are represented on `main`: 11 are identical Git blobs;
the README and two test files differ only by current documentation, relocated
paths and cross-platform binary selection. PR #49 is incorporated on `main`.
The historical branch and its commits remain unchanged.

## Clone the full project or one module

```powershell
git clone https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys.git

# Example: an independent SG4 checkout
git clone --branch sg4-tracking --single-branch https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys.git attendance-sg4
```

Use a separate checkout for each module branch. Switching the integrated live
workspace to a module-only branch removes the other tracked modules from that
checkout until switching back. Cross-stage pipeline tools need the `main`
checkout; standalone mocks and module tests are described in the module README.

The module branches are independent source snapshots derived from the original
repository history. Changes pushed to one branch do not update `main`
automatically. Their paths differ from the current root layout, so review and
port changes into the matching root module rather than restoring the old
`modules/` directory wholesale. For example:

```powershell
git switch main
git fetch origin
git diff main..origin/sg4-tracking -- modules/sg4_tracking
# Port reviewed changes into sg4_tracking/, then run the relevant tests:
git add sg4_tracking
git commit -m "Integrate SG4 module update"
```

## What the upload contains

Source, tests, schemas, configuration, dependency manifests/locks, module/model
notices, public model provenance metadata, and Markdown verification reports are
included. The historical SG4 source ZIP is retained as source evidence.

Virtual environments, portable development tools, node_modules, generated builds,
model weights/engines, downloaded datasets/evaluators, student galleries,
embeddings, attendance databases, photos, videos and generated output remain
local and are ignored. The generated app design concept is a source design
asset. Existing report links to ignored output or datasets refer to local
evidence; those artifacts are not available in a fresh GitHub checkout.

Set up dependencies and download the permitted model weights using each module's
README and download commands. Build SG4 and the frontend before running the
integrated app. Existing `H:\CV_Project` examples describe the original Windows
workspace; adjust them for your checkout. Model/data rights and the pending
Jetson/classroom validation in the project record still apply.
