# SG4: Tracking and identity association

This branch contains only `modules/sg4_tracking/` as implementation code, plus shared
repository documentation and housekeeping. The root CMake entry point is included for standalone SG4 builds.

Read the [module guide](modules/sg4_tracking/README.md) for its dependencies, configuration,
schemas, standalone mocks and tests. Module paths are retained under `modules/`.

The [complete integrated project](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/tree/main) contains all five modules,
Attendance Studio, integration tests and benchmark tools. Use `main` for
cross-stage pipeline scripts that need other modules or the app.

See the [branch and checkout guide](docs/GIT_BRANCHES.md), the shared
[project record](PROJECT_RECORD.md), and the preserved
[original interface instructions](docs/ORIGINAL_INTERFACE.md). Links to other
modules in these documents open their source on `main`; raw test output and
dataset links refer to local evidence excluded from GitHub.

Model weights, student galleries/photos/embeddings, attendance databases,
videos, downloaded datasets, development runtimes and generated builds/output
are excluded. Install dependencies and download permitted models following the
module guide. The recorded classroom accuracy and pending Jetson validation
limitations still apply.

Module branches are separate snapshots. Review and integrate only the owned
module path into `main` when updating the combined project.
