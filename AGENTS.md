# Project record maintenance

The user requested a separate, continuously maintained record of the attendance
system's implementation, tools, resources, datasets, tests and concise results.
The canonical document is `PROJECT_RECORD.md` in this workspace root.

- Read its relevant sections before changing a stage, model, configuration,
  interface, dataset, benchmark, testing UI or deployment workflow.
- Update it in the same task after meaningful implementation or testing work.
  Include the date, affected SG1–SG5 stage, actual tools/model/configuration,
  source/version/access conditions, test scope/sample size, concise result,
  failed attempts, resulting fix or rejected alternative, evidence links and
  remaining limitations. Append an update-history entry.
- Preserve point-in-time results and distinguish inspected/downloaded resources
  from executed tests, mocks from real models, operational passes from accuracy,
  repeated frames from unique people, and CPU runs from actual Jetson runs.
  Do not add overlapping milestone test counts together.
- Refer to saved reports/code for evidence. Do not invent measurements, silently
  drop failures, record secrets/biometric data, or claim pending deployment work
  is complete. Use public source URLs instead of signed credential-bearing URLs.
- For documentation-only changes, verify the document and links; do not rerun
  expensive model/hardware benchmarks unless a new issue justifies doing so.

# Test fixture preference — 6 October 2026

- The user rejected the Amina/prepared single-portrait demo. Do not use it again
  for testing, including the equivalent Lena portrait enrollment/video fixture.
- Preserve its historical reports with their original limitations. Use user
  camera/video data or representative labeled datasets for future real-model
  tests. Synthetic geometry controls can still isolate tracker/policy behavior.
