# SG-3 and four-module verification — 4 October 2026

The isolated SG-3 baseline is implemented under `modules/sg3_face_recognition`. It owns an ONNX recognizer, persistent labeled enrollment, exact normalized cosine matching, unknown/ambiguity rejection and SG-4 publication. Real execution currently uses ONNX Runtime CPU. No real student database or Jetson engine inference is claimed.

## Automated and independent checks

**28 SG-3 tests passed**, including transaction/idempotence/deletion behavior, multi-reference centroids, model/profile mismatch, cancelled/invalid embeddings, unknown and ambiguous candidates, threshold boundaries, exact metadata forwarding, batch/index mapping, RGB normalization, expiry versus unknown, mock blocking, size/capacity bounds, stream gaps/restarts, C++ integer/UTF-8 constraints, fast vector validation, FPIR/FNIR/calibration, actual ONNX batch equivalence, unchanged graph nodes/parameter tensors, contract snapshot equality, standalone PUB/SUB mock, independent imports and SG-3 PUSH → real C++ SG-4 confirmation.

Regression results: **45 SG-1 tests**, **23 SG-2 tests**, SG-4's **C++ core suite**, and **five SG-4 process tests** passed. SG-1, SG-2 and SG-4 production implementations were not changed for SG-3. Their documentation now links the working integration.

The wheel built successfully and includes its schemas and model notice. An unpacked wheel ran standalone mock output and actual recognition replay using only a model/database and archived input files. It required no running detector/quality/tracker. The separate three-frame standalone replay processed 60 observations: 25 inferred unknowns and 35 quality skips. Reference-selection, CLI enrollment, gallery inspection and deletion also passed; those demo lifecycle checks used a separate database.

## Four separate processes together

The harness starts real SCRFD SG-1, CPU quality/alignment SG-2, real MobileFaceNet SG-3, and the unchanged C++ SG-4 binary. It compares every stream/frame/timestamp, face count, exact fractional box, unchanged quality and source face index. Rejections are forwarded with null identity/zero similarity/no embedding; actual model results carry normalized appearance vectors. C++ parsing and ordered tracking output are verified. All recordings decoded with their expected frame counts.

| Source | Frames | Face observations | SG-2 accepted | SG-3 known | SG-3 unknown | Recognition skipped | Mean SG-3 receive-to-publish |
|---|---:|---:|---:|---:|---:|---:|---:|
| Repeated sample portrait | 45 | 90 | 90 | 90 | 0 | 0 | 80.1 ms |
| First 100 supplied street frames | 100 | 2076 | 344 | 0 | 344 | 1732 | 218.4 ms |
| All retained classroom frames | 257 | 5283 | 10 | 0 | 10 | 5273 | 38.0 ms |

All three final runs used **actual two-second live normalized-file leases**, with **zero SG-3 tensor expiries and zero ordered-frame gaps**. Normalized files were not archived for these integration runs. The reports preserve source hashes, enrollment/model fingerprints, logs, per-stage profiles and review videos. The test harness elapsed times were 6.8 / 44.8 / 101.7 seconds respectively, including startup, recording and cleanup; these are bounded Windows CPU runs, not camera-rate or Jetson benchmarks.

The known gallery contains a single explicit `DEMO-001` sample portrait. The video repeats that portrait at two positions: 90 observations do not mean 90 students or two enrolled identities. SG-4 confirmed `DEMO-001` and permitted only one active track to own that ID. The other repeated-portrait track stayed pending, demonstrating unique identity ownership. The street/classroom people are outside this demo gallery. Their classifier outputs are not independently labeled classroom accuracy measurements.

The classroom gate still rejected 5,273 of 5,283 observations; 5,176 triggered the 32-original-pixel minimum, with overlapping rejection reasons. SG-3 cannot recover pixels or identity evidence from those rejected faces. Camera placement/detail and SG-2 calibration remain material end-to-end constraints.

## Open-set checks and performance

The explicit evaluation manifest contained **two brightness-varied known demo probes and four unenrolled street crops**: both known probes matched and all four unknown probes were rejected. The separate calibration manifest also contained two known and four unknown probes; the conservative 0.65 threshold remained unchanged. Known probes share a portrait with enrollment and street crops include masks. These tiny finite fixtures establish matching mechanics, not generalization or a 100% stranger-rejection guarantee. The report's one-sided 95% Wilson FPIR upper bound is approximately 0.403 under an independent-probe assumption; repeated/correlated images cannot justify that assumption for a production claim. Final classroom validation must use independent known/unknown subjects and images, a frozen gallery and representative camera conditions.

The warm CPU embedding benchmark (two threads, 20 measured iterations after warmup) measured mean batch times of **16.5 / 26.8 / 62.9 / 120.6 ms** for **1 / 2 / 4 / 8 faces**. These exclude file loading, JSON/IPC and the other stages. They do not prove enough throughput for every accepted face at a live classroom frame rate. Pipeline audit logs record actual batch times; TensorRT timing requires the target GPU and synchronized measurements.

The first four-module socket test exposed mismatched PUSH/PULL bind roles; the interface now defines them explicitly and a C++ IPC regression covers them. The first street run lost **six** accepted tensors to lease expiry (338 inferred, six skipped); it failed verification. Dense appearance-vector schema validation was then replaced with bounded numeric/vector checks enforcing the same constraints. The final optimized street run inferred all **344** accepted faces without expired loads. Mean known-demo receive-to-publish dropped from 104.2 to 80.1 ms across these runs; these are observed workstation measurements, not a controlled hardware speedup claim. Overload can still expire future messages, so expiry remains an explicit skipped/error state.

An additional stock-portrait quality probe was rejected by SG-2 with an estimated pitch of 56.2°. A composited alignment fixture was also rejected by baseline pose/blur gates and was not promoted to a passing recognition test. These findings reinforce the need to validate the approximate generic five-point pose model; thresholds were not loosened to hide the rejections.

## Review artifacts

- [Known demo recording](H:/CV_Project/modules/sg3_face_recognition/output/pipeline_known_optimized/pipeline.mp4), [summary](H:/CV_Project/modules/sg3_face_recognition/output/pipeline_known_optimized/summary.json), [SG-3 profile](H:/CV_Project/modules/sg3_face_recognition/output/pipeline_known_optimized/sg3_profile.json).
- [Street recording](H:/CV_Project/modules/sg3_face_recognition/output/pipeline_street_optimized/pipeline.mp4), [summary](H:/CV_Project/modules/sg3_face_recognition/output/pipeline_street_optimized/summary.json), [SG-3 profile](H:/CV_Project/modules/sg3_face_recognition/output/pipeline_street_optimized/sg3_profile.json).
- [Classroom recording](H:/CV_Project/modules/sg3_face_recognition/output/pipeline_classroom/pipeline.mp4), [summary](H:/CV_Project/modules/sg3_face_recognition/output/pipeline_classroom/summary.json), [SG-3 profile](H:/CV_Project/modules/sg3_face_recognition/output/pipeline_classroom/sg3_profile.json).
- [Open-set fixture evaluation](H:/CV_Project/modules/sg3_face_recognition/output/open_set_evaluation.json), [calibration fixture](H:/CV_Project/modules/sg3_face_recognition/output/demo_calibration.json), [warm CPU benchmark](H:/CV_Project/modules/sg3_face_recognition/output/cpu_benchmark.json), [machine-readable verification](H:/CV_Project/modules/sg3_face_recognition/output/verification.json).

Each successful pipeline folder includes `sg1.jsonl`, `sg2.jsonl`, `sg3.jsonl`, `sg3_audit.jsonl`, `sg4.jsonl`, stage profiles, stderr logs and sampled frames. Live artifact paths have expired after consumption; use SG-2's explicitly archived fixtures for replay. Demo input provenance is in `output/samples/sources.json`.

Real enrollment, independent calibration/accuracy checks, improved/calibrated SG-2 pose, target TensorRT runtime execution, sustained queue/memory/thermal tests and deployment model rights remain in the [Jetson checklist](JETSON_DEPLOYMENT_TODO.md) and [fact-checked decisions](decisions.md). SG-5 attendance decisions remain a separate module.
