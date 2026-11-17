# SG-2 → SG-3 → SG-4 contract

SG-3 owns snapshots of the [SG-2 input](../sg3_recognition/schemas/input.schema.json) and [SG-4 output](../sg3_recognition/schemas/output.schema.json) schemas. Tests compare them with the current producers/consumers. No implementation imports are shared.

The SG-4 wire envelope is exactly `schema_version`, `stream_id`, `frame_id`, `timestamp_ms`, `detections`. Each detection has:

| Field | Meaning |
|---|---|
| `bbox` | Original `x`, `y`, `width`, `height`; fractional values preserved exactly |
| `quality` | SG-2's score, unchanged; independent of detector confidence and recognition similarity |
| `student_id` | Explicit enrolled ID, `UNKNOWN` for a completed rejected match, or null if recognition was skipped |
| `similarity` | Best cosine similarity clamped to [0,1] for existing SG-4 compatibility; zero when skipped/no gallery candidate |
| `appearance` | Optional normalized embedding, supplied only when real inference ran; useful for tracking known and unknown people |

Raw cosine scores range from −1 to 1 and remain in the audit file; negative scores map to zero on the SG-4 wire. No probability/confidence conversion is invented. Configurable positive thresholds therefore keep their original matching meaning. Both below-threshold and ambiguous matches use `UNKNOWN`. Empty enrollment returns `UNKNOWN`, never a forced nearest-ID match.

**Every source detection is forwarded**, including SG-2 rejections. Rejected, unavailable or blocked mock inputs have `student_id: null`, `similarity: 0` and no appearance embedding. This preserves motion observations without turning image-quality/file-handoff failures into false unknown identity votes. SG-4 retains its temporal quality-weighted confirmation logic.

The SG-2 array index/order maps to SG-4 detection order. `face_index`, raw similarity, runner-up margin, source quality rejection reasons, model/gallery provenance and timing are retained in `--audit` JSONL. They are excluded from the strict SG-4 wire format, whose C++ parser rejects extra keys. `quality_score` and `id_match` in the specification are descriptive names; the implemented consumer requires `quality` and `student_id`.

The model profile must match SG-2 size, RGB order, CHW layout, float32 dtype, mean/std and alignment template. SG-3 reads only `tensor.path`, verifies its root/lease/type/range, and copies accepted tensors before inference. No image pixels or large image tensors go into JSON. The 512-value optional appearance vector follows SG-4's existing contract.

Defaults: SUB connects to `5502`; PUB binds to `5555`; one camera stream per chain. Deterministic tests use PULL connecting to SG-2 PUSH and SG-3 PUSH connecting to SG-4 PULL. SG-4 publishes tracks on `5556`. All payloads are single-part JSON ≤4 MiB. IDs/timestamps must be actual JSON integers; stream and student strings are limited to 128 UTF-8 bytes for the C++ consumer. Runtime detection caps default to 256 per frame and must be configured together.

Recognition gallery/model changes require a new session and re-validation; changing camera streams or reusing frame IDs inside a tracker session is rejected. PUB/SUB drops, upstream gaps and artifact expiry are observable but not automatically repaired. These interfaces do not implement liveness or SG-5 Present/Absent decisions.
