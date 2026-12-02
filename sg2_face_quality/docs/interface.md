# SG-2 → SG-3 contract, version 1

One JSON object per SG-1 input frame. The upstream contract snapshot is `sg2_face_quality/schemas/input.schema.json`; downstream validation is `schemas/output.schema.json`. SG-2 has no runtime import from SG-1.

Each output preserves `stream_id`, `frame_id`, `timestamp_ms`, original `source_frame`, source-order `face_index`, fractional `bbox`, and `detection_confidence`. `roi_bbox` records the integer floor/ceil crop. These identifiers let SG-3 return the correct face observation to later stages without confusing neighboring people. A face index is local to one frame, not a persistent Track ID.

| Output | Meaning |
|---|---|
| `input_status` | `ok` or `frame_unavailable`; unavailable source images are upstream handoff failures |
| `input_gap` | Number of skipped SG-1 frames since the previous observation in this stream |
| `processor` | Explicit real quality versus mock mode and landmark-model provenance |
| `quality` | SG-2's normalized score, independent of SG-1 detector confidence or SG-3 recognition similarity |
| `accepted` | Authoritative gate: SG-3 should run recognition only when true |
| `rejection_reasons` | Blur, size, exposure, pose, landmark/alignment uncertainty, low score, or unavailable source |
| `metrics`, `score_components`, `pose` | Diagnostic measurements; skipped stages may be null |
| `landmarks` | Five points in original frame coordinates: image-left/right eye, nose, image-left/right mouth |
| `alignment` | Original-frame-to-normalized-face 2×3 affine matrix and template residual |
| `aligned_face` | Accepted uint8 RGB HWC `.npy` descriptor; null for rejections |
| `tensor` | Accepted float32 RGB CHW `.npy` descriptor; null for rejections |
| `normalization` | Size, channel order, dtype, mean, std, and mathematical formula for SG-3 |
| `processing_ms` | Receive-side validation/load, quality, landmarks, alignment and artifact-store time; excludes SG-3 |

Accepted faces have no rejection reasons and must have both artifacts. Real accepted faces also require metrics, pose, landmarks and alignment evidence. Rejected faces never carry image/tensor paths. `faces: []` still represents an observed input frame. Missing original frames produce a rejection for each source face with `source_frame_unavailable`, not a fabricated image-quality score.

SG-3 loads accepted tensors with `np.load(path, allow_pickle=False)` before `expires_at_unix_ms`, verifies shape/dtype, and carries `face_index`, bbox and **quality** forward alongside its separately computed ID match and similarity. It defines its own SG-3 → SG-4 message; SG-2 must not be wired directly into the SG-4 recognition-observation contract.

Default SUB input connects to `tcp://127.0.0.1:5501`; PUB output binds `tcp://127.0.0.1:5502`. PUSH/PULL is supported for deterministic tests. PUB/SUB can drop messages; PUSH/PULL can queue them. Neither makes referenced files durable or remotely accessible. Lease timing, allowable roots, atomic writes, quotas, archive replay and cleanup ownership follow the module README. Consumers must not delete or overwrite producer-owned files.

No pixel arrays are serialized in JSON. No enrolled identity, similarity, track ID or attendance decision is included. Mock quality/dummy faces are explicitly marked and intended only for interface development.

The implemented [SG-3 baseline](../../sg3_face_recognition/README.md) now verifies this default 112×112 RGB CHW normalization with real embeddings. Its own schema snapshot, reader and CLI have no SG-2 implementation import. Four-process integration also exercises SG-4's existing C++ wire parser; rejected boxes continue to tracking with null identities.
