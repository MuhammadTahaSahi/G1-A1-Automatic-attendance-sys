# SG-4 interface, version 1

This document is the proposed team contract. Confirm coordinate format, similarity calibration, and endpoints with SG-2, SG-3, and SG-5 before integration. Machine readable contracts are in `schemas/`.

## SG-3 input

One UTF-8 JSON object per frame, in a single ZeroMQ message (no topic prefix and no multipart envelope). Replay files use one object per line. Send every frame, including `detections: []` when no faces are found.

```json
{
  "schema_version": 1,
  "stream_id": "classroom-camera-01-session-01",
  "frame_id": 0,
  "timestamp_ms": 0,
  "detections": [
    {
      "bbox": {"x": 100, "y": 80, "width": 40, "height": 50},
      "quality": 0.9,
      "student_id": "S001",
      "similarity": 0.95,
      "appearance": [1.0, 0.0, 0.0]
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `bbox` | Original image pixel coordinates; top-left `x,y`, positive `width,height`. Negative top-left values are allowed for partially clipped boxes. Do not send normalized or aligned crop coordinates. |
| `quality` | SG-2 quality in `[0,1]`; greater means more usable. Low quality boxes can still update geometry but cannot vote or update appearance. |
| `student_id` | Enrollment ID string, `"UNKNOWN"` for open-set rejection, or `null` when recognition was not run. `UNKNOWN` is reserved and never an enrolled ID. |
| `similarity` | SG-3 score mapped to `[0,1]`; greater means a better identity match. This tracker does not calibrate recognition distances. Use `0` when recognition was skipped. |
| `appearance` | Optional embedding array. Omit it or use `[]` when unavailable. Nonempty arrays must have a nonzero norm, finite numbers, and a consistent dimension within an active stream. The tracker L2 normalizes embeddings. |
| `frame_id` | Nonnegative, strictly increasing integer. Gaps count against track age. |
| `timestamp_ms` | Nonnegative capture timestamp in milliseconds, strictly increasing within the stream. Relative monotonic capture time is preferred; use video time for file replay. |
| `stream_id` | One camera/session per tracker instance. Restart the executable, or call `Tracker::reset()` when starting a new session. |

Default limits are 256 detections and 256 simultaneous tracks. Runtime configuration can reduce or raise those limits up to 4096. The JSON schema describes the absolute wire limit; the tracker also enforces its configured limit. Individual messages are limited to 4 MiB. Extra fields are rejected to catch incompatible contracts. Duplicate or out-of-order frames are rejected without changing state. IPC logs and skips bad frames; replay fails with the line number.

## SG-5 output

The four required project fields are `track_id`, `student_id`, `confidence`, and `frames_seen`, inside each `tracks` entry. Additional fields support safe attendance decisions.

| Field | Meaning |
|---|---|
| `track_id` | Process-local monotonically increasing ID; can change after a long absence. Uniqueness across launches requires the session/stream ID. Optional re-entry memory never reuses an ID; it only carries identity evidence to the new track ([design](design.md)). |
| `student_id` | Confirmed enrolled identity, otherwise `null`. At most one active track owns a student ID. |
| `confidence` | Fraction of the recent eligible vote weight supporting the confirmed identity, not a calibrated probability. Pending tracks return `0`. |
| `frames_seen` | Number of actual matched detections, including the initial detection. Prediction-only frames never increase it. |
| `state` | `tentative` before enough hits, `confirmed` for an established observed track, or `lost` for an established unobserved track. This is independent of identity confirmation. |
| `identity_state` | `pending` or `confirmed`. Unknown faces stay pending. |
| `observed` | Whether this frame actually contains a detection matched to the track. |
| `bbox` | Filtered box, or predicted box when unobserved. |
| `first_seen_ms`, `last_seen_ms` | Actual observation times; never advance on prediction alone. |
| `missed_frames` | Current frame ID minus last observed frame ID. |
| `deleted_track_ids` | IDs that expired during this frame. |
| `processing_ms` | C++ core update time, excluding JSON parsing, serialization, and IPC. |

SG-5 should accumulate evidence only when `observed == true`, `identity_state == "confirmed"`, and `student_id != null`, with its own confidence and duration thresholds. This module does not declare Present/Absent or write an attendance database. Lost tracks preserve temporal continuity but are not new presence evidence.

## Transport and ownership

Default integration uses PUB/SUB, as proposed in the brief:

```text
SG-3 PUB binds :5555 -> SG-4 SUB connects :5555
SG-4 PUB binds :5556 -> SG-5 SUB connects :5556
```

PUB/SUB can lose startup and backlog messages. Start SG-5 first, then SG-4, then SG-3, and allow subscription warmup. Frame IDs expose gaps; use recording/replay for deterministic verification. These behaviors are described in the [ZeroMQ guide](https://zguide.zeromq.org/docs/chapter5/).

The one-command demo uses PUSH/PULL to queue messages and apply backpressure:

```text
SG-3 PUSH connects :5555 -> SG-4 PULL binds :5555
SG-4 PUSH binds :5556 -> SG-5 PULL connects :5556
```

Use only one SG-4 PULL receiver per stream: PUSH distributes messages across receivers and would split temporal state if several trackers consumed the same stream. PUSH/PULL is not durable delivery; restart recovery and persistent attendance remain integration responsibilities. Localhost is the default. To run on separate machines, explicitly configure reachable endpoints and network policy.

