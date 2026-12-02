# SG-1 → SG-2 interface, version 1

One UTF-8 JSON object per captured frame is sent in one ZeroMQ message. There is no topic prefix or multipart envelope. `faces: []` explicitly represents an observed frame with no detected faces. Mock and real publishers use identical fields; the `detector.name` identifies their origin.

```json
{
  "schema_version": 1,
  "module": "SG1",
  "stream_id": "sg1-camera-01-session-a",
  "frame_id": 0,
  "timestamp_ms": 0,
  "frame": {
    "path": "H:\\shared-frames\\sg1-session\\frame-123456-0.npy",
    "format": "npy",
    "color_space": "BGR",
    "dtype": "uint8",
    "width": 640,
    "height": 480,
    "expires_at_unix_ms": 123456
  },
  "faces": [
    {"bbox": [100, 80, 40, 50], "confidence": 0.95}
  ],
  "detector": {"name": "mock", "model_sha256": null, "score_threshold": null},
  "inference_ms": 0.1
}
```

The example expiry is illustrative; real messages use current Unix milliseconds plus their retention interval. The machine readable schema is `sg1_face_detection/schemas/output.schema.json`.

## Semantics

| Field | Definition |
|---|---|
| `bbox` | `[x,y,width,height]` in original image pixels; top-left coordinates and positive dimensions. Cropped/resized inference is mapped back to the original image before publication. Boxes are clipped to the frame. |
| `confidence` | Pretrained detector's face localization confidence in `[0,1]`; not image quality and not recognition similarity. |
| `frame.path` | Absolute path to an immutable lossless snapshot of this exact captured image. Overlays, resized tensors, and face crops are never written here. |
| `frame.width`, `height` | Original captured dimensions. |
| `frame.format` | NumPy `.npy`, loaded with `allow_pickle=False`; uint8 H×W×3 BGR. |
| `frame.expires_at_unix_ms` | Deadline for loading the frame; `null` means explicitly archived. Expired observations must be discarded even if the file remains temporarily on disk. |
| `frame_id` | Starts at zero and strictly increases for each captured/published frame within a publisher run. Gaps can expose PUB/SUB loss. |
| `timestamp_ms` | Relative capture time for webcams, or declared video presentation time based on frame index/FPS. Strictly increasing within a run. |
| `stream_id` | Camera/session identity. Default includes a unique session UUID. A new run should use a new session ID. |
| `detector` | `mock`, `yunet`, or `scrfd`, exact model hash, and operating threshold. Consumers validating the original closed enum must update their schema for `scrfd`; all frame/face fields and schema version remain unchanged. No enrolled identities are inferred here. |
| `inference_ms` | Detector duration, including resize/tiling/global NMS where configured. Whole capture-to-publish latency is in the profiling report. |

SG-1 outputs only boxes and confidence for each face. It does not add quality, aligned crops, recognition IDs, similarity, or track IDs. SG-2 reads the original frame, evaluates face ROI quality, aligns accepted crops, and defines its own SG-2 → SG-3 contract. SG-3 then produces the different SG-4 input schema. Do not wire SG-1 output directly into SG-4.

The detector applies a face-score threshold and NMS. It does not calculate blur, lighting, or pose quality or reject faces based on those measurements. Severely blurred, small, or occluded faces can still be missed by the pretrained model; those are SG-1 accuracy misses to measure with labels.

## Frame lifetime and quotas

The producer owns snapshot files. Default live storage is the OS temporary directory on Windows and `/dev/shm/attendance_sg1_frames` on Linux. `--frame-dir` overrides it. Each publisher gets its own `sg1-<uuid>` directory and each file includes expiry and frame ID. Writes use a temporary file followed by atomic rename; a published path always refers to a completed snapshot.

Live mode retains snapshots for two seconds and bounds each publisher session to 128 files and 512 MiB by default. It waits for expiry when full, rather than evicting a valid published frame. A frame bigger than the byte quota fails immediately. Consumers should load the snapshot promptly into their own array; the producer may unlink it at expiry. Missing/expired paths are explicit handoff failures, not SG-2 quality or SG-3 recognition failures. The example consumer catches `FrameUnavailable` and discards those observations.

Shutdown allows approximately two seconds (plus a 50 ms scheduling margin) for final live leases to expire, then removes expired files. Longer unexpired leases remain valid, and the next producer launch cleans expired files in owned session directories. Cleanup never recursively deletes directories or removes unrelated files. Unexpired files and archive files are not removed by cleanup. A process crash may leave partial files; inspect those manually rather than assuming they are completed frames.

Offline mode archives frames in this module's `output/frames` by default, with `expires_at_unix_ms: null`. Explicit `--archive-frames` also enables archive mode during publication. Archived snapshots are retained for replay, within the same per-run file and byte caps; reaching those caps reports an error. Increase quotas for a planned dataset size and manage archived recordings deliberately. The quotas are per publisher run, not a global cap on all archived recordings.

## ZeroMQ endpoints and filesystem visibility

| Mode | SG-1 | SG-2 example |
|---|---|---|
| Default | PUB binds `tcp://127.0.0.1:5501` | SUB connects, subscribes to all messages |
| Deterministic handoff demo | PUSH binds an endpoint | PULL connects |

The PUB/SUB startup warmup defaults to one second. PUB/SUB can lose messages under startup or subscriber backlog; the [ZeroMQ guide](https://zguide.zeromq.org/docs/chapter5/) explains these delivery behaviors. PUSH/PULL applies backpressure and is useful for verification, but is not durable delivery. Multiple PULL consumers receive different frames, rather than each receiving the full stream.

Path sharing requires the same filesystem namespace. Processes on one Windows/Jetson host work directly. For different machines, mount a shared directory at an agreed matching path or add a dedicated transport/remapping adapter; binding `tcp://0.0.0.0:5501` does not make local files available remotely. Unix expiry times require reasonably synchronized clocks when paths cross hosts.

SG-2 may use this loader:

```python
from sg1_face_detection.protocol import validate_message
from sg1_face_detection.frames import read_frame, FrameUnavailable

validate_message(message)
image = read_frame(message["frame"], allowed_root=shared_frame_directory)
for face in message["faces"]:
    x, y, width, height = face["bbox"]
    # SG-2 owns ROI rounding/clipping, quality assessment, and alignment.
```

Do not delete files in the consumer or replace a shared snapshot in place. Detection logs can be replayed only while their referenced snapshots remain available; archive mode is the appropriate choice for later offline replay.
