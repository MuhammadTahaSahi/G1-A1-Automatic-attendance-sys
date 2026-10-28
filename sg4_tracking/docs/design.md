# Tracking and identity design

The implementation follows SG-4 in the provided project brief. Detection, face alignment, recognition, enrollment storage, and attendance decisions belong to the other modules.

## Geometry and association

Each track uses an 8-dimensional constant velocity Kalman state: `[cx, cy, width, height, vx, vy, vwidth, vheight]`. Capture timestamps determine the elapsed time. The transition matrix adds velocity to box measurements; continuous white acceleration determines the process covariance. A Joseph-form covariance update improves numerical stability. Geometry measurements receive more uncertainty at low quality.

Assignment rejects incompatible appearance and applies squared Mahalanobis gating (default 18.47 for a four-dimensional measurement). Geometry-only tracks also require minimum IoU. A track may bridge disjoint boxes when high-quality appearance meets `max_recovery_appearance_distance` (default cosine distance 0.25, similarity 0.75); the motion gate and normal appearance gate still apply. This covers occlusion recovery and tentative initialization when capture FPS is low. Valid pairs use a weighted combination of `1-IoU`, normalized cosine distance, and a recognition identity disagreement penalty. Missing or low quality appearance/identity terms are omitted and the remaining weights are renormalized. Embeddings are normalized once per input frame. The Hungarian implementation inserts unmatched dummy columns and gates invalid edges before solving. It maximizes valid match count, then minimizes matching cost. Detection order does not determine track identity.

Tentative tracks need three actual observations to become established. They expire after more than one missed frame by default. Established tracks expire before association if the number of frames or milliseconds since the last observation exceeds its configured maximum. Short occlusions preserve the track; long absences create a fresh track and collect fresh identity evidence. No persistent appearance-based reidentification across expired tracks is implemented.

At capacity, unobserved tracks yield slots to new detections. Eviction prefers tentative tracks, then the oldest last observation, fewer hits and lower track ID. Matched current observations are preserved. Every eviction emits `deleted_track_ids`; replacement tracks gather new identity votes. Configure `max_tracks >= max_detections` across the pipeline: intentionally setting a smaller track limit can still omit excess detections when all slots hold current observations. Both default to 256.

## Identity evidence

Only detections meeting `min_vote_quality` can vote. Known IDs also require `min_vote_similarity`, and contribute `quality * similarity` weight. An explicit UNKNOWN or below-threshold recognition score contributes unknown evidence with weight `quality`; skipped recognition (`null`) contributes no vote. The rolling buffer holds the last 30 eligible recognition observations, not 30 video frames.

A candidate must have at least five supporting observations, support weight at least 3.0, and at least 80% of total buffer weight. Identity confirmation also requires an established geometry track. Confirmed identities remain stable through isolated recognition errors. Falling below the confirmation ratio releases the identity into pending state; four reliable conflicting observations without reliable agreement also revoke and reset its evidence buffer. Conflicting evidence does not immediately force a new known ID. One student ID can belong to only one active track; candidate ties prefer stronger evidence, then the earlier track ID.

These are starting values for testing. Recognition score distributions and the SG-2 quality scale must be measured before tuning. Appearance embeddings are strongly recommended for classroom crossings; motion/IoU alone cannot reliably disambiguate identical overlapping detections.

## Performance and scope

The C++ core runs only on the CPU. Eigen handles fixed-size matrices; there is no GPU model dependency. State and detections are bounded, and voting buffers are bounded. Dense assignment is roughly cubic in track count, so measure realistic class sizes and avoid configuring thousands of faces without profiling.

ZeroMQ input and output high-water marks are 16 messages per peer. The 4 MiB input limit bounds queued embedding messages; this is not a total-process memory ceiling. PUSH/PULL propagates backpressure and the tracker reports a downstream send timeout after two seconds of blocked sending. A supervisor must handle that failure and session restart. PUB/SUB can drop messages and is unsuitable for a completeness guarantee without additional durable delivery logic.

`attendance_tracker benchmark` warms up 100 frames and measures synthetic steady-state core latency. Use `--appearance-dim 512 --crowded 1` to exercise dense candidate comparisons rather than only well-separated geometry. It excludes detection, recognition, JSON, and ZeroMQ. `tools/run_demo.py` measures actual IPC round trip separately. Neither result is a Jetson performance measurement when run on Windows. On Jetson, test core timing and full pipeline timing while SG-1/SG-3 are active, and capture power mode, camera FPS, CPU/memory utilization, and latency percentiles.

The camera tool is an opt-in local tuning aid. Its OpenCV cascade and blur/brightness heuristic are demonstration adapters, not production SG-1/SG-2 implementations. The motion mode follows the background subtraction tuning approach in the project brief. Camera data carries no identity evidence; enrollment must be connected through SG-3.
