# Tracking and identity design

The implementation follows SG-4 in the provided project brief. Detection, face alignment, recognition, enrollment storage, and attendance decisions belong to the other modules.

## Geometry and association

Each track uses an 8-dimensional constant velocity Kalman state: `[cx, cy, width, height, vx, vy, vwidth, vheight]`. Capture timestamps determine the elapsed time. The transition matrix adds velocity to box measurements; continuous white acceleration determines the process covariance. A Joseph-form covariance update improves numerical stability. Geometry measurements receive more uncertainty at low quality.

Assignment rejects incompatible appearance and applies squared Mahalanobis gating (default 18.47 for a four-dimensional measurement). Geometry-only tracks also require minimum IoU. A track may bridge disjoint boxes when high-quality appearance meets `max_recovery_appearance_distance` (default cosine distance 0.25, similarity 0.75); the motion gate and normal appearance gate still apply. This covers occlusion recovery and tentative initialization when capture FPS is low. Valid pairs use a weighted combination of `1-IoU`, normalized cosine distance, and a recognition identity disagreement penalty. Missing or low quality appearance/identity terms are omitted and the remaining weights are renormalized. Embeddings are normalized once per input frame. The Hungarian implementation inserts unmatched dummy columns and gates invalid edges before solving. It maximizes valid match count, then minimizes matching cost. Detection order does not determine track identity.

Tentative tracks need three actual observations to become established. They expire after more than one missed frame by default. Established tracks expire before association if the number of frames or milliseconds since the last observation exceeds its configured maximum. Short occlusions preserve the track; long absences create a fresh track and collect fresh identity evidence. Track IDs are never reused. Optional [re-entry memory](#re-entry-memory-optional-added-25-october-2026) can carry identity evidence to the fresh track; it is not general persistent reidentification.

At capacity, unobserved tracks yield slots to new detections. Eviction prefers tentative tracks, then the oldest last observation, fewer hits and lower track ID. Matched current observations are preserved. Every eviction emits `deleted_track_ids`; replacement tracks gather new identity votes. Configure `max_tracks >= max_detections` across the pipeline: intentionally setting a smaller track limit can still omit excess detections when all slots hold current observations. Both default to 256.

## Identity evidence

Only detections meeting `min_vote_quality` can vote. Known IDs also require `min_vote_similarity`, and contribute `quality * similarity` weight. An explicit UNKNOWN or below-threshold recognition score contributes unknown evidence with weight `quality`; skipped recognition (`null`) contributes no vote. The rolling buffer holds the last 30 eligible recognition observations, not 30 video frames.

A candidate must have at least five supporting observations, support weight at least 3.0, and at least 80% of total buffer weight. Identity confirmation also requires an established geometry track. Confirmed identities remain stable through isolated recognition errors. Falling below the confirmation ratio releases the identity into pending state; four reliable conflicting observations without reliable agreement also revoke and reset its evidence buffer. Conflicting evidence does not immediately force a new known ID. One student ID can belong to only one active track; candidate ties prefer stronger evidence, then the earlier track ID.

These are starting values for testing. Recognition score distributions and the SG-2 quality scale must be measured before tuning. Appearance embeddings are strongly recommended for classroom crossings; motion/IoU alone cannot reliably disambiguate identical overlapping detections.

## Re-entry memory (optional, added 25 October 2026)

Without it, a student who is absent longer than the maximum track age returns on a fresh track with no evidence and must collect five new supporting votes. When recognition runs only on some frames, that takes seconds. Re-entry memory is disabled by default (`reentry_window_ms: 0`); [`config/observation_reentry.json`](../config/observation_reentry.json) enables it on the observation profile.

1. **Retire.** When an established track with an appearance embedding expires or is evicted, its confirmed identity and vote buffer are stored with its appearance template. The observation profile releases identities after 1.5 s without recognition, before the track expires; that release is staleness, not contradiction, so the last confirmed evidence is kept. Revocation, a confidence drop or a reliable disagreeing recognition discards it. Memory holds one record per student, at most `max_reentry_records` (64), each usable for `reentry_window_ms` after the student was last seen.
2. **Match.** An unidentified track is compared with the records on frames where it has a fresh embedding, at most `min_track_hits` (3) times. Pairs require cosine distance ≤ `reentry_appearance_distance` (0.25, similarity 0.75) and a track that started after the record's last observation, so two people seen at the same time can never be the same record. The Hungarian solver assigns records one-to-one. Records whose student is already confirmed on an active track are dropped.
3. **Agree.** Appearance alone never restores an identity. The matched record waits until the new track's own reliable recognitions agree with it; any reliable disagreement discards it. On agreement, at most `min_identity_votes − 1` (4) of the record's supporting votes are prepended to the track's buffer. One fresh agreement can then complete the vote count, but memory can never outweigh later fresh UNKNOWN or low-similarity evidence.

The new track still needs `min_track_hits` observations, the 80% vote ratio and unique ownership before confirmation. It always gets a new `track_id`, and the old ID is still published in `deleted_track_ids`, so SG-5's no-reuse rule and the version-1 wire contract are unchanged. The [controlled experiment](reentry_experiment.md) measures the latency gain and its look-alike failure case.

## Classroom continuity options (11 December 2026)

Two opt-in observation-mode settings came from replaying real CR28 classroom
evidence (real SG1–SG3 output) through the tracker. Both default to off; the
standalone `config/classroom.json` enables them, together with `unknown_vote_weight`
0.1 (UNKNOWN votes weigh less than rival names; 1.0 is the original behaviour).
Re-entry memory is independent and can be combined with them. Neither changes the wire contract or any identity rule.

* **Same-place appearance waiver** (`appearance_veto_overlap`, 0.5 in the
  classroom profile). On 40–80 px faces, MobileFaceNet embeddings of the same
  seated student often differ by cosine distance 0.66–0.97 between adjacent
  frames, so the hard `max_appearance_distance` veto rejected the true match and
  a duplicate track was born on top of a track lost for one frame. The veto is now
  waived when the detection overlaps the track's last real box by at least this
  IoU within `identity_max_idle_ms`, unless the detection is a reliable
  recognition of a different student than the track's confirmed identity. The
  appearance distance still enters the assignment cost, so crossings keep their
  correct pairing (covered by tests). A detection without an embedding was
  already associated on geometry alone; this makes embedding-bearing detections
  no stricter than that at the same spot.
* **Stationary retention** (`max_lost_stationary_ms`, 8000 ms in the classroom
  profile; `stationary_max_motion` 0.5 box heights). An established track whose
  last (up to 16) real observations stayed within half a box height may remain
  `lost` up to this long instead of `max_age_ms`. The frame budget scales by the
  same ratio. A track kept past `max_age_ms` can resume only through the bounded
  last-observation fallback next to its last real box; appearance alone cannot
  move it. Identity votes still expire after `identity_max_idle_ms`, so retention
  preserves the track ID, never attendance evidence: SG-5 receives `observed=false`
  while it is lost, and a returning face must earn its identity again.

Observation gating now measures time since the last real observation at the frame
being associated. It previously used the previous frame's time, which treated a
one-interval move as instantaneous and split tracks when the pipeline skips frames.

Assignment solves each connected component of the gated cost graph separately.
The objective (most valid matches, then least total cost) is a sum over
components, so the optimum is unchanged; the regression suite checks it against
exhaustive search on 400 sparse random matrices. Cheap geometric rejections now
run before the 4×4 Mahalanobis solve in both algorithms. With retention and the
waiver off, the rebuilt tracker produced output identical to the previous build
on 1,500 real classroom frames except one frame where the elapsed-time fix
continued a track instead of creating a duplicate.

## Performance and scope

The C++ core runs only on the CPU. Eigen handles fixed-size matrices; there is no GPU model dependency. State and detections are bounded, and voting buffers are bounded. Dense assignment is roughly cubic in track count, so measure realistic class sizes and avoid configuring thousands of faces without profiling.

ZeroMQ input and output high-water marks are 16 messages per peer. The 4 MiB input limit bounds queued embedding messages; this is not a total-process memory ceiling. PUSH/PULL propagates backpressure and the tracker reports a downstream send timeout after two seconds of blocked sending. A supervisor must handle that failure and session restart. PUB/SUB can drop messages and is unsuitable for a completeness guarantee without additional durable delivery logic.

`attendance_tracker benchmark` warms up 100 frames and measures synthetic steady-state core latency. Use `--appearance-dim 512 --crowded 1` to exercise dense candidate comparisons rather than only well-separated geometry. It excludes detection, recognition, JSON, and ZeroMQ. `tools/run_demo.py` measures actual IPC round trip separately. Neither result is a Jetson performance measurement when run on Windows. On Jetson, test core timing and full pipeline timing while SG-1/SG-3 are active, and capture power mode, camera FPS, CPU/memory utilization, and latency percentiles.

The camera tool is an opt-in local tuning aid. Its OpenCV cascade and blur/brightness heuristic are demonstration adapters, not production SG-1/SG-2 implementations. The motion mode follows the background subtraction tuning approach in the project brief. Camera data carries no identity evidence; enrollment must be connected through SG-3.
