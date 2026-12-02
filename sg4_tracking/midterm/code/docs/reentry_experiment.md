# Re-entry memory experiment — 25 October 2026

**Question.** When a student is absent long enough for their track to expire, how quickly does the returning face get its identity back, with [re-entry memory](design.md#re-entry-memory-optional-added-25-october-2026) off versus on? Does memory transfer identities that recognition alone would not?

**Scope.** Controlled synthetic scenes on a Windows CPU. No camera, model, classroom video or Jetson was used. The numbers describe tracker mechanics on simulated embeddings, not classroom recognition accuracy.

## Method

[`tools/reentry_experiment.py`](../tools/reentry_experiment.py) builds a 180 s scene at 10 FPS (1,800 frames) for each seed:

- Six enrolled students in fixed seats with ±1.5 px box jitter. Each leaves twice, for 10–20 s, longer than both profiles' maximum track age (1.5 s legacy, 3 s observation).
- One unenrolled person, always present.
- One unenrolled **look-alike** of S01, with a template at cosine 0.75 to S01. It sits in S01's seat during S01's first absence, from 4 s after S01's track expires until 4 s before S01 returns, so it tests the memory rather than ordinary track continuity.
- SG-3 is modeled as a nearest-template recognizer over random 128-dimensional templates. Each recognized face gets a fresh embedding `unit(template + σ·noise)`, σ uniform 0.5–1.0, and sends it as `appearance`, as the real SG-3 does. It reports the best student when cosine ≥ 0.5, otherwise `UNKNOWN`, with `similarity = cosine`. 10% of faces get SG-2 quality 0.3 and are not recognized.
- **Recognition stride N:** recognition runs on every Nth frame per face, with a random phase. Other frames carry `student_id: null` and no embedding. Stride 1 matches the current pipeline. Strides 3 and 6 represent sparser recognition, as from SG-2 rejections or a Jetson compute budget.

Every seed runs through the replay executable with the legacy (`default.json`) and observation (`observation.json`) profiles, with `reentry_window_ms` 0 versus 60,000. Ground truth is used only for scoring: each output track that is observed in a frame is matched to the true box at IoU ≥ 0.5.

- **Return latency:** time from a student's first frame back to the first frame their correct identity is confirmed.
- **Wrong frames:** observed frames where a confirmed identity differs from the person.
- **Longest wrong run:** the longest consecutive run of wrong frames, compared against SG-5's Present rule of 60 consecutive eligible frames and 3 s.
- **Eligible frames:** correct confirmed frames with confidence ≥ 0.8.

```powershell
python tools\reentry_experiment.py --seeds 10 --strides 1,3,6
```

Seeds 0–9; 120 returns per row (6 students × 2 absences × 10 seeds). Executable SHA-256 `095c21ab…5bf3`, MSYS2 UCRT64 GCC 13.2.0 Release build. Raw results go to the Git-ignored `output/reentry_experiment/results.json`.

## Results

| Stride | Profile | Memory | Return median ms | Return p90 ms | First-visit median ms | Look-alike wrong frames | Longest wrong run | Eligible frames | Core ms/frame |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | legacy | off | 500 | 600 | 500 | 0 | 0 | 89,282 | 0.031 |
| 1 | legacy | on | **200** | **200** | 500 | 0 | 0 | 89,633 | 0.032 |
| 1 | observation | off | 500 | 600 | 500 | 0 | 0 | 89,283 | 0.036 |
| 1 | observation | on | **200** | **200** | 500 | 0 | 0 | 89,634 | 0.037 |
| 3 | legacy | off | 1,600 | 1,900 | 1,600 | 0 | 0 | 87,270 | 0.026 |
| 3 | legacy | on | **300** | **700** | 1,600 | 0 | 0 | 88,735 | 0.026 |
| 3 | observation | off | 1,600 | 1,900 | 1,600 | 0 | 0 | 87,270 | 0.029 |
| 3 | observation | on | **300** | **700** | 1,600 | 0 | 0 | 88,735 | 0.030 |
| 6 | legacy | off | 3,200 | 4,110 | 3,300 | 6 | 6 | 84,138 | 0.022 |
| 6 | legacy | on | **700** | **1,500** | 3,300 | **30** | **30** | 87,156 | 0.023 |
| 6 | observation | off | 3,200 | 4,220 | 3,300 | 6 | 6 | 80,111 | 0.026 |
| 6 | observation | on | **700** | **1,500** | 3,300 | **30** | **30** | 82,995 | 0.030 |

All 120 returns were eventually confirmed in every row. Enrolled students and the unenrolled person never received a wrong identity. First-visit latency is unchanged, as expected: memory affects only returns. Core time stays around 0.02–0.04 ms per frame with eight faces and is within run-to-run noise.

**Findings.**

1. Memory cuts median return latency by 2.5× at stride 1, about 5× at stride 3 and 4.6× at stride 6. The benefit grows as recognition gets sparser, because a fresh track otherwise needs five recognized frames.
2. **Look-alike failure case (seed 8 only).** SG-3 itself recognizes the look-alike as S01 with similarity 0.66–0.72, above SG-4's 0.65 vote threshold, and one embedding also passes the 0.25 appearance gate. Without memory, the tracker wrongly confirms S01 for 6 frames. With memory, the wrong confirmation starts earlier and lasts 30 frames (3.0 s). This is below SG-5's 60-frame requirement in this test, so no false Present follows, but the margin is smaller than with memory off. Memory speeds up whatever recognition reports, including a confident recognition error. It cannot detect an impostor that fools both recognition and appearance.

## Failed attempts and resulting fixes

- **Attempt 1.** Matching ran only during a track's first three detections. In a one-seed smoke run at stride 3, p90 return latency with memory was 1,470 ms: when the first detections carried no recognition, the embedding arrived too late and memory was never consulted. Matching now uses the first three frames that carry a *fresh embedding*. A C++ test covers recognition on every fourth frame.
- **Attempt 2.** On agreement, the whole stored buffer (up to 30 votes) was inherited. In the full run, the look-alike case produced 45 wrong frames in one 45-frame run, because inherited votes swamped later UNKNOWN votes. Inheritance is now capped at `min_identity_votes − 1` supporting votes, which reduced it to 30 frames. Median returns slowed slightly: at stride 3 from 200 to 300 ms, at stride 6 from 500 to 700 ms. A C++ test checks that two fresh UNKNOWN votes still release an inherited identity.

## Decision and limits

Re-entry memory stays **opt-in**; the defaults and existing app sessions are unchanged. It is worth enabling when recognition is sparse. Before using it for attendance, validate it on real recordings with an enrolled gallery separate from the test video, and keep SG-5's duration rule as the guard against short wrong-identity runs.

Limits: synthetic random embeddings and a nearest-template recognizer, not MobileFaceNet scores. Stationary seats; one look-alike construction; 10 seeds. Windows CPU only, so the core times are not Jetson measurements.
