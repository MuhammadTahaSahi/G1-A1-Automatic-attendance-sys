# SG4 face-tracking stability — 6 October 2026

The user reported changing track IDs while stationary on the live webcam, with
only slight head movement. A new **Observation tracker** is implemented and is
the default for new app sessions. **Legacy tracker** remains selectable. Saved
sessions without a tracker field and standalone SG4 defaults retain legacy
behavior. The version-1 SG3→SG4→SG5 contracts are unchanged.

## Diagnosis and implementation

The saved 283-frame camera session had 279 detections, all rejected by SG2:
278 blur reasons and 185 underexposure reasons (reasons overlap). SG3 supplied
no recognition/appearance evidence. Its original binary hash matches the
preserved pre-covariance benchmark binary; that run had 77 observed track IDs.
Fixed pixel noise was too strict for large face boxes. Replaying those boxes
with today's existing size-scaled legacy configuration already reduces churn.
The saved feed also has large, distant, sometimes duplicate boxes; this task
cannot establish that every box represents the same physical face.

The alternative is our C++ implementation inspired by the last-observation
recovery and re-update ideas in the [OC-SORT paper](https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html)
and [official repository](https://github.com/noahcao/OC_SORT). It is **not a full
OC-SORT/Deep OC-SORT reproduction**, and introduces no extra runtime library or
model. [Source](../modules/sg4_tracking/src/observation.cpp),
[profile](../modules/sg4_tracking/config/observation.json).

- Localization noise scales with face width/height; box-size noise allows head-turn
  jitter. SG2 recognition quality is not treated as detector localization confidence.
- Fresh tracks associate first, then lost established tracks, then lost tentative
  tracks. Assignment remains globally optimal within each pass.
- Bounded overlap/center/scale checks against the last actual box can recover
  a drifted prediction. Reliable incompatible appearance still vetoes matching.
  Without strong appearance, remote center/scale jumps are bounded too.
- On recovery after a missing frame, restore the last observed filter state and
  correct along at most eight interpolated updates. These updates add no hits,
  votes or attendance evidence. Observed direction adds a small association cost.
- Display current measured boxes for observed faces. Predictions remain available
  for lost tracks, which stay `observed=false` and are not drawn as live evidence.
- Profile retention: up to 60 missing processed frames / 3 seconds, with up to
  three tentative misses. Identity votes/confidence still use the existing rules.
  Positive identity evidence expires after 1.5 seconds without a qualifying match;
  geometry alone cannot keep refreshing a student's identity indefinitely.

The previous algorithm branch, original configuration, and a source/binary
snapshot are preserved. Legacy equality was checked on 283 identical messages,
excluding processing time. [Snapshot manifest](../modules/sg4_tracking/comparison/legacy_2026_10_06/manifest.json),
[original sources ZIP](../modules/sg4_tracking/comparison/legacy_2026_10_06/source.zip).

## Recorded webcam geometry: current baseline versus alternative

These replays use stored boxes/timestamps/quality, not a new image/model run.
Appearance/identity information was not available in diagnostic logs; the second
session's small number of original recognitions is therefore omitted explicitly.
Largest-box ID changes are a **proxy**, not ground-truth identity-switch scores.

| Session / scope | Current legacy | Observation |
|---|---:|---:|
| 283 frames: distinct observed track IDs | 8 | 7 |
| Same 283 frames: largest-box ID changes | 10 | 8 |
| Same 283 frames: median display/detection box IoU | 0.886 | 1.000 |
| 522 frames: distinct observed track IDs | 2 | 2 |
| Same 522 frames: largest-box ID changes | 1 | 1 |
| Same 522 frames: median display/detection box IoU | 0.902 | 1.000 |

The historical 77 IDs, today's legacy 8 IDs and the alternative 7 IDs describe
different implementations on the same source; the full 77→7 change must not be
attributed solely to this alternative. IoU=1 means the displayed box follows the
current detector box, not that the detector's box is correct.
[Final comparison and binary fingerprints](H:/CV_Project/integration/output/sg4_2026_10_06/comparison_final/report.json).

## Labeled synthetic association tests

32 stationary-jitter seeds ×240 frames =7,680 input frames per profile, covering
50–450px face widths, changing dimensions/centers, irregular 35–140ms intervals,
brief detection gaps, four quality levels, and periodic appearance extraction
gaps. Good-quality appearance signatures are ideal fixtures, not measured faces.

| Quality / eight seeds each | Legacy observed track IDs / ID changes | Observation IDs / changes |
|---|---:|---:|
| 0.00, geometry only | 8 / 0 | 8 / 0 |
| 0.25, geometry only | 25 / 108 | 8 / 0 |
| 0.75, ideal appearance with gaps | 174 / 775 | 8 / 0 |
| 0.90, ideal appearance with gaps | 190 / 849 | 8 / 0 |
| Total | 397 / 1,732 | 32 / 0 |

Every alternative seed retains one track and no invented student identity. Both
profiles also pass the separate 32 crossing/occlusion/recognition-fault seeds:
7,680 frames, 44,916 scored observations, zero ID changes/wrong confirmations/
missing confirmations after warmup; 556 ambiguous observations excluded. These
are mechanics tests with ideal embeddings, not camera recognition accuracy.

A separate 70-frame control supplies positive identity only in the first ten
frames, then geometry without recognition. Under unchanged SG5 default rules,
legacy eventually marks Present using cached identity; Observation remains
unmarked after its freshness timeout. This demonstrates a conservative policy
difference, not proof that a tracked person physically left. An identity timeout
also does not guarantee that every earlier cached observation was correct.
[Harness](test_tracking_stability.py).

## Existing MOT ground truth, with injected noise and gaps

Same four previously selected held-out windows, labels, random seed and scorer;
no appearance/student identity supplied. Settings were frozen before these runs.
Earlier legacy values are retained in their own dated report. Pedestrian boxes
support motion validation but are not classroom face ground truth.

| Window | Legacy IDF1 → Observation IDF1 | Legacy switches → Observation switches |
|---|---:|---:|
| MOT16-05, frames 1–837 | 75.72% → 72.46% | 143 → 40 |
| MOT16-11, frames 301–600 | 89.66% → 93.89% | 9 → 1 |
| MOT20-03, frames 501–800 | 95.13% → 94.95% | 5 → 4 |
| MOT20-05, frames 1501–1680 | 95.92% → 93.58% | 14 → 21 |

Aggregate switches improve **171→66**, but IDF1 falls on three windows and
MOT20-05 has more switches. The alternative is not universally better for crowded
pedestrian motion; legacy remains useful for comparison. No settings were retuned
on these held-out scores. [Earlier report](H:/CV_Project/benchmarks/output/improved/tracking/report.json),
[alternative report](H:/CV_Project/benchmarks/output/observation_2026_10_06/tracking/report.json).

## Integration, memory and UI

| Check | Result |
|---|---|
| Native C++ suite | 44 cases pass inside one CTest program; eight new selection/jitter/recovery/appearance/freshness/crossing/expiry cases |
| Independent SG4 process/ZeroMQ suite | 6 pass, including 60-frame observation-profile PUSH/PULL with exact box/hit/schema checks |
| SG5 suite | 35 pass, unchanged production policy/schema |
| App suite | 39 pass, including profile validation/snapshot/default and pending-preview coherence |
| Seven real SG1–SG5 video cases | 580 frames pass: both trackers' 180-frame known demo, brief/empty cases, first 60 frames of each available user street clip, and old saved-config compatibility |
| Fixed-population Observation soak | 3,000 frames ×30 tracks ×512-value embeddings; stable IDs/hits/identities, RSS growth after warmup 128KiB, core mean/p95 1.164/1.374ms |
| Same-run dense core benchmark | 60 faces, 512-value embeddings, 100 warmup +200 measured frames: legacy mean/p95 3.782/4.184ms; Observation 3.783/4.133ms. Concurrent Windows testing; excludes models, rendering and transport |
| Production UI build | Vite build passes |
| Rendered UI | Observation → real demo → named Present box → Stop → Legacy → run → Stop; desktop 1280×1000 and mobile 390×844, no horizontal page overflow, zero console warnings/errors after fixes |

Full-pipeline tests use an independently imported public Lena reference and
isolated gallery/attendance databases. No active student gallery is replaced.
Sources: [real pipeline report](H:/CV_Project/integration/output/sg4_2026_10_06/pipeline/1c21e2bd180245b498dc3d6d55848bfa/report.json),
[soak](H:/CV_Project/integration/output/sg4_2026_10_06/observation_soak/report.json),
[core timings](H:/CV_Project/integration/output/sg4_2026_10_06/core_timings.json),
[UI QA](C:/Users/hamza/.codex/visualizations/2026/10/03/01a102fe-0582-7322-bf20-3ef549de8ebf/sg4-ui-qa.json).

UI environment: `http://127.0.0.1:8766`, isolated fixture data. Browser plugin
absent; existing regular Playwright drove installed Chrome in an isolated
headless context. Both profile choices reach the real native tracker and are
frozen in session config/provenance. Current-session startup now returns 204
until a coherent preview exists; stale contexts still cannot receive other
session pixels. First browser check found repeated preview 404s and a favicon
request; these were repaired and the same interaction rerun successfully.
[Desktop evidence](C:/Users/hamza/.codex/visualizations/2026/10/03/01a102fe-0582-7322-bf20-3ef549de8ebf/sg4-observation-desktop.png),
[mobile evidence](C:/Users/hamza/.codex/visualizations/2026/10/03/01a102fe-0582-7322-bf20-3ef549de8ebf/sg4-legacy-mobile.png).

Initial build failed because portable GCC's assembler was missing from PATH;
building with the bundled toolchain directory restored fixed it. Two new test
fixtures initially used the wrong JSON object/schema-validator calls; corrected
fixtures and final suites passed. These were build/test setup failures, not
additional passing test milestones.

## Fresh camera attempt and remaining limits

A bounded 60-frame external-camera run was attempted on index 1, DirectShow,
1920×1080 with the alternative and an isolated demo gallery. **The camera did
not open; zero frames were processed.** This is a failed acquisition attempt,
not a live tracking pass. It made no Present marks.
[Attempt report](H:/CV_Project/integration/output/sg4_2026_10_06/live/report.json).

Reconnect/check the external camera, restart the app, select Observation tracker
and retest stationary posture, slight turns, short occlusion and exit/reentry.
Detector false boxes/dropouts and unusable blur/exposure cannot be resolved by
forcing one ID across arbitrary detections. Fresh physical positive tracking,
labeled crowded classroom faces, genuine known/unknown student enrollment and
Jetson timing remain unverified. Long-expired tracks get new IDs by design;
student identity can reconfirm from new recognition evidence.

## Reproduction

```powershell
.venv\Scripts\ctest.exe --test-dir build --output-on-failure
.venv\Scripts\python.exe -m unittest discover -s modules/sg4_tracking/tests -p "test_*.py" -v
.venv\Scripts\python.exe -m integration.test_tracking_stability --seeds 32
.venv\Scripts\python.exe -m integration.test_tracker_pipeline
.venv\Scripts\python.exe -m benchmarks.tracking --tag observation_recheck --config modules/sg4_tracking/config/observation.json --cases MOT16-05 MOT16-11 MOT20-03 MOT20-05 --scenarios stress
build\attendance_tracker.exe replay --config modules/sg4_tracking/config/observation.json --input frames.jsonl --output tracks.jsonl
```

Use `config/default.json` for legacy. For Linux/Jetson, rebuild the same sources
for that target; Windows binaries/timings are not Jetson deployment evidence.
