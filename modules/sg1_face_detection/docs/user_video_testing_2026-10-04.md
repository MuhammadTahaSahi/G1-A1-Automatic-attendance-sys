# SG-1 tests on the supplied classroom and street videos

**Later update:** [SCRFD detector upgrade and two new videos](detector_upgrade_2026-10-04.md) repairs the two earlier failure probes and documents new measurements and remaining misses. The YuNet results below are retained as historical evidence.

Both complete videos passed the automated frame-sharing and protocol checks. The current YuNet detector does **not receive a classroom deployment sign-off**: visual review found a false face box on the back of a head and a missed small visible face. Both problems remained with the existing tiled mode. The measured Windows CPU throughput was also below the clips' 30 FPS input rate.

## Input and resolution

The originals were read from `C:\Users\hamza\Downloads\ClassTestVideo` without modifying them.

| Scene | Original file | Original dimensions | Duration / frames | Input used for the full detection test |
|---|---|---|---|---|
| Classroom | `15861388_2160_3840_30fps.mp4` | 2160×3840 | 8.57 seconds / 257 | Aspect-preserving 1080×1920 copy |
| Street | `18672144-hd_1080_1920_30fps.mp4` | 1080×1920 | 19.10 seconds / 573 | Original 1080×1920 video |

Both inputs are portrait. The classroom copy represents a portrait 1080p input with the same total pixel count as 1920×1080. These tests do not reproduce the field of view, orientation, or face sizes of a future landscape classroom camera. SG-1's current inference limit applies to width, so portrait and landscape processing timings can differ even at equal source pixel counts.

The classroom copy uses OpenCV area resizing and MP4V encoding; transformation metadata includes hashes and frame counts. All 257 classroom frames and all 573 street frames were tested. The source hashes are recorded in `output/user_video_tests/2026-10-04/sources.json` and the classroom transformation file.

## Full-video baseline results

All runs used the same pretrained YuNet model, OpenCV CPU DNN, threshold 0.6, NMS threshold 0.3, maximum input width 1280, and no tiling. Software: Python 3.11, OpenCV 4.12.0, NumPy 2.2.6, pyzmq 27.1.0 on Windows. Benchmarks ran sequentially.

| Measurement | Classroom | Street |
|---|---:|---:|
| Frames published and received | 257 / 257 | 573 / 573 |
| Frames with at least one box | 257 | 573 |
| Boxes per frame, min–max | 3–61 | 13–52 |
| Mean boxes per frame | 24.40 | 29.99 |
| Total box observations | 6,271 | 17,183 |
| Sustained processing FPS | 4.63 | 4.33 |
| Mean inference | 172.35 ms | 180.28 ms |
| Mean read → local publish/log | 192.53 ms | 200.56 ms |
| p95 read → local publish/log | 222.57 ms | 236.17 ms |

Boxes and observations are not unique people or correctly detected-face counts. A box on hair still contributes to these totals. A nonempty face array does not mean every face in the image was found.

The processing FPS includes the producer's annotated recording, with a validating consumer running alongside it. File processing was unpaced. Latency ends at the local ZeroMQ send/log return; it excludes actual downstream SG-2/SG-3 processing, source opening, and hardware camera buffering. These are CPU measurements on this workstation, not Jetson measurements. Sustaining a 30 FPS feed would require substantially faster processing for these inputs.

## Checks and verdicts

| Check | Classroom | Street |
|---|---|---|
| Entire input decoded and delivered | Pass | Pass |
| Valid SG-1 schema and original dimensions | Pass | Pass |
| Ordered frame IDs and increasing timestamps | Pass | Pass |
| Bounding boxes within source coordinates | Pass | Pass |
| Unique, readable, unexpired snapshots | Pass | Pass |
| Exact pixels match independent video decode | Pass | Pass |
| Publisher/consumer frame counts agree | Pass | Pass |
| Expired snapshot cleanup | Pass | Pass |
| Playable recording with the expected frame count | Pass | Pass |
| Illustrative detection review | False positive found | Small visible-face miss found |
| Keep up with the 30 FPS input on this CPU | No | No |

The test harness's `status: passed` and `handoff_status: passed` refer to its automated checks. `detection_accuracy_status` explicitly says accuracy is not scored without independent labels. The separate visual review reports issues; a passing handoff is not an accuracy pass.

## Visual review and tiled comparison

Five fixed frames were extracted from each source, at the beginning, quarter, midpoint, three-quarter point, and end. Unannotated PNGs, full annotations, and review crops were saved. Baseline and tiled detection ran on exactly the same sample images. Tiling uses 640-pixel original-resolution windows with 20% overlap, plus global NMS.

| Five-frame comparison | Classroom baseline | Classroom tiled | Street baseline | Street tiled |
|---|---:|---:|---:|---:|
| Total sample boxes | 144 | 152 | 170 | 170 |
| Mean inference | 169.50 ms | 459.59 ms | 185.95 ms | 486.97 ms |
| Relative inference cost | 1× | 2.71× | 1× | 2.62× |

Extra boxes do not establish improved recall. Street sample counts were identical, although some coordinates/scores differed. Tiling was not run over the full videos; these timings cover only the five sampled frames per source.

Four hand-selected review regions demonstrate both working and failing cases:

| Case at frame 0 | Expected | Baseline | Tiled |
|---|---|---|---|
| Small visible lecturer face | Face box | Pass, score 0.885 | Pass, score 0.885 |
| Back of a long-haired student's head | No face box | **Fail**, false box, score 0.724 | **Fail**, false box, score 0.730 |
| Nearer visible street face | Face box | Pass, score 0.899 | Pass, score 0.904 |
| Small visible street face in a dark blue top | Face box | **Fail**, no box | **Fail**, no box |

These are illustrative review probes, not a complete annotation dataset or a precision/recall estimate. A probe matches when the predicted box center lies within its manually selected region. The regions locate review cases rather than define accurate ground-truth face boundaries. No classroom mAP or overall accuracy percentage is claimed.

The following crops show source, baseline, and tiled output. Magenta marks the review region; green marks detector output. They are enlarged only for inspection, after inference.

![False detection on the back of a head](../output/user_video_tests/2026-10-04/review_crops/probe_classroom_back_of_head.png)

![Missed small visible street face](../output/user_video_tests/2026-10-04/review_crops/probe_street_small_frontal_face.png)

The classroom recording starts behind students, so many faces are physically hidden. During the pan, more side/front faces become visible and the image becomes blurred in some frames. A stronger detector should improve visible-face detection and reduce false positives; it cannot recover a face hidden behind the back of a head. Future camera placement should expose students' faces at useful pixel sizes.

## Evidence and reproduction

All generated results belong to SG-1 under `output/user_video_tests/2026-10-04/`.

- `classroom/baseline/` and `street/baseline/`: full annotated videos, JSONL, profile, summary, sampled frames.
- `classroom/audit/` and `street/audit/`: fixed source PNGs, baseline/tiled overlays, comparison JSON.
- `review_probes.json`, `review_results.json`, and `review_crops/`: targeted review cases and enlarged evidence.
- `report.json`: combined inputs, automated verdicts, benchmark results, and visual-review status.

From `H:\CV_Project`:

```powershell
.\.venv\Scripts\python.exe modules\sg1_face_detection\tools\prepare_test_video.py --source "C:\Users\hamza\Downloads\ClassTestVideo\15861388_2160_3840_30fps.mp4" --output modules\sg1_face_detection\output\user_video_tests\2026-10-04\15861388_2160_3840_30fps\classroom_1080.mp4 --width 1080
.\.venv\Scripts\python.exe modules\sg1_face_detection\tools\test_source.py --source modules\sg1_face_detection\output\user_video_tests\2026-10-04\15861388_2160_3840_30fps\classroom_1080.mp4 --max-frames 0 --output-dir modules\sg1_face_detection\output\user_video_tests\2026-10-04\classroom\baseline
.\.venv\Scripts\python.exe modules\sg1_face_detection\tools\test_source.py --source "C:\Users\hamza\Downloads\ClassTestVideo\18672144-hd_1080_1920_30fps.mp4" --max-frames 0 --output-dir modules\sg1_face_detection\output\user_video_tests\2026-10-04\street\baseline
.\.venv\Scripts\python.exe modules\sg1_face_detection\tools\audit_video_samples.py --source modules\sg1_face_detection\output\user_video_tests\2026-10-04\15861388_2160_3840_30fps\classroom_1080.mp4 --output-dir modules\sg1_face_detection\output\user_video_tests\2026-10-04\classroom\audit
.\.venv\Scripts\python.exe modules\sg1_face_detection\tools\audit_video_samples.py --source "C:\Users\hamza\Downloads\ClassTestVideo\18672144-hd_1080_1920_30fps.mp4" --output-dir modules\sg1_face_detection\output\user_video_tests\2026-10-04\street\audit
```

Next detector evaluation should preserve this SG-1 interface and use these cases to compare visible small-face coverage, false positives, and latency. Full accuracy acceptance will need independent labels across more classroom scenes. The future classroom database is not required to begin comparing detection algorithms; enrollment identities and face-detection labels serve different purposes.
