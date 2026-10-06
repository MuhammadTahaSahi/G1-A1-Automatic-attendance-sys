# Face dataset audit — 2026-10-04

**Dependable classroom recognition is still not ready for deployment.** Detection improves
with the new selectable YuNet 960 profile, but tiny/occluded faces and recognition
misses remain. The app's fast 640 default, SCRFD weights, quality gates, SG3
threshold/margin, SG4 identity rules and SG5 attendance policy are preserved.

## Scored detection

Downloaded the full WIDER validation ZIP (362,752,168 bytes) and annotations from
[CUHK-CSE](https://huggingface.co/datasets/CUHK-CSE/wider_face). A frozen seed
selects 4 development and 8 held-out images from each of 61 event categories:
244 development images (2,389 valid face boxes) and 488 held-out images (3,719
valid face boxes). Source pixels are capped to a 1920×1080 camera budget without
upscaling; boxes are mapped with the exact resize ratio.

Confidence-ranked one-to-one matching uses IoU ≥.5. Invalid faces absorb matching
otherwise-unmatched predictions and are excluded from recall. Missed faces remain
in the denominator. This is **local subset evaluation, not official WIDER
easy/medium/hard AP** or a camera-specific classroom accuracy claim.

| Held-out profile | Precision | Recall, all valid faces | Recall, <32px square-root box area | Recall, native width AND height ≥32px | Local AP@.5 |
|---|---:|---:|---:|---:|---:|
| YuNet 640 (fast default) | 86.3% | 50.0% | 28.8% | 86.7% | 49.1% |
| YuNet 960 (new classroom option) | 87.4% | 60.1% | 43.4% | 88.8% | 59.3% |
| SCRFD-2.5G (retained) | 96.0% | 63.8% | 47.8% | 91.5% | 63.4% |

The 960 choice was made using development results: small-face recall was 29.1%
at 640, 44.7% at 960 and 47.1% at 1280. The extra 1280 pass offered a modest
gain for additional CPU cost. Paired held-out **image-cluster** bootstrap (2,000
resamples) puts the 960-minus-640 small-face recall gain at +11.3 to +18.6
percentage points (95% interval). Width/height ≥32 recall gain: +0.9 to +3.3
points. No frame reached the 256-detection cap. Large and occluded-face buckets
are retained in the JSON; heavy-occlusion recall is only 22.1% for YuNet 960.

Source: [development report](output/wider_dev/report.json),
[held-out report](output/wider_heldout/report.json),
[fixed split](output/wider_heldout/split.json),
[bootstrap](output/wider_heldout/paired_bootstrap.json).

## Real-photo recognition

Downloaded **raw LFW** (`lfw.tgz`, 180,566,744 bytes), validated against the SHA-256
in the [official scikit-learn loader](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py).
The pipeline uses its own real YuNet detection, SG2 quality/landmarks/ArcFace
alignment, MobileFaceNet and SG3 centroid matching. LFW names identify the central
face in the supplied crop; ambiguous/no central detections fail explicitly.

The 1,100-photo protocol contains 100 known people with 3 enrollment candidates
and 5 disjoint probes each, plus 300 other people with one unknown probe each.
Calibration and held-out subsets have **disjoint subjects**, separate galleries,
50 intended known people, 250 known probes and 150 unknown-person probes each.
Exact duplicate bytes are checked. Detection/quality/enrollment failures remain
in end-to-end denominators. This is **not official LFW pair verification**.

| Held-out enrollment | Enrolled people / intended | Accepted known probes | Correct known probes / 250 | Wrong known identity | Unknown false accepts / 150 |
|---|---:|---:|---:|---:|---:|
| First 1 requested photo | 41 / 50 | 213 | 55 (22.0%) | 0 | 0 |
| First 3 requested photos | 49 / 50 | 213 | 130 (52.0%) | 0 | 0 |

The .65 cosine threshold and .08 inter-student margin were unchanged. Conditional
recognition recall after quality gates was 61.0% with three references; 120/250
intended known probes still failed end-to-end. Quality reasons among held-out
known/unknown probes included blur (43), pitch (11), uncertain pose (3), yaw (2).
Zero observed false accepts among 150 independent unknown people does **not**
establish a deployment false-accept rate: its one-sided 95% upper bound is 1.98%
for this local end-to-end protocol. Portrait-style LFW does not substitute for
classroom camera data, back-row resolution, occlusion or demographic validation.
Overlap between LFW identities and the pretrained model's training identities
has not been audited, so this local test does not establish unseen-person
generalization either.

A calibration-only candidate that matched enrollment views as well as the
centroid raised known recall from 55.6% to 56.4% (2 probes) at unchanged thresholds.
That marginal gain did not justify changing production SG3 or enlarging its
false-match surface. It is saved as an experiment, not enabled in the app.

Source: [recognition report](output/lfw/report.json),
[subject/image roles](output/lfw/split.json),
[template experiment](output/lfw/template_calibration.json).

## Kaggle, integration and UI

The downloaded [Face Recognition Attendance](https://www.kaggle.com/datasets/msriram10/face-recognition-attendance)
archive contains 450 drawn avatars across 30 synthetic labels and simulated
attendance logs. Those logs/confidences are not input evidence. All 450 images
ran through all five real stages with both YuNet profiles using a separate LFW
gallery: 900 pipeline frames, 320 detections/261 quality-accepted faces per run,
**zero real-person matches and zero Present marks**. This is an unknown/interface
control, not human face-recognition accuracy. Other examined Kaggle attendance
archives contain Python/model/pickle files rather than auditable image labels;
their code/pickles are not executed or deserialized.

Eight video cases passed **820 frames through SG1..SG5**, including positive demo,
new gallery, short exposure, empty video, unknown street and the new 960 option.
Same warmed 1080p street frames: median detector time 13.0 ms (YuNet 640),
27.3 ms (YuNet 960), 150.5 ms (SCRFD). Counts increased from 9/8/7 to 13/13/11
at 960; street footage lacks box labels, so these counts do not prove recall.

The isolated UI at `127.0.0.1:8766` was exercised via the in-app browser: select
960, start real demo, see all five stage totals, correct named box and one Present
mark after sufficient evidence. Actual detector provenance displays 960 px.
No app console warnings/errors; build passed. **36 app + 18 benchmark tests
passed**, including real import of three copied photos yielding exactly one
gallery sample and two `duplicate_photo` rejections. The app now advises distinct
frontal/side references and reports students with fewer than three accepted photos.

Source: [avatar report](output/kaggle_avatars/report.json),
[video integration report](../integration/output/detector_selection/793d757b69234b79917fcb1d9bd10aa6/report.json).
Browser screenshots are outside the source tree in the task's visualization folder.
The temporary UI server and testing/browser tabs were closed after verification.
No webcam or Jetson inference was tested in this audit. Benchmark databases are
isolated; the student's active gallery is opened read-only by regression checks.

## Roboflow classroom detection

Account owner completed Google sign-in and explicitly approved Roboflow terms.
The selected source is Dataset Siswa SMK,
[Face recognition in classroom v10](https://universe.roboflow.com/dataset-siswa-smk/face-recognition-in-classroom/dataset/10)
(CC BY 4.0, 40 annotated subject classes; COCO also contains an unused parent
category). The browser export stalled, so the official Roboflow dataset API
downloaded the COCO ZIP using the account's existing access. No new API key was
created; the temporary credential file was deleted and no key/signed URL is
retained in this project. The verified ZIP is 34,671,251 bytes; its SHA-256 and
public source attribution are in [source metadata](data/roboflow_classroom_source.json).
It was extracted with path/link/size checks. The original author notices remain.

The exported test split has 15 images / 563 face boxes; validation has 30 images /
1,074 boxes. Sample labels were visually checked to enclose faces. One source
image is shared between test and validation, and six validation source images
also occur in training. Both declared splits are reported,
and a separate test run excludes source-name or exact-byte overlaps with any
other split, leaving **14 images / 527 labeled faces**. The detector settings
were frozen from the WIDER development selection; none were fitted to these
classroom scores. Categories are used only as face boxes, never app identities.

| Test excluding shared sources | Precision | Recall | Small-face recall (<32px square-root area) | Local AP@.5 |
|---|---:|---:|---:|---:|
| YuNet 640 | 77.2% | 78.6% | 70.1% | 72.0% |
| YuNet 960 | 80.3% | 84.3% | 71.8% | 81.9% |
| SCRFD-2.5G | 91.8% | 95.8% | 93.3% | 91.8% |

On the full declared test split, recall is 79.0% / 84.9% / 96.1% respectively;
on validation it is 82.7% / 88.9% / 96.5%. These are detection scores at IoU .5,
not recognition or face-tracking accuracy. The public scenes reuse the same
classroom, camera and subjects, with potentially adjacent captured frames;
they do not establish generalization to a different classroom. Unlabeled faces
and annotation boundary differences can count as false positives. COCO provides
no WIDER pose/occlusion attributes, so those buckets are omitted.

These classroom pixels are native 1280×720, not synthetically enlarged to 1080p.
Only 185 of the 527 test face boxes are at least 32px in both dimensions. SG2's
minimum native face size remains 32px; more detections alone cannot guarantee
usable recognition input. Camera placement, field of view and real 1080p face
sizes need testing. Measured CPU detector medians on this set were approximately
19ms / 44ms / 66ms; total pipeline FPS also includes all accepted face embeddings.
No frame reached the 256-face cap.

Source: [test excluding shared sources](output/classroom_v10_test_clean/report.json),
[declared test](output/classroom_v10_test/report.json),
[validation](output/classroom_v10_valid/report.json).
Source metadata and licensing distinctions are in [data notices](data/NOTICE.md);
datasets are not uniformly CC0 or anonymous exports. Earlier SG4 motion tests
and their limits remain in [the tracking audit](RESULTS.md#tracking-results).
The current [machine-readable summary](output/face_audit_summary.json) links the
six face benchmark reports and records operational checks separately from
deployment readiness.
