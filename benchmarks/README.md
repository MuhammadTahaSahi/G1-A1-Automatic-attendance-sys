# Public dataset validation

[Results and deployment decision](RESULTS.md) record the actual runs. Benchmarks live here, outside the five production modules and the user's attendance database. YuNet remains the app default; SCRFD and its original weights remain available.

The face-dataset audit is in [WIDER/LFW/classroom results](FACE_DATASET_RESULTS.md).
It records development and held-out detection/recognition results, including
quality failures, unknown-person tests and CPU costs. Downloaded photos are
research benchmarks; they are not automatically enrolled into the app.

```powershell
.\.venv\Scripts\python.exe benchmarks\fetch_face_benchmarks.py
.\.venv\Scripts\python.exe benchmarks\wider_detection.py --split dev --tag wider_dev
.\.venv\Scripts\python.exe benchmarks\wider_detection.py --split test --tag wider_heldout --profiles yunet_fast yunet_960 scrfd
.\.venv\Scripts\python.exe benchmarks\lfw_recognition.py
.\.venv\Scripts\python.exe benchmarks\kaggle_pipeline.py
.\.venv\Scripts\python.exe -m integration.test_detector_selection
```

LFW uses raw `lfw.tgz` (not externally funneled images), checksum-verified against
the official scikit-learn loader. WIDER archives come from the CUHK-CSE release.
The separate `data/face_sources.json` records their source URLs, bytes and SHA-256.
Only selected JPEGs are read, with no untrusted dataset/notebook code execution.
WIDER uses local IoU=.5 metrics and invalid-box ignores; these **are not official
WIDER easy/medium/hard AP**. LFW uses a local open-set protocol, **not official
6000-pair verification accuracy**. Keep enrollment and probe photos disjoint.

The downloaded classroom v10 **COCO** export can be scored again:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.classroom_coco --root 'H:\CV_Project\benchmarks\data\roboflow_classroom_v10' --all-categories-are-faces --exclude-shared-source-groups --tag classroom_repeat
```

Declare `--category-ids 1 2` instead when only specific categories are faces.
The loader reads `test/_annotations.coco.json` (or `--split valid`), validates
file paths, dimensions and face boxes, and records exact-byte and source-name
groups shared across train/valid/test. `--exclude-shared-source-groups` excludes
those images; the default retains and reports the publisher's full split.
Class names never become app identities. For a new ZIP, use
`python -m benchmarks.extract_dataset_zip ARCHIVE NEW_EMPTY_FOLDER` before scoring.
Roboflow acquisition used its official dataset API after authorized sign-in;
no API key is stored in this project. The public source URL, ZIP size and SHA-256
are in `data/roboflow_classroom_source.json`.
Some Kaggle attendance search results contain only model code/
pickle files or generated avatars. Their descriptions alone are not ground truth.

## Run again

From `H:\CV_Project`, with the existing built tracker and installed modules:

```powershell
.\.venv\Scripts\python.exe -m pip install -r benchmarks\requirements.txt
.\.venv\Scripts\python.exe benchmarks\fetch_public.py
.\.venv\Scripts\python.exe benchmarks\tracking.py --tag my_tracking_run
.\.venv\Scripts\python.exe benchmarks\faces.py --tag my_face_run
.\.venv\Scripts\python.exe benchmarks\external_motion.py --tag my_motion_run
.\.venv\Scripts\python.exe -m unittest discover -s benchmarks\tests -q
```

Use a fresh tag to retain previous reports. `tracking.py --binary benchmarks/bin/attendance_tracker_baseline.exe --tag baseline_comparison` replays the captured original executable. `--scenarios stress` runs just jitter/occlusion experiments. `--cases MOT16-05 MOT20-03` selects sequences. The captured baseline executable is a Windows research artifact; current production source builds through the normal SG4 CMake workflow on Windows/Jetson.

The downloader records original URLs, file sizes and SHA-256 in `data/sources.json`. It downloads about 100 MB of archives/samples, with a 512 MiB per-artifact limit. It never requests credentials, signs SCface agreements or contacts researchers. TrackEval is pinned to commit `12c8791b303e0a0b50f753af204249e622d0281a`, safely extracted with its MIT license; removed NumPy scalar aliases are restored only in the benchmark process. No evaluator formulas are modified.

## What each dataset measures

| Data | Used here | Limits |
|---|---|---|
| [SCface](https://www.scface.org/) | All 32 public full-size example images; one frontal reference, 31 distinct probes. Native crops plus 21 synthetic 1080p canvases stress scale. | ONE subject. No reliable stranger false-acceptance rate or demographic generalization. Canvas composites are artificial; cropped/composited images lack calibrated camera intrinsics. No annotated face boxes, so image-level detection counts are not precision/IoU scores. |
| [Kaggle FER2013](https://www.kaggle.com/datasets/msambare/fer2013) | 490 unique native 48×48 test crops: seeded 70 per expression class, both detectors, real SG2/SG3 inference. | Expression labels, no identity labels or face-box annotations. Cannot measure student identity accuracy. No upscaling to bypass SG2's original-size check. |
| [MOT16](https://motchallenge.net/data/MOT16/) / [MOT20](https://motchallenge.net/data/MOT20/) | Official labels, metadata and public detection files. Six explicitly selected training-sequence windows. | Pedestrian body boxes; neither SG1 detection nor SG3 recognition is assessed. Local training-data experiments, not leaderboard submissions. |
| [KITTI MOTS](https://www.vision.rwth-aachen.de/page/mots) | Full annotations for four sequences; decode class-2 pedestrian RLE masks into tight COCO boxes. [KITTI camera rate](https://www.cvlibs.net/datasets/kitti/setup.php) is 10 Hz. | Geometry-only oracle/perturbed-box experiments with identity and appearance absent; no segmentation model or official MOTS score. |
| [MathWorks File Exchange ball demo](https://www.mathworks.com/matlabcentral/fileexchange/42257-kalman-filter-demo-for-ball-tracking) | Actual 46-frame falling-paper-ball clip; foreground centroid proxy, SG4/SG5 replay. | This is a different example from MathWorks's [rolling green ball](https://www.mathworks.com/help/vision/ug/using-kalman-filter-for-object-tracking.html). No manual ground truth; proxy outputs do not prove hidden-position accuracy. Strong acceleration fragments the constant-velocity tracker. |

MOT `oracle` supplies only marked pedestrian boxes; `stress` adds seeded 2% location/1.5% size noise and staggered eight-frame detection gaps. Ground-truth IDs select the repeatable faults and score outputs, but **never enter SG4 identity or appearance fields**. Input order is shuffled. `public` uses supplied detections with DPM logit cutoff 0 for MOT16 and score cutoff 0.5 for MOT20, without tuning those cutoffs. Scores include detector misses.

[Official TrackEval](https://github.com/JonathonLuiten/TrackEval) applies MOT class/distractor preprocessing and calculates HOTA, MOTA, IDF1, fragmentation and identity switches. Only observed tracks become evaluated detections. Frames are rebased for selected windows; bounding-box coordinates retain MOT's convention. Feed timestamps use each sequence's FPS. Injected-gap prediction reports use past observed IoU matches, report availability separately from conditional center error, and never treat absent predictions as zero error. Development sequences are MOT16-09/MOT20-01; the remaining selected sequences are held out from the change selection. These are local research splits within published training data.

Default SG4 limits remain 256 tracks/detections. Benchmark capacity overflow is reported explicitly; an optional expanded research capacity does not alter the app. No executed MOT case exceeded 218 detections/frame. Geometry-only test outputs have no student identity; SG5 controls must remain unmarked.

## Full licensed SCface recognition evaluation

The full dataset requires an institutional letter and an agreement signed by a full-time staff member, according to the [official access procedure](https://www.scface.org/). Obtain authorized files first. `prepare_scface.py` accepts them without changing `app/data`:

```powershell
.\.venv\Scripts\python.exe benchmarks\prepare_scface.py --root 'H:\LicensedSCface' --enrolled-ids 001 002 003 --output benchmarks\output\licensed_scface_run --detector yunet
.\.venv\Scripts\python.exe -m sg3_recognition enroll --gallery benchmarks\output\licensed_scface_run\gallery.sqlite --manifest benchmarks\output\licensed_scface_run\enrollment.jsonl --image-root benchmarks\output\licensed_scface_run
.\.venv\Scripts\python.exe -m sg3_recognition calibrate --gallery benchmarks\output\licensed_scface_run\gallery.sqlite --manifest benchmarks\output\licensed_scface_run\calibration.jsonl --image-root benchmarks\output\licensed_scface_run --report benchmarks\output\licensed_scface_run\calibration_report.json
.\.venv\Scripts\python.exe -m sg3_recognition evaluate --gallery benchmarks\output\licensed_scface_run\gallery.sqlite --manifest benchmarks\output\licensed_scface_run\test.jsonl --image-root benchmarks\output\licensed_scface_run --report benchmarks\output\licensed_scface_run\test_report.json
```

The IDs above are an example; choose enrolled subjects explicitly and leave other subjects unenrolled to measure open-set rejection. Visible frontal images are enrollment references, cameras 1/2 form calibration and cameras 3/4/5 form held-out probes, all distances preserved. This is a documented local identification protocol, distinct from SCface's published authentication protocol. Rejected intended references abort preparation instead of quietly dropping difficult people. `coverage.json` retains every rejected probe. SG3's evaluator measures accepted probes: end-to-end known failure rate must also include detection/quality failures. Calibrated thresholds require a separate held-out run; commands above use the current conservative threshold unless deliberately configured. One-subject public examples cannot calibrate unknown-person rejection.

## Sources and notices

SCface: Mislav Grgic, Kresimir Delac, Sonja Grgic, *SCface — surveillance cameras face database*, Multimedia Tools and Applications 51(3), 2011. Only the authors' public demonstration images are downloaded; this is not access to the licensed full dataset.

FER archive: Kaggle curator Msambare's FER-2013 listing. `data/fer_metadata.json` records its current stated license, **Database: Open Database, Contents: Database Contents**. The original FER expression challenge and additional expression labels are described by [Microsoft FERPlus](https://github.com/microsoft/FERPlus). FER data are not relabeled as student identities.

MOT16: Milan et al., *MOT16: A Benchmark for Multi-Object Tracking* (2016). MOT20: Dendorfer et al., *MOT20: A benchmark for multi object tracking in crowded scenes* (2020). Data remain local; no raw archives are published by this project.

KITTI MOTS: Voigtlaender et al., *MOTS: Multi-Object Tracking and Segmentation*, CVPR 2019; Geiger et al., *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*, CVPR 2012. Annotations are **CC BY-NC-SA 3.0** on the authors' page; converted annotation boxes retain that license and attribution. Changes: pedestrian-only selection, RLE-to-box conversion and test-fault injection.

MathWorks File Exchange: Bassam Jalgha, *Kalman Filter demo for Ball Tracking* (2013). The downloaded archive retains `license.txt` with its BSD-style notice. Proxy segmentation is our Python adaptation of the author's foreground subtraction/ROI; the supplied MATLAB Kalman estimates are not used as ground truth. TrackEval: Jonathon Luiten and Arne Hoffhues (2020), MIT license retained in `vendor/TrackEval/LICENSE`.
