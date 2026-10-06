# SG-1 webcam and classroom tests — 4 October 2026

SG-1 successfully ran against the connected room webcam and a downloaded classroom clip. The actual detector CLI published to a separate validating ZeroMQ PUSH/PULL consumer. All three runs passed the interface, frame-lifetime, and sequence checks, and produced playable annotated recordings.

## Measured results

| Input | Shared frame size | Frames received | Frames with boxes | Boxes per frame | Processing FPS | Mean inference | Mean capture/read → local publish | p95 capture/read → local publish |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Room webcam, camera 0 | 640×360 | 300 | 300 | 1 | 26.72 | 21.73 ms | 34.48 ms | 58.52 ms |
| Original classroom clip | 4096×2160 | 457 | 457 | 2–6, mean 4.64 | 3.55 | 92.08 ms | 189.14 ms | 274.97 ms |
| Smaller classroom copy | 640×338 | 457 | 457 | 2–6, mean 4.57 | 39.87 | 16.63 ms | 22.29 ms | 25.33 ms |

Environment: Windows, Python 3.11, OpenCV 4.12.0, NumPy 2.2.6, pyzmq 27.1.0, OpenCV CPU DNN backend. All runs used the pinned pretrained YuNet model, confidence threshold 0.6, NMS threshold 0.3, maximum inference width 1280, and no tiling. The original 4K frames remained unchanged in shared snapshots even though detector inference used a resized image internally.

Processing FPS covers the producer's processing loop, including annotated video encoding, while the validating consumer ran alongside it. File tests were unpaced; the classroom source plays at 25 FPS. The 39.87 FPS measurement is offline processing throughput, not a measurement from a classroom webcam. Latency stops at the local ZeroMQ send/log return, includes the first inference, and excludes downstream quality/recognition processing, initial source opening, and camera hardware buffering. The webcam recording uses its reported nominal 30 FPS; measured processing throughput was 26.72 FPS.

The room webcam produced one face box in every tested frame, with detector scores from 0.927 to 0.944. These are detector scores, not student identity confidence or an accuracy percentage. Webcam recording and sampled images were saved locally under this module.

The first classroom frame visibly contained six faces and both resolutions produced six corresponding boxes, including the blurred foreground faces. People move, become occluded, and leave parts of the image during the clip. Counts ranged from two to six. Across the two classroom runs, 349 frames had equal box counts, 67 had fewer boxes in the smaller copy, and 41 had more. Independent labels are needed to determine which differences are misses or false positives; count agreement does not establish localization accuracy.

## Handoff validation

The consumer checked every frame for:

- Valid SG-1 schema, ordered frame IDs, and increasing timestamps.
- Unique snapshot paths and readable, unexpired `uint8 BGR` images.
- Image dimensions matching metadata and boxes inside original coordinates.
- Equal publisher and consumer frame counts.
- Removal of expired live snapshots after shutdown.
- For both video runs, exact pixel equality against an independent decode of the corresponding input file.

The smaller video was created using an area resize and MP4V encoding. Its pixel comparison uses that prepared video as the input reference. Transformation metadata is saved separately. No SG-2 quality/alignment or SG-3 identity inference was performed; this consumer exercises the SG-2 input contract.

## Classroom source

Source: [People Studying Together](https://www.pexels.com/video/people-studying-together-6209575/) by cottonbro studio, downloaded under the [Pexels license](https://www.pexels.com/license/). It is public classroom stock footage, not a labeled attendance dataset or an example of a densely populated classroom.

The downloaded file contains 457 frames at 25 FPS, lasting 18.28 seconds, with dimensions 4096×2160 and a size of 33,929,248 bytes. SHA256: `ad1b238ae3e11abe1817c2eb95f46d3c103f7155492f67efab323b0c64ed0f0c`. The downloader verifies this checksum and records source/author/license metadata in `output/classroom_tests/source.json`.

## Saved evidence

All paths below are relative to `modules/sg1_face_detection`.

| Folder/file | Contents |
|---|---|
| `output/live_tests/webcam/` | 300-frame room webcam recording, sampled images, detections, profile, summary |
| `output/classroom_tests/pexels_6209575_classroom.mp4` | Downloaded original classroom clip |
| `output/classroom_tests/baseline/` | Full-resolution annotated recording, sampled images, detections, profile, summary |
| `output/classroom_tests/classroom_640.mp4` | Smaller test copy, approximately 3.7 MiB |
| `output/classroom_tests/classroom_640.transform.json` | Source/output hashes, dimensions, encoding, and frame count |
| `output/classroom_tests/webcam_resolution/` | Smaller annotated recording, sampled images, detections, profile, summary |

Live `.npy` snapshots intentionally expired after testing; annotated recordings and detection logs remain. All development/test additions belong to SG-1.

## Repeat the tests

From `H:\CV_Project`:

```powershell
.\.venv\Scripts\python.exe modules\sg1_face_detection\tools\test_source.py --camera 0 --max-frames 300 --output-dir modules\sg1_face_detection\output\live_tests\webcam
.\.venv\Scripts\python.exe modules\sg1_face_detection\tools\download_classroom_sample.py
.\.venv\Scripts\python.exe modules\sg1_face_detection\tools\test_source.py --source modules\sg1_face_detection\output\classroom_tests\pexels_6209575_classroom.mp4 --max-frames 0 --output-dir modules\sg1_face_detection\output\classroom_tests\baseline
.\.venv\Scripts\python.exe modules\sg1_face_detection\tools\prepare_test_video.py --source modules\sg1_face_detection\output\classroom_tests\pexels_6209575_classroom.mp4 --output modules\sg1_face_detection\output\classroom_tests\classroom_640.mp4 --width 640
.\.venv\Scripts\python.exe modules\sg1_face_detection\tools\test_source.py --source modules\sg1_face_detection\output\classroom_tests\classroom_640.mp4 --max-frames 0 --output-dir modules\sg1_face_detection\output\classroom_tests\webcam_resolution
```

These commands replace their report/recording files. Use a different output directory to preserve previous runs. Add `--show` to the webcam test for a preview; Q/Escape stops capture.

## Remaining validation

The full 4K test is too slow for real-time use on this workstation with lossless frame-file sharing and full-resolution recording. The smaller copy demonstrates substantially faster CPU processing with changed detection results. Classroom mAP, dense/back-row recall, and robustness need independently labeled examples across more scenes. Jetson GPU/TensorRT execution and performance with the remaining modules are still pending target hardware testing.
