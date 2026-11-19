# SG-1 Face Detection — Midterm Evaluation

**Course:** CS-477 Computer Vision · **Group:** 1 (G1-A1) · **Subgroup:** SG-1

| Name | Registration No. |
|---|---|
| Armeen Ahmad | 461190 |
| Qanta Bashir | 472616 |

---

## 1. What SG-1 does

SG-1 is the **first step** of the Automatic Attendance System.

- **Input:** a frame from the classroom camera (or a video or image).
- **Output:** a box `[x, y, w, h]` and a confidence score for every face, plus the original frame for SG-2.

All later subgroups (quality, recognition, tracking, attendance) use these boxes, so SG-1 must find faces reliably and quickly.

---

## 2. Algorithms

| | Detector | Why we chose it |
|---|---|---|
| **Primary** | **SCRFD-2.5G** (InsightFace) | Built for small, far-away and side-turned faces. On the real class video it found about 34 faces per frame with clean boxes, at about 13 FPS on a laptop CPU. |
| **Backup** | **YuNet** (OpenCV Zoo) | Lighter and faster (about 18 FPS on the class video), but it adds wrong and duplicate boxes. Used if SCRFD is too slow on the Jetson. |

**Reason:** in a classroom, many faces are small (back rows), turned sideways or partly hidden. A wrong box becomes a fake person for the later subgroups, so we chose the detector with cleaner boxes (SCRFD) and kept the faster one (YuNet) as backup.

---

## 3. Week-5 improvements

1. **Settings comparison tool** — `tools/compare_configs.py` runs 5 detector settings on the same images and records faces found, confidence, time and FPS. Results: [latency.md](latency.md), section 3.
2. **Clearer annotated output** — in `cli.py`, the text header is now drawn on a dark strip above the image, so it never covers a face.
3. **Video fix** — saved annotated videos now use the correct frame size (they were broken before).

Changes 2 and 3 only affect the picture people look at. The boxes sent to SG-2 are unchanged.

---

## 4. Test results

Both detectors were tested on two videos with `tools/test_source.py`. **All hand-off checks passed on every frame.**

### a) Class video (CR #28) — main test

848 × 478 CCTV video, 1475 frames, about 40 students.

| | SCRFD (primary) | YuNet (backup) |
|---|---|---|
| Speed (FPS) | 12.8 | 18.3 |
| Faces per frame (average / max) | 33.8 / 41 | 38.1 / 50 |

**Finding:** YuNet finds more boxes, but some are wrong (back of the teacher's head, a desk edge, duplicate boxes on one student). SCRFD's boxes were on real faces. This supports SCRFD as the primary detector.

### b) Public classroom clip (Pexels) — extra test

[People Studying Together](https://www.pexels.com/video/people-studying-together-6209575/) by cottonbro studio, 4K, 457 frames, 5–6 people.

| | SCRFD | YuNet |
|---|---|---|
| Speed (FPS) | 2.0 | 3.9 |
| Faces per frame (average) | 4.6 | 4.6 |

**Finding:** an easy scene with large faces, so both find the same faces. 4K is much slower than the real class camera.

More detail: [latency.md](latency.md) · Result images (Pexels clip only): [results/](results/README.md) · Demo video: [demo_link.md](demo_link.md)

---

## 5. How to run

See [code/README.md](code/README.md).

---

## 6. AI tools and open-source disclosure

**AI tools** — used for coding help only:
- **Claude :** coding help during SG-1 development (explaining errors, suggesting code). It also helped update `compare_configs.py`, move our week-5 changes to the new repository layout, and draft this README and `latency.md`.
- All AI-assisted code was reviewed and tested by us before committing.

**Open-source models and code:**
- SCRFD-2.5G model from [InsightFace](https://github.com/deepinsight/insightface) (non-commercial research license)
- YuNet model from [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (MIT license)
- Libraries: OpenCV, ONNX Runtime, NumPy, pyzmq, jsonschema

**Test video:** [People Studying Together](https://www.pexels.com/video/people-studying-together-6209575/) by cottonbro studio (free Pexels license).
