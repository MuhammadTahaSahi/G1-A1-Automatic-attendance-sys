# SG-1 Latency / FPS

**Hardware:** Intel Core i7-1265U laptop (12th Gen), CPU only, 4 threads.

**How it was measured:** `tools/test_source.py --max-frames 0` runs the real SG-1 detector on every frame of a video and checks the hand-off to SG-2. All timings come from SG-1's built-in profiler. The laptop was left idle during each run.

---

## 1. Instructor's class video (CR #28) — main test

| Video detail | Value |
|---|---|
| Source | CR #28 class recording (59 s clip cut from the 1-hour video) |
| Camera | Fixed CCTV, front corner of the room |
| Size | 848 × 478, 25 fps, 1475 frames |
| Students | About 40; back-row faces are only about 9–19 pixels wide |

### Results

| | SCRFD (primary) | YuNet (backup) |
|---|---|---|
| Speed (FPS) | 12.8 | 18.3 |
| Detection time per frame (typical) | 60 ms | 35 ms |
| Total SG-1 time per frame (typical) | 70 ms | 43 ms |
| Faces per frame (average) | 33.8 | 38.1 |
| Faces per frame (maximum) | 41 | 50 |
| Hand-off checks | All passed | All passed |

### What we observed

- **YuNet finds more boxes, but some are wrong.** In frame 267, YuNet drew 50 boxes. Some were on the back of the teacher's head, on a desk edge, and several boxes overlapped on one student. SCRFD drew 41 boxes, and they all appeared to be on real faces.
- **Why this matters:** every wrong box becomes a fake "person" for SG-3 (recognition) and SG-4 (tracking). Clean boxes matter more than a higher count.
- In frame 700, both detectors found 37 faces with very similar boxes.
- Both detectors miss faces that are fully turned away or hidden behind another student.
- The last 50 frames of the clip are blank (where the video was cut), so they have no faces.
- The video shows real students, so it is kept on the laptop and not uploaded to GitHub.

---

## 2. Public classroom clip (Pexels) — extra test

| Video detail | Value |
|---|---|
| Source | [People Studying Together](https://www.pexels.com/video/people-studying-together-6209575/) by cottonbro studio (free Pexels license) |
| Size | 4096 × 2160 (4K), 25 fps, 457 frames |
| People | 5–6 students, large faces close to the camera |

| | SCRFD (primary) | YuNet (backup) |
|---|---|---|
| Speed (FPS) | 2.0 | 3.9 |
| Detection time per frame (typical) | 294 ms | 87 ms |
| Faces per frame (average) | 4.6 | 4.6 |
| Hand-off checks | All passed | All passed |

**What we observed:** this is an easy scene (few, large faces), so both detectors find the same faces. Both are much slower here because 4K frames are about 20 times bigger than the class camera's frames.

---

## 3. Week-5 test: 5 settings on 4 still images

Made with `tools/compare_configs.py`. Each image was timed 10 times. Values are **time per image (ms)** and **faces found**.

| Setting | group | group2 | occluded | side pose |
|---|---|---|---|---|
| SCRFD baseline | 51 ms, 3 faces | 31 ms, 9 faces | 36 ms, 22 faces | 32 ms, 19 faces |
| SCRFD threshold 0.3 | 52 ms, 3 faces | 55 ms, 11 faces | 60 ms, 28 faces | 50 ms, 25 faces |
| SCRFD small-face refine | 76 ms, 3 faces | 155 ms, 9 faces | 191 ms, 23 faces | 579 ms, 20 faces |
| SCRFD input 1280 | 49 ms, 3 faces | 36 ms, 9 faces | 40 ms, 22 faces | 32 ms, 19 faces |
| YuNet | 30 ms, 3 faces | 23 ms, 9 faces | 26 ms, 25 faces | 22 ms, 17 faces |

Full table: [results/week5_images/comparison.csv](results/week5_images/comparison.csv)

---

## 4. Limits

- None of the videos have hand-labelled "true" faces, so we report **face counts, not accuracy**.
- The wrong-box finding comes from looking at sample frames, not from counting every frame.
- Timing stops when SG-1 sends its result; it does not include SG-2's time.

---

## 5. Summary for the other subgroups

- On the **real class camera**, SG-1 (SCRFD) runs at about **13 FPS**, which is about **70 ms per frame**, and finds about **34 faces per frame**.
- SG-1 sends one message per frame with the boxes, confidence scores and the original frame. Each frame stays available for **2 seconds**, so SG-2 must read it within that time.
- The Jetson GPU should be faster; we will measure it in Stage 2.
