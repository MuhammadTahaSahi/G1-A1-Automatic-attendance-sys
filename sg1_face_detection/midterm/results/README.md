# SG-1 midterm test evidence

Small, downscaled copies of SG-1 outputs, kept here as evidence of the tests reported in
[../latency.md](../latency.md). Full-size outputs (videos, all frames, JSONL logs) stay local in
`sg1_face_detection/output/` because the repository ignores media files.

## `classroom_video/` — classroom video test (19 Nov 2026)
Source: Pexels ["People Studying Together"](https://www.pexels.com/video/people-studying-together-6209575/) by cottonbro studio ([Pexels license](https://www.pexels.com/license/)),
4096×2160, 457 frames. Run with `tools/test_source.py --max-frames 0`.

| File | What it shows |
|---|---|
| `frame_0100_scrfd_vs_yunet.jpg`, `frame_0300_scrfd_vs_yunet.jpg` | Same frame, SCRFD (left) vs YuNet (right), boxes + confidence |
| `summary_scrfd.json`, `summary_yunet.json` | Full test summaries: FPS, latency percentiles, faces per frame, handoff checks (all passed) |

## `week5_images/` — week-5 configuration comparison
Run with `tools/compare_configs.py` (1 warm-up + 10 timed runs per image) on 4 test images
(group, group2, occluded crowd, side pose).

| File | What it shows |
|---|---|
| `comparison.csv` | All 5 settings × 4 images: boxes, confidence, ms, FPS |

The 4 test images were downloaded from the internet for internal testing only. Their original sources were not
recorded, so the images and their annotated outputs are **not redistributed** in this repository; they remain local.

Face counts are detector outputs, not accuracy: no ground-truth labels were available.
