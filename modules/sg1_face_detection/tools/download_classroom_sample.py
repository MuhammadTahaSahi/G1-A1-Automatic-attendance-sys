"""Download a short public classroom stock clip and record its provenance."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import urllib.request
import cv2
from sg1_face_detection.model import MODULE_ROOT


SOURCE_PAGE = "https://www.pexels.com/video/people-studying-together-6209575/"
VIDEO_URL = "https://videos.pexels.com/video-files/6209575/6209575-uhd_4096_2160_25fps.mp4"
EXPECTED_SHA256 = "ad1b238ae3e11abe1817c2eb95f46d3c103f7155492f67efab323b0c64ed0f0c"
LIMIT_BYTES = 128 * 1024 * 1024


def main():
    output = MODULE_ROOT / "output" / "classroom_tests"
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "pexels_6209575_classroom.mp4"
    if not destination.exists():
        request = urllib.request.Request(VIDEO_URL, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.pexels.com/"})
        partial = destination.with_suffix(".mp4.part")
        with urllib.request.urlopen(request, timeout=60) as response:
            expected = int(response.headers.get("Content-Length", "0"))
            if expected > LIMIT_BYTES or "video/" not in response.headers.get("Content-Type", ""):
                raise RuntimeError("Unexpected or oversized download response")
            size = 0
            with partial.open("wb") as target:
                while data := response.read(1024 * 1024):
                    size += len(data)
                    if size > LIMIT_BYTES:
                        raise RuntimeError("Download exceeded 128 MiB")
                    target.write(data)
                    print(f"Downloaded {size / 1024 / 1024:.1f} MiB", flush=True)
            if expected and size != expected:
                raise RuntimeError("Incomplete video download")
        if hashlib.sha256(partial.read_bytes()).hexdigest() != EXPECTED_SHA256:
            raise RuntimeError("Downloaded sample checksum differs from the tested public clip")
        partial.replace(destination)
    checksum = hashlib.sha256(destination.read_bytes()).hexdigest()
    if checksum != EXPECTED_SHA256:
        raise RuntimeError("Existing sample checksum differs from the tested public clip")
    capture = cv2.VideoCapture(str(destination))
    try:
        ok, first = capture.read()
        if not ok:
            raise RuntimeError("Downloaded file is not a readable video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        metadata = {"source_page": SOURCE_PAGE, "download_url": VIDEO_URL, "author": "cottonbro studio",
                    "license_url": "https://www.pexels.com/license/", "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                    "file": str(destination), "bytes": destination.stat().st_size,
                    "sha256": checksum,
                    "width": first.shape[1], "height": first.shape[0], "fps": fps,
                    "frames": count, "duration_seconds": count / fps,
                    "scope": "Public stock classroom footage; no independent ground-truth face labels."}
        (output / "source.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        cv2.imwrite(str(output / "source_first_frame.jpg"), first)
        print(json.dumps(metadata, indent=2))
    finally:
        capture.release()


if __name__ == "__main__":
    main()
