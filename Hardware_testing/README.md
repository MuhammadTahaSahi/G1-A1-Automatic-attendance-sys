# Jetson camera and face-detection check

Run from the project root after activating `.venv`:

```bash
python Hardware_testing/camera_face_detection.py --camera 0 --frames 120
```

The default is a bounded YuNet CPU check at a requested 1280×720/30 FPS. It
writes aggregate results to `Hardware_testing/output/camera_face_detection_report.json`.
It does not save camera frames or face crops. Detection counts are an operational
signal, not an accuracy or identity result.

Use the default SCRFD detector when its model is installed:

```bash
python Hardware_testing/camera_face_detection.py --camera 0 --detector scrfd --frames 120
```

For a Jetson CSI camera exposed through NVIDIA Argus, supply a pipeline supported
by the installed JetPack/GStreamer stack, for example:

```bash
python Hardware_testing/camera_face_detection.py --backend gstreamer \
  --gstreamer-pipeline 'nvarguscamerasrc ! video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1' \
  --frames 120
```

This path requires an OpenCV build with GStreamer enabled. The PyPI
`opencv-python` wheel installed by `requirements.txt` reports GStreamer disabled
on the current Jetson, so use a V4L2 camera or an administrator-provided OpenCV
build with GStreamer support before selecting this backend.

`--preview` opens a local window. `--save-preview PATH` is deliberately opt-in
because it stores a camera image that may contain personal data. If opening
fails, inspect `/dev/video*`, cable/ribbon orientation, camera permissions, and
whether the selected CSI pipeline matches the installed JetPack release.

## ZED Mini connection and calibration

The 2 December 2026 inspection found SDK 5.4.1, CUDA 13.2 and JetPack 7.2
already installed. USB listed only `2b03:f681` (ZED-M HID control interface),
with no `/dev/video*` device. A loaded `uvcvideo` driver alone cannot supply
missing camera video. See [hardware evidence](reports/zed_mini_2026-12-02.json).

If only HID appears, disconnect the camera, rotate its camera-side USB-C plug
180 degrees and reconnect using a USB 3 data cable directly to the Jetson.
Check `lsusb -t` and `/dev/video*` again. This is the manufacturer's
[ZED Mini orientation troubleshooting](https://support.stereolabs.com/articles/4067397457-why-is-my-zed-mini-not-detected-usb-type-c-orientation).

Once video is detected, open `/usr/local/zed/tools/ZED_Explorer` to verify the
stereo feed. SDK opening normally retrieves factory calibration and performs
self-calibration; keep a well-lit, textured scene visible. See
[calibration documentation](https://docs.stereolabs.com/docs/development/zed-sdk/modules/camera/camera-calibration/).
`/usr/local/zed/tools/ZED_Calibration` is already present for interactive full
recalibration, which needs physical target positioning. No successful camera
opening, calibration or frame capture is claimed by this inspection.

Follow-up, 2 December 2026: USB video is now available at 5000M. The SDK's
factory-calibration download failed; a direct HTTPS download from
https://calib.stereolabs.com/ for this camera was validated and installed in
`/usr/local/zed/settings/`. SDK 5.4.1 opened successfully with automatic
self-calibration enabled, HD720/30 configured and depth NONE: 60/60 live frame
grabs passed without saving images. This supersedes the connection blocker
above, but does not measure calibration accuracy or attendance performance.
Evidence: `Hardware_testing/reports/zed_mini_connected_2026-12-02.json` (relative
to repository root).
