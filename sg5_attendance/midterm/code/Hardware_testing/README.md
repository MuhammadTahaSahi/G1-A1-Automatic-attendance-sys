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
