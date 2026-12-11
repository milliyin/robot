# Two-Gesture Camera Detector

This detector follows the existing `camera_preview.py` design: the Jetson CSI camera
runs through GStreamer while MediaPipe hand tracking runs in a worker thread.

It recognizes two static gestures:

- **Open Palm**: all four non-thumb fingers extended
- **Fist**: all four non-thumb fingers folded

Other hand poses are shown as **Unknown**. The thumb is not used for classification,
which keeps detection consistent for either hand and different palm orientations.

MediaPipe uses a minimum hand-detection confidence of `0.8`, tracks one hand,
and requires all 21 landmarks to be finite, inside the image, and spread across
a plausible hand-sized region before Open Palm or Fist can be declared. Invalid
landmark sets are classified as Unknown and cannot operate the robot.

When the camera starts, a visible 10-second countdown runs with detection disabled.
The first Open Palm or Fist is then displayed and latched. Detection pauses for
another visible 10-second countdown before the next gesture can be accepted.

Integrated robot mode maps Open Palm to the pickup sequence and Fist to the drop
sequence. Unknown gestures trigger nothing. Detection remains paused during robot
movement, and its 10-second cooldown starts only after the sequence completes:

```bash
python3 main.py --gesture-control --gesture-camera csi --pose-duration 3
```

The camera preview draws all 21 MediaPipe hand keypoints and the hand skeleton
during the initial wait, active detection, and cooldown.
Integrated gesture control requires the Jetson PCA9685 connection to initialize;
it stops with an explicit error instead of running simulation-only by accident.

Only the centered `300 x 300` pixel box is sent to MediaPipe. Hands and objects
outside that marked `GESTURE AREA` are excluded from detection. Put the complete
hand inside the box; keypoints and the skeleton are drawn within the same box.

## Test on a PC

The code is compatible with Python 3.6.9 syntax. The current MediaPipe 1.x package
does not expose the `solutions.hands` API used by the Jetson code. On the PC,
install the tested compatible versions:

```powershell
python -m pip uninstall -y mediapipe opencv-python opencv-contrib-python
python -m pip install -r gesture\requirements-pc.txt
```

Then run:

```powershell
python gesture\gesture_detector.py --camera webcam
```

If the PC has multiple cameras, select one with `--camera-index 1`.

The classifier can be tested without a camera or MediaPipe:

```powershell
python gesture\test_gesture_classifier.py
```

## Run on the Jetson

Copy the complete `gesture` folder to the Jetson and use its existing camera
environment:

```powershell
python3 gesture/gesture_detector.py --camera csi
```

Run this command **on the Jetson terminal**, not in Windows PowerShell. Windows
uses `python`; the Jetson uses `python3`.

`--camera auto` is the default. It selects a webcam on Windows and CSI on Linux.
Use the explicit option above if the Linux computer uses a USB webcam instead.

Press `Q` or `Esc` to stop. If the Jetson CSI camera is busy, stop the other
camera program first.
