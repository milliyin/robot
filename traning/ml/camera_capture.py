"""Open USB, video-file, or Jetson CSI camera sources."""

from pathlib import Path

import cv2


def csi_pipeline(
    sensor_id=0,
    capture_width=1280,
    capture_height=720,
    display_width=640,
    display_height=480,
    framerate=30,
    flip_method=2,
):
    """Return an nvarguscamerasrc pipeline for an IMX219 CSI camera."""
    return (
        "nvarguscamerasrc sensor-id={sensor_id} ! "
        "video/x-raw(memory:NVMM), width=(int){capture_width}, "
        "height=(int){capture_height}, format=(string)NV12, "
        "framerate=(fraction){framerate}/1 ! nvvidconv flip-method={flip_method} ! "
        "video/x-raw, width=(int){display_width}, height=(int){display_height}, "
        "format=(string)BGRx ! videoconvert ! video/x-raw, format=(string)BGR ! "
        "appsink drop=true max-buffers=1 sync=false"
    ).format(
        sensor_id=sensor_id,
        capture_width=capture_width,
        capture_height=capture_height,
        display_width=display_width,
        display_height=display_height,
        framerate=framerate,
        flip_method=flip_method,
    )


def open_capture(camera_source="usb", camera_index=0, video=None, sensor_id=0):
    """Open the requested source and raise clearly when it is unavailable."""
    if camera_source == "csi":
        capture = cv2.VideoCapture(csi_pipeline(sensor_id=sensor_id), cv2.CAP_GSTREAMER)
    elif camera_source == "video":
        if video is None:
            raise ValueError("--video is required when --camera-source=video.")
        capture = cv2.VideoCapture(str(Path(video)))
    elif camera_source == "usb":
        capture = cv2.VideoCapture(camera_index)
    else:
        raise ValueError("camera_source must be csi, usb, or video.")
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("Could not open {} camera source.".format(camera_source))
    return capture
