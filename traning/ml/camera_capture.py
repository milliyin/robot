"""Open USB, video-file, or Jetson CSI camera sources."""

from pathlib import Path

import cv2
import numpy as np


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
        "appsink name=sink drop=true max-buffers=1 sync=false"
    ).format(
        sensor_id=sensor_id,
        capture_width=capture_width,
        capture_height=capture_height,
        display_width=display_width,
        display_height=display_height,
        framerate=framerate,
        flip_method=flip_method,
    )


class NativeGstCapture:
    """Capture CSI frames through GStreamer without OpenCV GStreamer support."""

    def __init__(self, sensor_id=0):
        try:
            import gi

            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
        except ImportError as exc:
            raise RuntimeError(
                "Native CSI capture requires PyGObject and GStreamer bindings."
            ) from exc

        Gst.init(None)
        self.gst = Gst
        self.pipeline = Gst.parse_launch(csi_pipeline(sensor_id=sensor_id))
        self.appsink = self.pipeline.get_by_name("sink")
        if self.appsink is None:
            self.pipeline.set_state(Gst.State.NULL)
            raise RuntimeError("Could not obtain the native GStreamer appsink.")
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self.pipeline.set_state(Gst.State.NULL)
            raise RuntimeError("GStreamer failed to start the CSI camera.")

    def isOpened(self):
        """Match the OpenCV capture interface used by callers."""
        return self.pipeline is not None

    def read(self):
        """Return one copied BGR frame from the native appsink."""
        sample = self.appsink.emit("pull-sample")
        if sample is None:
            return False, None
        buffer = sample.get_buffer()
        structure = sample.get_caps().get_structure(0)
        width = structure.get_value("width")
        height = structure.get_value("height")
        success, map_info = buffer.map(self.gst.MapFlags.READ)
        if not success:
            return False, None
        try:
            frame = np.ndarray(
                (height, width, 3), buffer=map_info.data, dtype=np.uint8
            ).copy()
        finally:
            buffer.unmap(map_info)
        return True, frame

    def release(self):
        """Stop and release the GStreamer pipeline."""
        if self.pipeline is not None:
            self.pipeline.set_state(self.gst.State.NULL)
            self.pipeline = None


def open_capture(camera_source="usb", camera_index=0, video=None, sensor_id=0):
    """Open the requested source and raise clearly when it is unavailable."""
    if camera_source == "csi":
        return NativeGstCapture(sensor_id=sensor_id)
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
