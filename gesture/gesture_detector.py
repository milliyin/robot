import argparse
import platform
import sys
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

try:
    from .gesture_classifier import classify_gesture
    from .detection_cycle import DetectionCycle
except ImportError:
    from gesture_classifier import classify_gesture
    from detection_cycle import DetectionCycle


CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480
CAMERA_FPS = 30
SENSOR_ID = 0
MP_WIDTH = 320
MP_HEIGHT = 240
MP_INTERVAL = 0.08

if not hasattr(mp, "solutions"):
    raise RuntimeError(
        "This detector requires MediaPipe 0.10.x. Install the compatible PC "
        "dependencies with: python -m pip install -r gesture\\requirements-pc.txt"
    )

mp_hands = mp.solutions.hands
running = True
frame_for_mp = None
latest_hands = []
latest_detection_time = 0.0
shared_lock = threading.Lock()
active_classifier = None
active_smoother = None
active_command_smoother = None
active_command_gate = None
latest_invalid_since = None


class NativeGstCapture:
    def __init__(self, sensor_id=0):
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        self.gst = Gst
        pipeline_str = (
            "nvarguscamerasrc sensor-id=%d ! "
            "video/x-raw(memory:NVMM), width=(int)%d, height=(int)%d, "
            "format=(string)NV12, framerate=(fraction)%d/1 ! "
            "nvvidconv flip-method=2 ! "
            "video/x-raw, width=(int)%d, height=(int)%d, format=(string)BGRx ! "
            "videoconvert ! video/x-raw, format=(string)BGR ! "
            "appsink name=sink max-buffers=1 drop=true sync=false"
            % (
                sensor_id,
                CAPTURE_WIDTH,
                CAPTURE_HEIGHT,
                CAMERA_FPS,
                DISPLAY_WIDTH,
                DISPLAY_HEIGHT,
            )
        )
        self.pipeline = Gst.parse_launch(pipeline_str)
        self.appsink = self.pipeline.get_by_name("sink")
        if self.appsink is None:
            raise RuntimeError("Could not obtain GStreamer appsink.")
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self.pipeline.set_state(Gst.State.NULL)
            raise RuntimeError("GStreamer failed to start the CSI camera.")

    def read(self):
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
        self.pipeline.set_state(self.gst.State.NULL)


class OpenCVCapture:
    def __init__(self, camera_index=0):
        self.camera = cv2.VideoCapture(camera_index)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_WIDTH)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_HEIGHT)
        if not self.camera.isOpened():
            self.camera.release()
            raise RuntimeError("Could not open webcam index %d." % camera_index)

    def read(self):
        return self.camera.read()

    def release(self):
        self.camera.release()


def parse_args():
    parser = argparse.ArgumentParser(description="Detect Open Palm and Fist gestures.")
    parser.add_argument(
        "--camera",
        choices=("auto", "webcam", "csi"),
        default="auto",
        help="auto uses webcam on Windows and Jetson CSI on Linux",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV webcam index (default: 0)",
    )
    parser.add_argument(
        "--backend",
        choices=("rule_based", "pytorch", "onnx", "tensorrt"),
        default="rule_based",
        help="gesture classifier backend (default: rule_based)",
    )
    parser.add_argument("--smooth", action="store_true", help="enable temporal smoothing")
    parser.add_argument("--confidence-threshold", type=float, default=0.80)
    parser.add_argument("--command-threshold", type=float)
    parser.add_argument("--smoothing-window", type=int, default=7)
    parser.add_argument("--hand-lost-frames", type=int, default=3)
    parser.add_argument("--min-hold-ms", type=float, default=300.0)
    parser.add_argument("--rearm-ms", type=float, default=1000.0)
    return parser.parse_args()


def open_camera(camera_type, camera_index):
    if camera_type == "auto":
        camera_type = "webcam" if platform.system() == "Windows" else "csi"
    if camera_type == "webcam":
        return OpenCVCapture(camera_index)
    return NativeGstCapture(SENSOR_ID)


def mediapipe_worker():
    global frame_for_mp, latest_hands, latest_detection_time, latest_invalid_since

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    last_process_time = 0.0

    try:
        while running:
            if time.time() - last_process_time < MP_INTERVAL:
                time.sleep(0.002)
                continue

            with shared_lock:
                local_frame = frame_for_mp
                frame_for_mp = None

            if local_frame is None:
                time.sleep(0.003)
                continue

            last_process_time = time.time()
            rgb = cv2.cvtColor(local_frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)

            detected_hands = []
            if results.multi_hand_landmarks:
                for index, hand in enumerate(results.multi_hand_landmarks):
                    points = np.array(
                        [[landmark.x, landmark.y, landmark.z] for landmark in hand.landmark],
                        dtype=np.float32,
                    )
                    handedness = None
                    if results.multi_handedness and index < len(results.multi_handedness):
                        handedness = results.multi_handedness[index].classification[0].label
                    if active_classifier is None:
                        gesture = classify_gesture(points)
                        confidence = 1.0
                    else:
                        gesture = active_classifier(points, handedness)
                        confidence = active_classifier.get_confidence()
                    raw_gesture = gesture
                    if active_smoother is not None:
                        gesture = active_smoother.update(gesture, confidence)
                    if active_command_gate is not None:
                        command_gesture = active_command_smoother.update(
                            raw_gesture,
                            confidence,
                        )
                        gesture = (
                            active_command_gate.update(
                                command_gesture, time.monotonic() * 1000.0
                            )
                            or "Unknown"
                        )
                    detected_hands.append((points, gesture))
                latest_invalid_since = None
            elif active_smoother is not None:
                active_smoother.hand_lost()
                if active_command_gate is not None:
                    active_command_smoother.hand_lost()
                    if (
                        active_command_smoother.missing_frames
                        >= active_command_smoother.hand_lost_frames
                    ):
                        active_command_gate.observe_absence(
                            time.monotonic() * 1000.0
                        )

            with shared_lock:
                latest_hands = detected_hands
                latest_detection_time = time.monotonic()
    finally:
        hands.close()


def draw_hand(frame, points, gesture):
    height, width = frame.shape[:2]
    for start_index, end_index in mp_hands.HAND_CONNECTIONS:
        start = (int(points[start_index, 0] * width), int(points[start_index, 1] * height))
        end = (int(points[end_index, 0] * width), int(points[end_index, 1] * height))
        cv2.line(frame, start, end, (0, 255, 0), 2)

    pixel_points = []
    for point in points:
        pixel = (int(point[0] * width), int(point[1] * height))
        pixel_points.append(pixel)
        cv2.circle(frame, pixel, 4, (0, 0, 255), -1)

    label_x = max(10, min(point[0] for point in pixel_points))
    label_y = max(30, min(point[1] for point in pixel_points) - 12)
    color = (0, 255, 255) if gesture != "Unknown" else (160, 160, 160)
    cv2.putText(
        frame, gesture, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
    )


def draw_centered_text(frame, text, y, scale, color):
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
    x = max(10, (frame.shape[1] - text_size[0]) // 2)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def run_detector(
    camera_type="auto",
    camera_index=0,
    delay_seconds=30.0,
    on_gesture=None,
    backend="rule_based",
    smoothing=False,
    confidence_threshold=0.80,
    command_threshold=None,
    smoothing_window=7,
    hand_lost_frames=3,
    min_hold_ms=300.0,
    rearm_ms=1000.0,
):
    """Run camera detection and emit compatible gesture strings to a callback."""
    global running, frame_for_mp, latest_hands, active_classifier, active_smoother
    global active_command_smoother, active_command_gate, latest_invalid_since

    camera = None
    worker = None
    try:
        running = True
        frame_for_mp = None
        latest_hands = []
        active_classifier = None
        active_smoother = None
        active_command_smoother = None
        active_command_gate = None
        latest_invalid_since = None
        if backend != "rule_based":
            from traning.ml.classifier_factory import create_classifier

            active_classifier = create_classifier(backend)
        if smoothing:
            from traning.ml.command_gate import GestureCommandGate
            from traning.ml.smoothing import GestureSmoother

            active_smoother = GestureSmoother(
                confidence_threshold, smoothing_window, hand_lost_frames
            )
            active_command_smoother = GestureSmoother(
                confidence_threshold if command_threshold is None else command_threshold,
                smoothing_window,
                hand_lost_frames,
            )
            active_command_gate = GestureCommandGate(min_hold_ms, rearm_ms)
        worker = threading.Thread(target=mediapipe_worker, daemon=True)
        worker.start()
        camera = open_camera(camera_type, camera_index)
        cycle = DetectionCycle(time.monotonic(), delay_seconds=delay_seconds)
        print("Camera started. Detection begins after %.1f seconds." % delay_seconds)
        print("Gesture backend: %s" % backend)
        print("Press ESC or Q to stop.")

        while running:
            success, frame = camera.read()
            if not success or frame is None:
                time.sleep(0.001)
                continue

            now = time.monotonic()
            became_ready = cycle.update(now)

            with shared_lock:
                if became_ready:
                    latest_hands = []
                if cycle.mode == DetectionCycle.READY and frame_for_mp is None:
                    frame_for_mp = cv2.resize(frame, (MP_WIDTH, MP_HEIGHT))
                hands_to_draw = [(points.copy(), gesture) for points, gesture in latest_hands]
                detection_time = latest_detection_time

            if cycle.mode == DetectionCycle.READY and detection_time >= cycle.ready_since:
                for points, gesture in hands_to_draw:
                    if cycle.record(gesture, now):
                        print("Detected gesture: %s" % gesture)
                        if on_gesture is not None:
                            on_gesture(gesture)
                        with shared_lock:
                            frame_for_mp = None
                            latest_hands = []
                        break

            if cycle.mode == DetectionCycle.READY:
                for points, gesture in hands_to_draw:
                    draw_hand(frame, points, gesture)

            if cycle.mode == DetectionCycle.WAITING:
                draw_centered_text(frame, "Detection starts in", 190, 0.8, (0, 255, 255))
                draw_centered_text(
                    frame, str(cycle.remaining_seconds(now)), 270, 2.2, (0, 255, 255)
                )
            elif cycle.mode == DetectionCycle.COOLDOWN:
                draw_centered_text(
                    frame, "Detected: %s" % cycle.detected_gesture, 205, 1.0, (0, 255, 0)
                )
                draw_centered_text(
                    frame,
                    "Next detection in: %d" % cycle.remaining_seconds(now),
                    255,
                    0.8,
                    (0, 255, 255),
                )
            else:
                draw_centered_text(frame, "Show Open Palm or Fist", 35, 0.7, (0, 255, 0))
            cv2.imshow("Gesture Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                running = False
    except KeyboardInterrupt:
        running = False
    except Exception as exc:
        running = False
        print("ERROR:", exc)
        return 1
    finally:
        running = False
        if worker is not None:
            worker.join(timeout=2.0)
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()

    return 0


def main():
    args = parse_args()
    return run_detector(
        camera_type=args.camera,
        camera_index=args.camera_index,
        backend=args.backend,
        smoothing=args.smooth,
        confidence_threshold=args.confidence_threshold,
        command_threshold=args.command_threshold,
        smoothing_window=args.smoothing_window,
        hand_lost_frames=args.hand_lost_frames,
        min_hold_ms=args.min_hold_ms,
        rearm_ms=args.rearm_ms,
    )


if __name__ == "__main__":
    sys.exit(main())
