"""Run the live gesture pipeline against a logging-only mock robot."""

import argparse
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np

from .classifier_factory import create_classifier
from .camera_capture import open_capture
from .command_gate import GestureCommandGate
from .gesture_callback import gesture_to_command
from .smoothing import GestureSmoother


class Detection:
    """One classified hand and its timing data."""

    def __init__(
        self,
        points: np.ndarray,
        handedness: str,
        label: str,
        confidence: float,
        classification_ms: float,
    ) -> None:
        self.points = points
        self.handedness = handedness
        self.label = label
        self.confidence = confidence
        self.classification_ms = classification_ms


class MockRobotController:
    """Log commands without accessing simulation or physical hardware."""

    def __init__(self) -> None:
        self.commands: List[str] = []
        self.last_gesture = "Unknown"

    def send(self, command: str) -> None:
        self.commands.append(command)
        print(f"MOCK ROBOT: would send {command}")


def emit_mock_command(
    detections: Sequence[Detection],
    display_smoother: GestureSmoother,
    command_smoother: GestureSmoother,
    controller: MockRobotController,
    gate: GestureCommandGate,
    now_ms: float,
) -> str:
    """Emit only a stable single-hand gesture command."""
    if len(detections) != 1:
        display_smoother.hand_lost()
        command_smoother.hand_lost()
        if len(detections) > 1 or (
            command_smoother.missing_frames
            >= command_smoother.hand_lost_frames
        ):
            gate.observe_absence(now_ms)
        return "Unknown"
    detection = detections[0]
    smoothed = display_smoother.update(detection.label, detection.confidence)
    command_gesture = command_smoother.update(detection.label, detection.confidence)
    stable_gesture = gate.update(command_gesture, now_ms)
    command = gesture_to_command(stable_gesture or "Unknown")
    if command is not None:
        controller.send(command)
    return smoothed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Safe mock-robot gesture pipeline.")
    parser.add_argument(
        "--backend", choices=("pytorch", "onnx", "tensorrt"), default="onnx"
    )
    parser.add_argument("--engine", type=Path, help="TensorRT engine path")
    parser.add_argument(
        "--camera-source", choices=("csi", "usb", "video"), default="usb"
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--sensor-id", type=int, default=0)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--confidence-threshold", type=float, default=0.80)
    parser.add_argument("--command-threshold", type=float)
    parser.add_argument("--smoothing-window", type=int, default=7)
    parser.add_argument("--hand-lost-frames", type=int, default=3)
    parser.add_argument("--min-hold-ms", type=float, default=300.0)
    parser.add_argument("--rearm-ms", type=float, default=1000.0)
    parser.add_argument("--mediapipe-width", type=int, default=320)
    parser.add_argument("--mediapipe-height", type=int, default=240)
    return parser


def draw_detection(frame, detection: Detection, connections) -> None:
    height, width = frame.shape[:2]
    for start_index, end_index in connections:
        start = (
            int(detection.points[start_index, 0] * width),
            int(detection.points[start_index, 1] * height),
        )
        end = (
            int(detection.points[end_index, 0] * width),
            int(detection.points[end_index, 1] * height),
        )
        cv2.line(frame, start, end, (0, 255, 0), 2)


def run_pipeline(
    backend: str,
    engine: Optional[Path],
    camera_source: str,
    camera_index: int,
    sensor_id: int,
    video: Optional[Path],
    confidence_threshold: float,
    command_threshold: Optional[float],
    smoothing_window: int,
    hand_lost_frames: int,
    min_hold_ms: float,
    rearm_ms: float,
    mediapipe_width: int,
    mediapipe_height: int,
) -> int:
    """Run webcam, MediaPipe, classifier, smoothing, and mock callback."""
    if backend == "tensorrt" and engine is not None:
        from .tensorrt_classifier import TensorRTClassifier

        classifier = TensorRTClassifier(engine)
    else:
        classifier = create_classifier(backend)
    display_smoother = GestureSmoother(
        confidence_threshold, smoothing_window, hand_lost_frames
    )
    command_smoother = GestureSmoother(
        confidence_threshold if command_threshold is None else command_threshold,
        smoothing_window,
        hand_lost_frames,
    )
    controller = MockRobotController()
    gate = GestureCommandGate(min_hold_ms, rearm_ms)
    camera = open_capture(camera_source, camera_index, video, sensor_id)

    hands_module = mp.solutions.hands
    previous_time = time.perf_counter()
    hands = hands_module.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    try:
        while True:
            frame_start = time.perf_counter()
            success, frame = camera.read()
            if not success or frame is None:
                raise RuntimeError("Failed to read a webcam frame.")
            resize_start = time.perf_counter()
            media_frame = cv2.resize(
                frame, (mediapipe_width, mediapipe_height), interpolation=cv2.INTER_LINEAR
            )
            resize_ms = (time.perf_counter() - resize_start) * 1000.0
            media_start = time.perf_counter()
            results = hands.process(cv2.cvtColor(media_frame, cv2.COLOR_BGR2RGB))
            media_ms = (time.perf_counter() - media_start) * 1000.0
            detections = []
            if results.multi_hand_landmarks:
                for index, hand in enumerate(results.multi_hand_landmarks):
                    points = np.asarray(
                        [[point.x, point.y, point.z] for point in hand.landmark],
                        dtype=np.float32,
                    )
                    handedness = "Unknown"
                    if results.multi_handedness and index < len(results.multi_handedness):
                        handedness = results.multi_handedness[index].classification[0].label
                    classify_start = time.perf_counter()
                    label = classifier(points, handedness)
                    classification_ms = (
                        time.perf_counter() - classify_start
                    ) * 1000.0
                    detections.append(
                        Detection(
                            points,
                            handedness,
                            label,
                            classifier.get_confidence(),
                            classification_ms,
                        )
                    )
                    draw_detection(frame, detections[-1], hands_module.HAND_CONNECTIONS)

            emitted = emit_mock_command(
                detections,
                display_smoother,
                command_smoother,
                controller,
                gate,
                time.perf_counter() * 1000.0,
            )
            now = time.perf_counter()
            fps = 1.0 / max(now - previous_time, 1e-9)
            previous_time = now
            classifier_ms = sum(item.classification_ms for item in detections)
            pipeline_ms = (time.perf_counter() - frame_start) * 1000.0
            overlay = [
                f"Gesture: {emitted}",
                f"Confidence: {detections[0].confidence:.3f}" if len(detections) == 1 else "Confidence: n/a",
                f"Backend: {backend} | Hands: {len(detections)} | FPS: {fps:.1f}",
                f"Resize: {resize_ms:.1f} ms | MediaPipe: {media_ms:.1f} ms | Classifier: {classifier_ms:.1f} ms | Pipeline: {pipeline_ms:.1f} ms",
                "MOCK ONLY - no hardware commands",
            ]
            for line_index, text in enumerate(overlay):
                cv2.putText(
                    frame,
                    text,
                    (12, 28 + 27 * line_index),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 255, 255),
                    2,
                )
            cv2.imshow("Mock Robot Gesture Pipeline", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        hands.close()
        camera.release()
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    args = build_parser().parse_args()
    return run_pipeline(
        args.backend,
        args.engine,
        args.camera_source,
        args.camera,
        args.sensor_id,
        args.video,
        args.confidence_threshold,
        args.command_threshold,
        args.smoothing_window,
        args.hand_lost_frames,
        args.min_hold_ms,
        args.rearm_ms,
        args.mediapipe_width,
        args.mediapipe_height,
    )


if __name__ == "__main__":
    raise SystemExit(main())
