"""Profile the live Jetson camera-to-classifier pipeline headlessly."""

import argparse
import importlib.util
import json
import statistics
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .camera_capture import open_capture
from .classifier_factory import create_classifier


class RuleBasedBackend:
    """Load the protected rule classifier without importing benchmark dependencies."""

    def __init__(self):
        path = Path(__file__).resolve().parents[2] / "gesture" / "gesture_classifier.py"
        specification = importlib.util.spec_from_file_location(
            "jetson_pipeline_rule_classifier", path
        )
        if specification is None or specification.loader is None:
            raise RuntimeError("Could not load rule classifier: {}".format(path))
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        self.classify_gesture = module.classify_gesture

    def __call__(self, points, handedness=None):
        return self.classify_gesture(points)


def process_rss_mb():
    """Read current RSS from Linux procfs without importing psutil or PyTorch."""
    status = Path("/proc/self/status")
    if not status.exists():
        raise RuntimeError("/proc/self/status is unavailable.")
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return float(line.split()[1]) / 1024.0
    raise RuntimeError("VmRSS was not present in /proc/self/status.")


def build_parser():
    parser = argparse.ArgumentParser(description="Profile live Jetson pipeline stages.")
    parser.add_argument(
        "--backend",
        choices=("rule_based", "pytorch", "onnx", "tensorrt"),
        required=True,
    )
    parser.add_argument("--engine", type=Path)
    parser.add_argument(
        "--camera-source", choices=("csi", "usb", "video"), default="csi"
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--sensor-id", type=int, default=0)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Process exactly this many frames for fair recorded-video comparisons",
    )
    parser.add_argument("--mediapipe-width", type=int, default=320)
    parser.add_argument("--mediapipe-height", type=int, default=240)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def percentile(values, value):
    return float(np.percentile(np.asarray(values), value))


def summarize(values):
    if not values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    return {
        "mean": float(statistics.mean(values)),
        "median": float(statistics.median(values)),
        "p95": percentile(values, 95),
    }


def create_backend(name, engine):
    if name == "rule_based":
        return RuleBasedBackend()
    if name == "tensorrt" and engine is not None:
        from .tensorrt_classifier import TensorRTClassifier

        return TensorRTClassifier(engine)
    return create_classifier(name)


def main():
    args = build_parser().parse_args()
    if args.duration <= 0.0:
        raise ValueError("--duration must be positive.")
    if args.max_frames is not None and args.max_frames <= 0:
        raise ValueError("--max-frames must be positive.")
    if args.mediapipe_width <= 0 or args.mediapipe_height <= 0:
        raise ValueError("MediaPipe dimensions must be positive.")
    backend = create_backend(args.backend, args.engine)
    capture = open_capture(args.camera_source, args.camera, args.video, args.sensor_id)
    stage = {name: [] for name in ("capture_ms", "resize_ms", "mediapipe_ms", "classifier_ms", "end_to_end_ms")}
    frames = 0
    detected_hand_frames = 0
    one_hand_frames = 0
    two_hand_frames = 0
    started = time.perf_counter()
    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    try:
        while (
            frames < args.max_frames
            if args.max_frames is not None
            else time.perf_counter() - started < args.duration
        ):
            frame_start = time.perf_counter()
            capture_start = time.perf_counter()
            success, frame = capture.read()
            stage["capture_ms"].append((time.perf_counter() - capture_start) * 1000.0)
            if not success or frame is None:
                raise RuntimeError("Camera stopped returning frames.")
            resize_start = time.perf_counter()
            media_frame = cv2.resize(
                frame,
                (args.mediapipe_width, args.mediapipe_height),
                interpolation=cv2.INTER_LINEAR,
            )
            stage["resize_ms"].append((time.perf_counter() - resize_start) * 1000.0)
            media_start = time.perf_counter()
            results = hands.process(cv2.cvtColor(media_frame, cv2.COLOR_BGR2RGB))
            stage["mediapipe_ms"].append((time.perf_counter() - media_start) * 1000.0)
            classifier_ms = 0.0
            hand_count = len(results.multi_hand_landmarks or [])
            if hand_count:
                detected_hand_frames += 1
            if hand_count == 1:
                one_hand_frames += 1
            elif hand_count >= 2:
                two_hand_frames += 1
            if results.multi_hand_landmarks:
                for index, hand in enumerate(results.multi_hand_landmarks):
                    handedness = None
                    if results.multi_handedness and index < len(results.multi_handedness):
                        handedness = results.multi_handedness[index].classification[0].label
                    points = np.asarray(
                        [[point.x, point.y, point.z] for point in hand.landmark],
                        dtype=np.float32,
                    )
                    classification_start = time.perf_counter()
                    backend(points, handedness)
                    classifier_ms += (time.perf_counter() - classification_start) * 1000.0
            stage["classifier_ms"].append(classifier_ms)
            stage["end_to_end_ms"].append((time.perf_counter() - frame_start) * 1000.0)
            frames += 1
    finally:
        hands.close()
        capture.release()
        if hasattr(backend, "close"):
            backend.close()
    elapsed = time.perf_counter() - started
    result = {
        "device": "jetson",
        "backend": args.backend,
        "engine": str(args.engine) if args.engine else None,
        "camera_source": args.camera_source,
        "mediapipe_input": [args.mediapipe_width, args.mediapipe_height],
        "duration_seconds": elapsed,
        "frames": frames,
        "fps": frames / elapsed,
        "detected_hand_frames": detected_hand_frames,
        "one_hand_frames": one_hand_frames,
        "two_hand_frames": two_hand_frames,
        "rss_mb": process_rss_mb(),
        "stages": {name: summarize(values) for name, values in stage.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
