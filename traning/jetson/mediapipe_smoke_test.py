"""Measure MediaPipe Hands on Jetson camera or video for 30 seconds."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.camera_capture import open_capture


def build_parser():
    parser = argparse.ArgumentParser(description="Jetson MediaPipe smoke test")
    parser.add_argument(
        "--camera-source", choices=("csi", "usb", "video"), default="usb"
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--sensor-id", type=int, default=0)
    parser.add_argument("--video")
    parser.add_argument("--duration", type=float, default=30.0)
    return parser


def main():
    args = build_parser().parse_args()
    print("MediaPipe version:", getattr(mp, "__version__", "unknown"))
    capture = open_capture(
        args.camera_source, args.camera_index, args.video, args.sensor_id
    )
    timings = []
    frames = 0
    detected_frames = 0
    started = time.time()
    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    try:
        while time.time() - started < args.duration:
            success, frame = capture.read()
            if not success or frame is None:
                if args.camera_source == "video":
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                raise RuntimeError("Camera stopped returning frames.")
            inference_started = time.time()
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            timings.append((time.time() - inference_started) * 1000.0)
            if result.multi_hand_landmarks:
                detected_frames += 1
            frames += 1
    finally:
        hands.close()
        capture.release()
    elapsed = time.time() - started
    if not timings:
        raise RuntimeError("No frames were processed.")
    print("Frames:", frames)
    print("Detected-hand frames:", detected_frames)
    print("MediaPipe latency mean ms: {:.3f}".format(statistics.mean(timings)))
    print("MediaPipe latency median ms: {:.3f}".format(statistics.median(timings)))
    print("FPS: {:.3f}".format(frames / elapsed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
