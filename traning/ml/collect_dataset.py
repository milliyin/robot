"""Collect raw MediaPipe hand landmarks from a webcam."""

import argparse
import csv
import time
from collections import Counter
from pathlib import Path
from typing import Counter as CounterType, Iterable, List, Optional, Sequence, Tuple

from .camera_capture import open_capture


LABEL_KEYS = {
    ord("1"): "Open Palm",
    ord("2"): "Fist",
    ord("3"): "none",
}
LABELS = tuple(LABEL_KEYS.values())
LANDMARK_COLUMNS = [
    f"{axis}{index}" for index in range(21) for axis in ("x", "y", "z")
]
CSV_COLUMNS = ["session_id", "label", "handedness", "timestamp"] + LANDMARK_COLUMNS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect hand-gesture landmarks.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/gesture_dataset.csv"),
        help="Append-only output CSV (default: data/gesture_dataset.csv)",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--camera-source",
        choices=("csi", "usb", "video"),
        default="usb",
        help="Camera source (default: usb)",
    )
    parser.add_argument("--sensor-id", type=int, default=0, help="CSI sensor ID")
    parser.add_argument("--video", type=Path, help="Video path for --camera-source video")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print counts per session, label, and handedness without opening a camera",
    )
    return parser


def read_rows(path: Path) -> Iterable[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames != CSV_COLUMNS:
            raise ValueError(f"Unexpected CSV columns in {path}.")
        return list(reader)


def print_summary(path: Path) -> None:
    rows = read_rows(path)
    counts: CounterType[Tuple[str, str, str]] = Counter(
        (row["session_id"], row["label"], row["handedness"]) for row in rows
    )
    if not counts:
        print(f"No samples found in {path}.")
        return

    print("session_id,label,handedness,count")
    for (session_id, label, handedness), count in sorted(
        counts.items(), key=lambda item: (int(item[0][0]), item[0][1], item[0][2])
    ):
        print(f"{session_id},{label},{handedness},{count}")


def next_session_id(path: Path) -> int:
    rows = read_rows(path)
    session_ids = [int(row["session_id"]) for row in rows]
    return max(session_ids, default=0) + 1


def append_sample(
    path: Path,
    session_id: int,
    label: str,
    handedness: str,
    timestamp: float,
    landmarks: Sequence[Sequence[float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    flat_landmarks = [coordinate for point in landmarks for coordinate in point]
    if len(flat_landmarks) != 63:
        raise ValueError("Expected 21 landmarks with x, y, and z coordinates.")

    with path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if needs_header:
            writer.writerow(CSV_COLUMNS)
        writer.writerow(
            [session_id, label, handedness, f"{timestamp:.6f}"] + flat_landmarks
        )


def draw_status(
    frame,
    label: str,
    session_id: int,
    recording: bool,
    counts: CounterType[str],
) -> None:
    import cv2

    lines = [
        f"Label: {label}",
        f"Session: {session_id}",
        f"Recording: {'ON' if recording else 'OFF'}",
        " | ".join(f"{name}: {counts[name]}" for name in LABELS),
        "1 Open Palm | 2 Fist | 3 none | SPACE record | N new session | Q quit",
    ]
    for index, text in enumerate(lines):
        color = (0, 255, 0) if recording and index == 2 else (0, 255, 255)
        cv2.putText(
            frame,
            text,
            (12, 28 + index * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
        )


def run_collection(
    path: Path,
    camera_index: int,
    camera_source: str = "usb",
    sensor_id: int = 0,
    video: Optional[Path] = None,
) -> None:
    import cv2
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe could not load because this Python environment has "
            "conflicting dependencies. Use traning\\.venv and install "
            "requirements-ml.txt."
        ) from exc

    if not hasattr(mp, "solutions"):
        raise RuntimeError("MediaPipe 0.10.x with the solutions API is required.")

    camera = open_capture(camera_source, camera_index, video, sensor_id)

    session_id = next_session_id(path)
    current_label = LABELS[0]
    recording = False
    counts: CounterType[str] = Counter()
    drawing = mp.solutions.drawing_utils
    hands_module = mp.solutions.hands

    print("Dataset collection guide:")
    print("- Record at least 3 sessions and 500+ frames per class per session.")
    print("- Vary distance, lighting, background, hand angle, rotation, and both hands.")
    print(f"- Appending to {path}; starting with session {session_id}.")

    hands = hands_module.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    try:
        while True:
            success, frame = camera.read()
            if not success or frame is None:
                raise RuntimeError("Failed to read a frame from the webcam.")

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                handedness = "Unknown"
                if results.multi_handedness:
                    handedness = results.multi_handedness[0].classification[0].label
                drawing.draw_landmarks(
                    frame, hand_landmarks, hands_module.HAND_CONNECTIONS
                )
                if recording:
                    raw_landmarks = [
                        (point.x, point.y, point.z) for point in hand_landmarks.landmark
                    ]
                    append_sample(
                        path,
                        session_id,
                        current_label,
                        handedness,
                        time.time(),
                        raw_landmarks,
                    )
                    counts[current_label] += 1

            draw_status(frame, current_label, session_id, recording, counts)
            cv2.imshow("Gesture Dataset Collection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in LABEL_KEYS:
                current_label = LABEL_KEYS[key]
            elif key == ord(" "):
                recording = not recording
            elif key in (ord("n"), ord("N")):
                session_id += 1
                recording = False
                print(f"Started session {session_id}; recording is OFF.")
    finally:
        hands.close()
        camera.release()
        cv2.destroyAllWindows()


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.summary:
        print_summary(args.output)
        return 0
    run_collection(
        args.output,
        args.camera,
        args.camera_source,
        args.sensor_id,
        args.video,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
