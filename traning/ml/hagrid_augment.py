"""Select HaGRID hard negatives and extract MediaPipe landmarks on a laptop."""

import argparse
import csv
import hashlib
import json
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import pandas as pd

from .collect_dataset import CSV_COLUMNS, LANDMARK_COLUMNS


DEFAULT_CLASSES = (
    "one",
    "two_up",
    "peace",
    "three",
    "four",
    "ok",
    "like",
    "call",
    "no_gesture",
)
SEED = 42


def build_parser():
    parser = argparse.ArgumentParser(description="Create HaGRID none-class landmarks.")
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("external/hagrid/hagrid-sample-30k-384p.zip"),
    )
    parser.add_argument("--per-class", type=int, default=250)
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    parser.add_argument(
        "--selected-dir", type=Path, default=Path("data/hagrid_selected_images")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/hagrid_none_landmarks.csv")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("results/hagrid/manifest.csv")
    )
    parser.add_argument(
        "--summary", type=Path, default=Path("results/hagrid/summary.json")
    )
    return parser


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_member(names, suffix):
    matches = [name for name in names if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError("Expected one {} member, found {}".format(suffix, matches))
    return matches[0]


def label_value(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    if hasattr(value, "tolist"):
        listed = value.tolist()
        return listed[0] if isinstance(listed, list) and listed else listed
    return value


def image_id_column(frame):
    for candidate in ("image_id", "name", "id", "image"):
        if candidate in frame.columns:
            return candidate
    if frame.index.name or frame.index.dtype == object:
        frame = frame.reset_index()
        return frame.columns[0], frame
    raise ValueError("Could not identify the image ID column: {}".format(frame.columns))


def normalize_annotations(frame):
    column_result = image_id_column(frame)
    if isinstance(column_result, tuple):
        id_column, frame = column_result
    else:
        id_column = column_result
    if "labels" not in frame.columns or "user_id" not in frame.columns:
        raise ValueError("Annotations require labels and user_id columns.")
    rows = []
    for _, item in frame.iterrows():
        label = label_value(item["labels"])
        image_id = str(item[id_column])
        rows.append(
            {
                "image_id": image_id,
                "source_label": str(label),
                "user_id": str(item["user_id"]),
                "leading_hand": str(item.get("leading_hand", "unknown")),
            }
        )
    return rows


def subject_stratified_sample(rows, classes, per_class):
    """Round-robin across subjects so one subject cannot dominate a class."""
    rng = random.Random(SEED)
    by_class_subject = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["source_label"] in classes:
            by_class_subject[row["source_label"]][row["user_id"]].append(row)
    selected = []
    for label in classes:
        subjects = list(by_class_subject[label])
        rng.shuffle(subjects)
        for subject in subjects:
            rng.shuffle(by_class_subject[label][subject])
        depth = 0
        class_rows = []
        while len(class_rows) < per_class:
            added = False
            for subject in subjects:
                candidates = by_class_subject[label][subject]
                if depth < len(candidates):
                    class_rows.append(candidates[depth])
                    added = True
                    if len(class_rows) == per_class:
                        break
            if not added:
                break
            depth += 1
        if len(class_rows) < per_class:
            raise ValueError(
                "Class {} has only {} available images.".format(label, len(class_rows))
            )
        selected.extend(class_rows)
    return selected


def member_index(names):
    index = {}
    for name in names:
        if name.lower().endswith((".jpg", ".jpeg", ".png")):
            index[Path(name).stem] = name
    return index


def extract_selected(archive, selected, output_dir):
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    with zipfile.ZipFile(str(archive)) as source:
        images = member_index(source.namelist())
        for row in selected:
            member = images.get(Path(row["image_id"]).stem)
            if member is None:
                raise FileNotFoundError("Image not found in archive: {}".format(row["image_id"]))
            destination = output_dir / row["source_label"] / Path(member).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as input_file, destination.open("wb") as output_file:
                shutil.copyfileobj(input_file, output_file)
            row["selected_path"] = str(destination)


def session_id(source_label, user_id, sessions):
    key = (source_label, user_id)
    if key not in sessions:
        sessions[key] = len(sessions) + 10000
    return sessions[key]


def extract_landmarks(selected, output):
    sessions = {}
    counts = Counter()
    failures = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    hands = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.6,
    )
    try:
        with output.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(CSV_COLUMNS)
            for index, row in enumerate(selected):
                image = cv2.imread(row["selected_path"])
                if image is None:
                    failures[(row["source_label"], "read_failed")] += 1
                    continue
                result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                if not result.multi_hand_landmarks:
                    failures[(row["source_label"], "no_hand")] += 1
                    continue
                hand = result.multi_hand_landmarks[0]
                handedness = "Unknown"
                if result.multi_handedness:
                    handedness = result.multi_handedness[0].classification[0].label
                raw = [coordinate for point in hand.landmark for coordinate in (point.x, point.y, point.z)]
                sid = session_id(row["source_label"], row["user_id"], sessions)
                writer.writerow(
                    [sid, "none", handedness, float(index)] + raw
                )
                row["session_id"] = sid
                row["extracted_handedness"] = handedness
                row["landmark_status"] = "saved"
                counts[row["source_label"]] += 1
    finally:
        hands.close()
    return counts, failures, sessions


def main():
    args = build_parser().parse_args()
    if args.per_class <= 0:
        raise ValueError("--per-class must be positive.")
    with zipfile.ZipFile(str(args.archive)) as source:
        names = source.namelist()
        parquet_member = find_member(names, "annotations_df.parquet")
        temporary = args.archive.parent / "annotations_df.parquet"
        with source.open(parquet_member) as input_file, temporary.open("wb") as output_file:
            shutil.copyfileobj(input_file, output_file)
    try:
        annotations = normalize_annotations(pd.read_parquet(temporary))
    finally:
        temporary.unlink(missing_ok=True)
    selected = subject_stratified_sample(annotations, set(args.classes), args.per_class)
    extract_selected(args.archive, selected, args.selected_dir)
    counts, failures, sessions = extract_landmarks(selected, args.output)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "image_id",
        "source_label",
        "user_id",
        "leading_hand",
        "selected_path",
        "session_id",
        "extracted_handedness",
        "landmark_status",
    ]
    with args.manifest.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)
    summary = {
        "source": "cj-mills/hagrid-sample-30k-384p",
        "source_license": "CC BY-SA 4.0",
        "archive_sha256": sha256(args.archive),
        "seed": SEED,
        "requested_per_class": args.per_class,
        "classes": args.classes,
        "selected_images": len(selected),
        "saved_landmarks": sum(counts.values()),
        "saved_by_source_class": dict(counts),
        "failures": {"{}:{}".format(*key): value for key, value in failures.items()},
        "subject_group_sessions": len(sessions),
        "output_label": "none",
        "runtime_note": "Laptop MediaPipe landmarks; separate experiment, not Nano-shift correction.",
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
