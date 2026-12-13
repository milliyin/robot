"""Train and evaluate the hand-gesture classifier by recording session."""

import argparse
import csv
import importlib.util
import json
import random
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model import GestureClassifierModel
from .preprocessing import normalize


SEED = 42
LABELS = ["Open Palm", "Fist", "none"]
INPUT_DIM = 63
LANDMARK_COLUMNS = [
    f"{axis}{index}" for index in range(21) for axis in ("x", "y", "z")
]


def seed_everything() -> None:
    """Seed Python, NumPy, and PyTorch reproducibly."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the gesture classifier.")
    parser.add_argument("--data", type=Path, default=Path("data/gesture_dataset.csv"))
    parser.add_argument("--test-data", type=Path, default=Path("data/test_session.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--augment", action="store_true")
    return parser


def load_rows(path: Path) -> List[dict]:
    """Load and validate raw landmark rows from a collector CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset does not exist: {path}")
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"session_id", "label", "handedness", "timestamp", *LANDMARK_COLUMNS}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Dataset has unexpected columns: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Dataset is empty: {path}")
    unknown_labels = sorted({row["label"] for row in rows} - set(LABELS))
    if unknown_labels:
        raise ValueError(f"Unknown labels in {path}: {unknown_labels}")
    return rows


def row_fingerprint(row: dict) -> Tuple[str, ...]:
    """Identify an original captured frame independently of its session ID."""
    return tuple(row[column] for column in ["label", "handedness", "timestamp", *LANDMARK_COLUMNS])


def rows_to_arrays(rows: Sequence[dict]) -> Tuple[np.ndarray, np.ndarray]:
    features = []
    targets = []
    for row in rows:
        raw = np.array([float(row[column]) for column in LANDMARK_COLUMNS], dtype=np.float32)
        features.append(normalize(raw.reshape(21, 3), row["handedness"]))
        targets.append(LABELS.index(row["label"]))
    return np.stack(features), np.asarray(targets, dtype=np.int64)


def augment_batch(features: torch.Tensor) -> torch.Tensor:
    """Apply light rotation, scale, and Gaussian jitter to normalized landmarks."""
    points = features.reshape(-1, 21, 3).clone()
    angles = torch.empty(len(points), device=points.device).uniform_(-15.0, 15.0)
    angles = torch.deg2rad(angles)
    cosines = torch.cos(angles)
    sines = torch.sin(angles)
    x_values = points[:, :, 0].clone()
    y_values = points[:, :, 1].clone()
    points[:, :, 0] = cosines[:, None] * x_values - sines[:, None] * y_values
    points[:, :, 1] = sines[:, None] * x_values + cosines[:, None] * y_values
    scales = torch.empty(len(points), 1, 1, device=points.device).uniform_(0.9, 1.1)
    points *= scales
    points += torch.randn_like(points) * 0.01
    points[:, 0] = 0.0
    return points.reshape(-1, INPUT_DIM)


def class_weights(targets: np.ndarray, device: torch.device) -> torch.Tensor:
    counts = np.bincount(targets, minlength=len(LABELS)).astype(np.float32)
    if np.any(counts == 0):
        missing = [LABELS[index] for index, count in enumerate(counts) if count == 0]
        raise ValueError(f"Training split is missing classes: {missing}")
    weights = len(targets) / (len(LABELS) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def predict(model, features: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(features).to(device)
        return model(tensor).argmax(dim=1).cpu().numpy()


def evaluate(model, features, targets, device) -> Dict[str, object]:
    predictions = predict(model, features, device)
    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=list(range(len(LABELS)))
        ).tolist(),
    }


def save_confusion_matrix(values: Sequence[Sequence[int]], path: Path) -> None:
    matrix = np.asarray(values)
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(xticks=range(len(LABELS)), yticks=range(len(LABELS)))
    axis.set_xticklabels(LABELS, rotation=30, ha="right")
    axis.set_yticklabels(LABELS)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    for row_index in range(len(LABELS)):
        for column_index in range(len(LABELS)):
            axis.text(column_index, row_index, str(matrix[row_index, column_index]), ha="center", va="center")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def train_with_validation(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    validation_features: np.ndarray,
    validation_targets: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    augment: bool,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Train with early stopping and return the best weights and epoch."""
    seed_everything()
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_features), torch.from_numpy(train_targets)),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    model = GestureClassifierModel(INPUT_DIM, len(LABELS)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_targets, device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    validation_tensor = torch.from_numpy(validation_features).to(device)
    validation_target_tensor = torch.from_numpy(validation_targets).to(device)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            if augment:
                batch_features = augment_batch(batch_features)
            optimizer.zero_grad()
            loss = criterion(model(batch_features), batch_targets)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(
                criterion(model(validation_tensor), validation_target_tensor).item()
            )
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= 10:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce model weights.")
    return best_state, best_epoch


def train_fixed_epochs(
    features: np.ndarray,
    targets: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    augment: bool,
) -> Dict[str, torch.Tensor]:
    """Train the final model for a CV-selected number of epochs."""
    seed_everything()
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(features), torch.from_numpy(targets)),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    model = GestureClassifierModel(INPUT_DIM, len(LABELS)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(targets, device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        model.train()
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            if augment:
                batch_features = augment_batch(batch_features)
            optimizer.zero_grad()
            loss = criterion(model(batch_features), batch_targets)
            loss.backward()
            optimizer.step()
    return {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }


def summarize_folds(folds: Sequence[Dict[str, object]]) -> Dict[str, object]:
    accuracies = [float(fold["accuracy"]) for fold in folds]
    macro_f1_values = [float(fold["macro_f1"]) for fold in folds]
    matrices = np.asarray([fold["confusion_matrix"] for fold in folds], dtype=np.float64)
    return {
        "folds": list(folds),
        "accuracy_mean": float(statistics.mean(accuracies)),
        "accuracy_std": float(statistics.pstdev(accuracies)),
        "macro_f1_mean": float(statistics.mean(macro_f1_values)),
        "macro_f1_std": float(statistics.pstdev(macro_f1_values)),
        "mean_confusion_matrix": matrices.mean(axis=0).tolist(),
    }


def evaluate_rule_based(rows: Sequence[dict]) -> Dict[str, object]:
    """Evaluate the existing rule-based classifier without modifying it."""
    classifier_path = Path(__file__).resolve().parents[2] / "gesture" / "gesture_classifier.py"
    specification = importlib.util.spec_from_file_location(
        "existing_gesture_classifier", classifier_path
    )
    if specification is None or specification.loader is None:
        raise RuntimeError(f"Could not load rule-based classifier: {classifier_path}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    targets = np.asarray([LABELS.index(row["label"]) for row in rows], dtype=np.int64)
    predictions = []
    for row in rows:
        points = [
            (
                float(row[f"x{index}"]),
                float(row[f"y{index}"]),
                float(row[f"z{index}"]),
            )
            for index in range(21)
        ]
        label = module.classify_gesture(points)
        predictions.append(LABELS.index("none" if label == "Unknown" else label))
    predictions_array = np.asarray(predictions, dtype=np.int64)
    report = classification_report(
        targets,
        predictions_array,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(targets, predictions_array)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            targets, predictions_array, labels=list(range(len(LABELS)))
        ).tolist(),
    }


def main() -> int:
    args = build_parser().parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("Epochs and batch size must be positive.")
    seed_everything()

    all_training_rows = load_rows(args.data)
    test_rows = load_rows(args.test_data)
    test_fingerprints = {row_fingerprint(row) for row in test_rows}
    overlap_count = sum(row_fingerprint(row) in test_fingerprints for row in all_training_rows)
    if overlap_count:
        print(
            f"WARNING: excluding {overlap_count} training rows duplicated in the held-out test CSV."
        )
    training_pool = [
        row for row in all_training_rows if row_fingerprint(row) not in test_fingerprints
    ]
    sessions = sorted({int(row["session_id"]) for row in training_pool})
    session_labels = {
        session: {
            row["label"] for row in training_pool if int(row["session_id"]) == session
        }
        for session in sessions
    }
    eligible_sessions = []
    for session in sessions:
        missing = sorted(set(LABELS) - session_labels[session])
        if missing:
            print(
                f"WARNING WARNING WARNING: session {session} cannot be a validation "
                f"fold because it is missing classes: {missing}"
            )
        else:
            eligible_sessions.append(session)
    if not eligible_sessions:
        raise ValueError("No validation session contains all three classes.")
    if len(eligible_sessions) < 2:
        print("WARNING: only one all-class LOSO validation fold is available; CV std is 0.")

    all_features, all_targets = rows_to_arrays(training_pool)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}; eligible validation sessions: {eligible_sessions}")

    cv_results = {}
    states_by_mode = {}
    for augment in (False, True):
        mode = "augment_on" if augment else "augment_off"
        folds = []
        fold_states = []
        for validation_session in eligible_sessions:
            train_indices = np.asarray(
                [
                    index
                    for index, row in enumerate(training_pool)
                    if int(row["session_id"]) != validation_session
                ]
            )
            validation_indices = np.asarray(
                [
                    index
                    for index, row in enumerate(training_pool)
                    if int(row["session_id"]) == validation_session
                ]
            )
            missing_training = sorted(
                set(range(len(LABELS))) - set(all_targets[train_indices].tolist())
            )
            if missing_training:
                print(
                    "WARNING WARNING WARNING: skipping fold because training is missing "
                    f"classes: {[LABELS[index] for index in missing_training]}"
                )
                continue
            state, best_epoch = train_with_validation(
                all_features[train_indices],
                all_targets[train_indices],
                all_features[validation_indices],
                all_targets[validation_indices],
                device,
                args.epochs,
                args.batch_size,
                augment,
            )
            fold_model = GestureClassifierModel(INPUT_DIM, len(LABELS)).to(device)
            fold_model.load_state_dict(state)
            fold_metrics = evaluate(
                fold_model,
                all_features[validation_indices],
                all_targets[validation_indices],
                device,
            )
            macro_f1 = fold_metrics["classification_report"]["macro avg"]["f1-score"]
            folds.append(
                {
                    "validation_session": validation_session,
                    "best_epoch": best_epoch,
                    "accuracy": fold_metrics["accuracy"],
                    "macro_f1": macro_f1,
                    "confusion_matrix": fold_metrics["confusion_matrix"],
                }
            )
            fold_states.append((state, best_epoch))
            print(
                f"{mode} fold session {validation_session}: accuracy={fold_metrics['accuracy']:.6f}, "
                f"macro_f1={macro_f1:.6f}, best_epoch={best_epoch}"
            )
        if not folds:
            raise ValueError(f"No valid folds completed for {mode}.")
        cv_results[mode] = summarize_folds(folds)
        states_by_mode[mode] = fold_states
        summary = cv_results[mode]
        print(
            f"{mode}: accuracy={summary['accuracy_mean']:.6f} +/- {summary['accuracy_std']:.6f}, "
            f"macro_f1={summary['macro_f1_mean']:.6f} +/- {summary['macro_f1_std']:.6f}"
        )

    selected_mode = max(
        cv_results,
        key=lambda mode: (
            cv_results[mode]["macro_f1_mean"],
            cv_results[mode]["accuracy_mean"],
        ),
    )
    selected_augment = selected_mode == "augment_on"
    selected_epochs = max(
        1,
        round(
            statistics.median(
                fold["best_epoch"] for fold in cv_results[selected_mode]["folds"]
            )
        ),
    )
    print(
        f"Selected by CV only: {selected_mode}, final training epochs={selected_epochs}"
    )
    best_state = train_fixed_epochs(
        all_features,
        all_targets,
        device,
        selected_epochs,
        args.batch_size,
        selected_augment,
    )
    model = GestureClassifierModel(INPUT_DIM, len(LABELS)).to(device)
    model.load_state_dict(best_state)
    train_metrics = evaluate(model, all_features, all_targets, device)

    print("FINAL HELD-OUT TEST EVALUATION: these test sessions have now been viewed.")
    test_features, test_targets = rows_to_arrays(test_rows)
    test_metrics = evaluate(model, test_features, test_targets, device)
    rule_based_metrics = evaluate_rule_based(test_rows)
    metrics = {
        "train": train_metrics,
        "test": test_metrics,
        "rule_based_test": rule_based_metrics,
        "test_viewed": True,
        "fresh_test_session_required": True,
    }
    gap = float(train_metrics["accuracy"]) - float(test_metrics["accuracy"])
    if gap > 0.10:
        print(f"WARNING: train accuracy exceeds held-out accuracy by {gap:.1%}.")

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.models_dir / "gesture_classifier.pth")
    metadata = {
        "labels": LABELS,
        "input_dim": INPUT_DIM,
        "normalization": {
            "wrist_origin": 0,
            "scale_landmark_pair": [0, 9],
            "mirror_left": True,
        },
        "torch_version": torch.__version__,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "training_sessions": sessions,
        "cv_validation_sessions": eligible_sessions,
        "selected_cv_mode": selected_mode,
        "selected_epochs": selected_epochs,
        "excluded_test_overlap_rows": overlap_count,
        "final_test_metrics": test_metrics,
    }
    with (args.models_dir / "metadata.json").open("w", encoding="utf-8") as output:
        json.dump(metadata, output, indent=2)
    with (args.results_dir / "metrics.json").open("w", encoding="utf-8") as output:
        json.dump(metrics, output, indent=2)
    cv_results["selected_mode"] = selected_mode
    cv_results["selected_epochs"] = selected_epochs
    with (args.results_dir / "cv_metrics.json").open("w", encoding="utf-8") as output:
        json.dump(cv_results, output, indent=2)
    save_confusion_matrix(
        cv_results[selected_mode]["mean_confusion_matrix"],
        args.results_dir / "cv_confusion_matrix.png",
    )
    save_confusion_matrix(test_metrics["confusion_matrix"], args.results_dir / "confusion_matrix.png")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
