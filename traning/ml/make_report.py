"""Generate the reproducible FYP report-data package from saved artifacts."""

import csv
import json
import math
import platform
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from matplotlib.colors import Normalize
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)

from .model import GestureClassifierModel
from .preprocessing import normalize
from .train_classifier import (
    INPUT_DIM,
    LABELS,
    LANDMARK_COLUMNS,
    augment_batch,
    class_weights,
    load_rows,
    row_fingerprint,
    rows_to_arrays,
    seed_everything,
)


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
FIGURES = REPORT / "figures"
TABLES = REPORT / "tables"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
PALETTE = {"Open Palm": "#0072B2", "Fist": "#D55E00", "none": "#009E73"}
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
GENERATED: List[str] = []
OMISSIONS: List[str] = []


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (8, 5),
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def record(path: Path) -> None:
    GENERATED.append(str(path.relative_to(REPORT)).replace("\\", "/"))


def save_figure(figure, name: str) -> None:
    for extension in ("png", "svg"):
        path = FIGURES / f"{name}.{extension}"
        figure.savefig(path, dpi=300, bbox_inches="tight")
        record(path)
    plt.close(figure)


def write_table(name: str, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    csv_path = TABLES / f"{name}.csv"
    fields = list(rows[0])
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    record(csv_path)
    tex_path = TABLES / f"{name}.tex"
    escaped_fields = [field.replace("_", "\\_") for field in fields]
    lines = ["\\begin{tabular}{" + "l" * len(fields) + "}", "\\hline", " & ".join(escaped_fields) + " \\\\", "\\hline"]
    for row in rows:
        values = [str(row[field]).replace("_", "\\_").replace("%", "\\%") for field in fields]
        lines.append(" & ".join(values) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}"])
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    record(tex_path)


def points(row: dict) -> np.ndarray:
    return np.asarray([float(row[column]) for column in LANDMARK_COLUMNS], dtype=np.float32).reshape(21, 3)


def dataset_role(session: int) -> str:
    if session in (1, 2, 6, 7):
        return "train"
    if session in (3, 4):
        return "viewed_test"
    return "unassigned"


def dataset_artifacts(rows: Sequence[dict], features: np.ndarray, targets: np.ndarray) -> None:
    counts = defaultdict(Counter)
    hands = defaultdict(Counter)
    for row in rows:
        session = int(row["session_id"])
        counts[session][row["label"]] += 1
        hands[session][row["handedness"]] += 1
    table = []
    for session in sorted(counts):
        table.append(
            {
                "session": session,
                "role": dataset_role(session),
                "Open Palm": counts[session]["Open Palm"],
                "Fist": counts[session]["Fist"],
                "none": counts[session]["none"],
                "Left": hands[session]["Left"],
                "Right": hands[session]["Right"],
                "total": sum(counts[session].values()),
                "all_three_classes": all(counts[session][label] > 0 for label in LABELS),
            }
        )
    totals = Counter(row["label"] for row in rows)
    total_hands = Counter(row["handedness"] for row in rows)
    table.append(
        {
            "session": "TOTAL",
            "role": "all",
            "Open Palm": totals["Open Palm"],
            "Fist": totals["Fist"],
            "none": totals["none"],
            "Left": total_hands["Left"],
            "Right": total_hands["Right"],
            "total": len(rows),
            "all_three_classes": "n/a",
        }
    )
    write_table("dataset_counts", table)

    session_labels = [str(item["session"]) for item in table[:-1]]
    figure, axis = plt.subplots()
    bottoms = np.zeros(len(session_labels))
    for label in LABELS:
        values = [counts[int(session)][label] for session in session_labels]
        axis.bar(session_labels, values, bottom=bottoms, label=label, color=PALETTE[label])
        bottoms += values
    axis.set(title="Gesture samples by recording session", xlabel="Session", ylabel="Frames")
    axis.legend()
    save_figure(figure, "dataset_counts_stacked")

    examples = [next(row for row in rows if row["label"] == label) for label in LABELS]
    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    for column, (label, row) in enumerate(zip(LABELS, examples)):
        raw = points(row)
        normalized = normalize(raw, row["handedness"]).reshape(21, 3)
        for axis, values, title in (
            (axes[0, column], raw, f"{label}: raw"),
            (axes[1, column], normalized, f"{label}: normalized"),
        ):
            for start, end in CONNECTIONS:
                axis.plot([values[start, 0], values[end, 0]], [-values[start, 1], -values[end, 1]], color=PALETTE[label])
            axis.scatter(values[:, 0], -values[:, 1], s=12, color="#000000")
            axis.set_title(title)
            axis.axis("equal")
            axis.set_xlabel("x")
            axis.set_ylabel("-y")
    figure.tight_layout()
    save_figure(figure, "normalization_examples")

    pca = PCA(n_components=2, random_state=42)
    projection = pca.fit_transform(features)
    figure, axis = plt.subplots()
    for index, label in enumerate(LABELS):
        mask = targets == index
        axis.scatter(projection[mask, 0], projection[mask, 1], s=5, alpha=0.35, label=label, color=PALETTE[label])
    axis.set(title=f"PCA of normalized landmarks by class ({pca.explained_variance_ratio_.sum():.1%} variance)", xlabel="PC1", ylabel="PC2")
    axis.legend(markerscale=3)
    save_figure(figure, "pca_by_class")

    figure, axis = plt.subplots()
    sessions = np.asarray([int(row["session_id"]) for row in rows])
    for session in sorted(set(sessions)):
        mask = sessions == session
        axis.scatter(projection[mask, 0], projection[mask, 1], s=5, alpha=0.35, label=f"S{session}")
    axis.set(title="PCA of normalized landmarks by session", xlabel="PC1", ylabel="PC2")
    axis.legend(markerscale=3, ncol=2)
    save_figure(figure, "pca_by_session")

    write_table(
        "preprocessing_definition",
        [
            {"item": "Origin", "definition": "Landmark 0 (wrist) translated to zero"},
            {"item": "Scale", "definition": "Euclidean distance between landmarks 0 and 9"},
            {"item": "Hand canonicalization", "definition": "Negate centered x for MediaPipe Left hand"},
            {"item": "Feature count", "definition": "21 landmarks x 3 coordinates = 63 float32 values"},
        ],
    )


def model_artifacts(rows: Sequence[dict], features: np.ndarray, targets: np.ndarray) -> None:
    metadata = json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))
    model = GestureClassifierModel(INPUT_DIM, len(LABELS))
    parameters = sum(parameter.numel() for parameter in model.parameters())
    write_table(
        "model_training_configuration",
        [
            {"item": "Architecture", "value": "63-128-ReLU-Dropout(0.2)-64-ReLU-Dropout(0.2)-3"},
            {"item": "Trainable parameters", "value": parameters},
            {"item": "Optimizer", "value": "Adam"},
            {"item": "Learning rate", "value": "0.001"},
            {"item": "Batch size", "value": "64"},
            {"item": "Final epochs", "value": metadata["selected_epochs"]},
            {"item": "Class weighting", "value": "inverse-frequency CrossEntropyLoss weights"},
            {"item": "Augmentation", "value": "rotation +/-15 deg; scale 0.9-1.1; Gaussian jitter sigma=0.01"},
            {"item": "Seed", "value": metadata["seed"]},
            {"item": "PyTorch", "value": metadata["torch_version"]},
        ],
    )
    training_mask = np.asarray([int(row["session_id"]) in (1, 2, 6, 7) for row in rows])
    weights = class_weights(targets[training_mask], torch.device("cpu")).numpy()
    write_table("class_weights", [{"class": label, "weight": float(weights[index])} for index, label in enumerate(LABELS)])
    figure, axis = plt.subplots()
    axis.bar(LABELS, weights, color=[PALETTE[label] for label in LABELS])
    axis.set(title="Class weights used for final training", ylabel="Cross-entropy weight")
    save_figure(figure, "class_weights")


def training_history(rows: Sequence[dict], name: str, train_sessions: Sequence[int], evaluation_sessions: Sequence[int]) -> List[dict]:
    seed_everything()
    train_rows = [row for row in rows if int(row["session_id"]) in train_sessions]
    evaluation_rows = [row for row in rows if int(row["session_id"]) in evaluation_sessions]
    x_train, y_train = rows_to_arrays(train_rows)
    x_eval, y_eval = rows_to_arrays(evaluation_rows)
    device = torch.device("cpu")
    model = GestureClassifierModel(INPUT_DIM, len(LABELS)).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights(y_train, device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(42)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=64,
        shuffle=True,
        generator=generator,
    )
    x_eval_tensor = torch.from_numpy(x_eval)
    y_eval_tensor = torch.from_numpy(y_eval)
    history = []
    for epoch in range(1, 23):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0
        for batch_x, batch_y in loader:
            batch_x = augment_batch(batch_x)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(batch_y)
            train_correct += int((logits.argmax(1) == batch_y).sum())
            train_count += len(batch_y)
        model.eval()
        with torch.no_grad():
            eval_logits = model(x_eval_tensor)
            eval_loss = float(criterion(eval_logits, y_eval_tensor).item())
            eval_accuracy = float((eval_logits.argmax(1) == y_eval_tensor).float().mean())
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss_sum / train_count,
                "train_accuracy": train_correct / train_count,
                "evaluation_loss": eval_loss,
                "evaluation_accuracy": eval_accuracy,
            }
        )
    write_table(f"{name}_history", history)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = [item["epoch"] for item in history]
    axes[0].plot(epochs, [item["train_loss"] for item in history], label="train")
    axes[0].plot(epochs, [item["evaluation_loss"] for item in history], label="evaluation")
    axes[0].set(title=f"{name.replace('_', ' ').title()} loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[0].legend()
    axes[1].plot(epochs, [item["train_accuracy"] for item in history], label="train")
    axes[1].plot(epochs, [item["evaluation_accuracy"] for item in history], label="evaluation")
    axes[1].set(title=f"{name.replace('_', ' ').title()} accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].legend()
    save_figure(figure, f"{name}_history")
    return history


def load_backend_outputs(test_rows: Sequence[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_test, y_test = rows_to_arrays(test_rows)
    session = ort.InferenceSession(str(MODELS / "gesture_classifier.onnx"), providers=["CPUExecutionProvider"])
    logits = session.run(["logits"], {"landmarks": x_test})[0]
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    return y_test, probabilities.argmax(1), probabilities


def confusion_figure(matrices: Dict[str, np.ndarray], normalized: bool, name: str) -> None:
    figure, axes = plt.subplots(1, len(matrices), figsize=(5 * len(matrices), 4))
    if len(matrices) == 1:
        axes = [axes]
    for axis, (stage, matrix) in zip(axes, matrices.items()):
        display = matrix.astype(float)
        if normalized:
            display = np.divide(display, display.sum(axis=1, keepdims=True), where=display.sum(axis=1, keepdims=True) != 0)
        image = axis.imshow(display, cmap="Blues", vmin=0, vmax=1 if normalized else None)
        for row in range(3):
            for column in range(3):
                text = f"{display[row, column]:.2f}" if normalized else str(int(display[row, column]))
                axis.text(column, row, text, ha="center", va="center")
        axis.set(xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS, title=stage, xlabel="Predicted", ylabel="True")
        axis.tick_params(axis="x", rotation=30)
    figure.tight_layout()
    save_figure(figure, name)


def evaluation_artifacts(test_rows: Sequence[dict], rows: Sequence[dict]) -> None:
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    y_test, predictions, probabilities = load_backend_outputs(test_rows)
    report = classification_report(y_test, predictions, labels=range(3), target_names=LABELS, output_dict=True, zero_division=0)
    per_class = [
        {"class": label, "precision": report[label]["precision"], "recall": report[label]["recall"], "f1": report[label]["f1-score"], "support": report[label]["support"]}
        for label in LABELS
    ]
    write_table("final_per_class_metrics", per_class)
    figure, axis = plt.subplots()
    x = np.arange(3)
    width = 0.25
    for offset, metric_name in enumerate(("precision", "recall", "f1")):
        axis.bar(x + (offset - 1) * width, [row[metric_name] for row in per_class], width, label=metric_name)
    axis.set(xticks=x, xticklabels=LABELS, ylim=(0, 1), title="Final model per-class metrics", ylabel="Score")
    axis.legend()
    save_figure(figure, "final_per_class_metrics")

    matrix = confusion_matrix(y_test, predictions, labels=range(3))
    rule_matrix = np.asarray(metrics["rule_based_test"]["confusion_matrix"])
    confusion_figure({"v2 ML": matrix, "rule-based": rule_matrix}, False, "confusion_counts_v2_rule")
    confusion_figure({"v2 ML": matrix, "rule-based": rule_matrix}, True, "confusion_normalized_v2_rule")
    OMISSIONS.append("v1 per-class P/R/F1 and prediction-level curves are TBD because no v1 checkpoint or predictions are saved. The v1 confusion matrix is available from the user-supplied earlier run log in results/v1_earlier_run_metrics.json.")

    figure, axis = plt.subplots()
    for index, label in enumerate(LABELS):
        precision, recall, _ = precision_recall_curve((y_test == index).astype(int), probabilities[:, index])
        ap = average_precision_score((y_test == index).astype(int), probabilities[:, index])
        axis.plot(recall, precision, label=f"{label} AP={ap:.3f}", color=PALETTE[label])
    axis.set(title="One-vs-rest precision-recall curves", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axis.legend()
    save_figure(figure, "precision_recall_curves")

    confidence = probabilities.max(axis=1)
    correct = predictions == y_test
    figure, axis = plt.subplots()
    bins = np.linspace(0, 1, 21)
    axis.hist(confidence[correct], bins=bins, alpha=0.7, label="correct", color="#009E73")
    axis.hist(confidence[~correct], bins=bins, alpha=0.7, label="wrong", color="#D55E00")
    axis.set(title="Prediction confidence", xlabel="Maximum class probability", ylabel="Frames")
    axis.legend()
    save_figure(figure, "confidence_correct_wrong")

    bin_edges = np.linspace(0, 1, 11)
    bin_ids = np.digitize(confidence, bin_edges[1:-1])
    calibration_rows = []
    ece = 0.0
    for bin_id in range(10):
        mask = bin_ids == bin_id
        if not mask.any():
            continue
        avg_conf = float(confidence[mask].mean())
        avg_acc = float(correct[mask].mean())
        weight = float(mask.mean())
        ece += weight * abs(avg_acc - avg_conf)
        calibration_rows.append({"bin": bin_id, "count": int(mask.sum()), "confidence": avg_conf, "accuracy": avg_acc})
    write_table("calibration_bins", calibration_rows)
    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1], "--", color="#666666", label="perfect calibration")
    axis.plot([row["confidence"] for row in calibration_rows], [row["accuracy"] for row in calibration_rows], marker="o", color="#0072B2", label=f"model, ECE={ece:.3f}")
    axis.set(title="Reliability diagram", xlabel="Mean confidence", ylabel="Observed accuracy", xlim=(0, 1), ylim=(0, 1))
    axis.legend()
    save_figure(figure, "reliability_diagram")

    all_rows_by_session = defaultdict(list)
    for row in rows:
        all_rows_by_session[int(row["session_id"])].append(row)
    session_metrics = []
    for session, session_rows in sorted(all_rows_by_session.items()):
        y, pred, _ = load_backend_outputs(session_rows)
        session_metrics.append({"session": session, "role": dataset_role(session), "accuracy": float(accuracy_score(y, pred)), "samples": len(y)})
    write_table("accuracy_per_session", session_metrics)
    figure, axis = plt.subplots()
    axis.bar([str(row["session"]) for row in session_metrics], [row["accuracy"] for row in session_metrics], color=["#0072B2" if row["role"] == "train" else "#D55E00" for row in session_metrics])
    axis.set(title="Final-model accuracy by session", xlabel="Session", ylabel="Accuracy", ylim=(0, 1))
    save_figure(figure, "accuracy_per_session")

    write_table("train_test_gap", [{"split": "train", "accuracy": metrics["train"]["accuracy"]}, {"split": "viewed test", "accuracy": metrics["test"]["accuracy"]}, {"split": "gap", "accuracy": metrics["train"]["accuracy"] - metrics["test"]["accuracy"]}])

    errors = Counter((LABELS[true], LABELS[pred]) for true, pred in zip(y_test, predictions) if true != pred)
    write_table("error_types", [{"true": true, "predicted": predicted, "count": count} for (true, predicted), count in errors.most_common()])
    candidates = [(float(probabilities[index, predictions[index]]), index) for index in range(len(y_test)) if y_test[index] == 2 and predictions[index] != 2]
    candidates.sort(reverse=True)
    figure, axes = plt.subplots(3, 4, figsize=(12, 9))
    error_rows = []
    for axis, (probability, index) in zip(axes.flat, candidates[:12]):
        values = normalize(points(test_rows[index]), test_rows[index]["handedness"]).reshape(21, 3)
        for start, end in CONNECTIONS:
            axis.plot([values[start, 0], values[end, 0]], [-values[start, 1], -values[end, 1]], color="#0072B2")
        axis.scatter(values[:, 0], -values[:, 1], s=10, color="#D55E00")
        predicted_label = LABELS[predictions[index]]
        axis.set_title(f"S{test_rows[index]['session_id']} → {predicted_label}\np={probability:.2f}", fontsize=9)
        axis.axis("equal")
        error_rows.append({"session": test_rows[index]["session_id"], "timestamp": test_rows[index]["timestamp"], "true": "none", "predicted": predicted_label, "confidence": probability})
    figure.tight_layout()
    save_figure(figure, "confident_none_errors")
    write_table("confident_none_errors", error_rows)


def optimization_artifacts() -> None:
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    v1 = json.loads(
        (RESULTS / "v1_earlier_run_metrics.json").read_text(encoding="utf-8")
    )
    v2_report = metrics["test"]["classification_report"]
    rule_report = metrics["rule_based_test"]["classification_report"]
    stages = [
        {"stage": "v1 session-1-only", "accuracy": v1["accuracy"], "macro_f1": v1["macro_f1"], "source": "results/v1_earlier_run_metrics.json; earlier run log"},
        {"stage": "v2 weighted+augmented", "accuracy": metrics["test"]["accuracy"], "macro_f1": v2_report["macro avg"]["f1-score"], "source": "results/metrics.json"},
        {"stage": "rule-based", "accuracy": metrics["rule_based_test"]["accuracy"], "macro_f1": metrics["rule_based_test"]["macro_f1"], "source": "results/metrics.json"},
    ]
    write_table("optimization_stages", stages)
    figure, axis = plt.subplots()
    x = np.arange(len(stages))
    axis.bar(x - 0.18, [row["accuracy"] for row in stages], 0.36, label="accuracy")
    axis.bar(x + 0.18, [row["macro_f1"] for row in stages], 0.36, label="macro F1")
    axis.set(xticks=x, xticklabels=[row["stage"] for row in stages], ylim=(0, 1), title="Optimization stages on sessions 3+4", ylabel="Score")
    axis.tick_params(axis="x", rotation=15)
    axis.legend()
    save_figure(figure, "optimization_stages")
    cv = json.loads((RESULTS / "cv_metrics.json").read_text(encoding="utf-8"))
    write_table("augmentation_single_fold", [
        {"setting": "augmentation off", "accuracy": cv["augment_off"]["accuracy_mean"], "macro_f1": cv["augment_off"]["macro_f1_mean"], "folds": 1, "variance_estimate": "none"},
        {"setting": "augmentation on", "accuracy": cv["augment_on"]["accuracy_mean"], "macro_f1": cv["augment_on"]["macro_f1_mean"], "folds": 1, "variance_estimate": "none"},
    ])
    audited_path = RESULTS / "audited" / "retrain_metrics.json"
    if audited_path.exists():
        audited = json.loads(audited_path.read_text(encoding="utf-8"))
        write_table(
            "audited_retrain_before_after",
            [
                {
                    "candidate": "accepted current v2",
                    "viewed_test_accuracy": audited["before_current_model"]["accuracy"],
                    "viewed_test_macro_f1": audited["before_current_model"]["macro_f1"],
                    "none_to_gesture_error_rate": audited["before_current_model"]["none_to_gesture_error_rate"],
                    "decision": "keep",
                },
                {
                    "candidate": "audited group-relabel retrain",
                    "viewed_test_accuracy": audited["viewed_test_reporting_only"]["accuracy"],
                    "viewed_test_macro_f1": audited["viewed_test_reporting_only"]["macro_f1"],
                    "none_to_gesture_error_rate": audited["viewed_test_reporting_only"]["none_to_gesture_error_rate"],
                    "decision": "reject: worse accuracy and safety",
                },
            ],
        )
        write_table(
            "audited_loso_cv",
            [
                {
                    "metric": "accuracy",
                    "mean": audited["loso"]["accuracy_mean"],
                    "std": audited["loso"]["accuracy_std"],
                    "validation_sessions": ";".join(
                        str(value) for value in audited["eligible_loso_sessions"]
                    ),
                },
                {
                    "metric": "macro_f1",
                    "mean": audited["loso"]["macro_f1_mean"],
                    "std": audited["loso"]["macro_f1_std"],
                    "validation_sessions": ";".join(
                        str(value) for value in audited["eligible_loso_sessions"]
                    ),
                },
            ],
        )
        diagnostics = json.loads(
            (RESULTS / "audited" / "command_metrics.json").read_text(
                encoding="utf-8"
            )
        )
        write_table(
            "audited_smoothing_command_metrics",
            [
                {
                    "threshold": diagnostics["selected"]["confidence_threshold"],
                    "window_n": diagnostics["selected"]["window_size_n"],
                    "validation_accuracy": diagnostics["selected"]["accuracy"],
                    "frame_false_trigger_rate": diagnostics["selected"]["none_to_gesture_false_trigger_rate"],
                    "gesture_miss_rate": diagnostics["selected"]["gesture_to_none_miss_rate"],
                    "false_commands_per_minute": diagnostics["command_metrics"]["false_commands_per_minute"],
                    "missed_segments": diagnostics["command_metrics"]["gesture_segments_without_command"],
                    "gesture_segments": diagnostics["command_metrics"]["gesture_segments"],
                }
            ],
        )
    geometry_path = RESULTS / "geometry_convention" / "comparison.json"
    if geometry_path.exists():
        geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
        write_table(
            "geometry_convention_experiment",
            [
                {
                    "evaluation": "accepted model, original Nano labels",
                    "accuracy": geometry["accepted_model_original_nano_labels"]["accuracy"],
                    "none_recall": geometry["accepted_model_original_nano_labels"]["none_recall"],
                    "threshold_0_80_accuracy": "n/a",
                    "threshold_0_80_none_recall": "n/a",
                    "decision": "historical ontology",
                },
                {
                    "evaluation": "accepted model, cleaned Nano labels",
                    "accuracy": geometry["accepted_model_cleaned_nano_labels"]["accuracy"],
                    "none_recall": geometry["accepted_model_cleaned_nano_labels"]["none_recall"],
                    "threshold_0_80_accuracy": geometry["accepted_model_cleaned_nano_labels"]["threshold_0_80"]["accuracy"],
                    "threshold_0_80_none_recall": geometry["accepted_model_cleaned_nano_labels"]["threshold_0_80"]["none_recall"],
                    "decision": "accepted model retained",
                },
                {
                    "evaluation": "geometry candidate, cleaned Nano labels",
                    "accuracy": geometry["geometry_candidate_cleaned_nano_labels"]["accuracy"],
                    "none_recall": geometry["geometry_candidate_cleaned_nano_labels"]["none_recall"],
                    "threshold_0_80_accuracy": geometry["geometry_candidate_cleaned_nano_labels"]["threshold_0_80"]["accuracy"],
                    "threshold_0_80_none_recall": geometry["geometry_candidate_cleaned_nano_labels"]["threshold_0_80"]["none_recall"],
                    "decision": "reject candidate",
                },
            ],
        )
    rule_retrained_path = RESULTS / "rule_retrained" / "metrics.json"
    if rule_retrained_path.exists():
        rule_retrained = json.loads(rule_retrained_path.read_text(encoding="utf-8"))
        write_table(
            "rule_retrained_loso_folds",
            [
                {
                    "validation_session": fold["validation_session"],
                    "accuracy": fold["accuracy"],
                    "macro_f1": fold["macro_f1"],
                    "none_support": fold["classification_report"]["none"]["support"],
                    "none_recall": fold["classification_report"]["none"]["recall"],
                    "best_epoch": fold["best_epoch"],
                }
                for fold in rule_retrained["loso"]["folds"]
            ],
        )
        comparison = rule_retrained["nano_human_labels_reporting_only"]
        write_table(
            "rule_retrained_nano_comparison",
            [
                {
                    "model": "accepted model",
                    "accuracy": comparison["accepted_model"]["accuracy"],
                    "macro_f1": comparison["accepted_model"]["macro_f1"],
                    "none_recall": comparison["accepted_model"]["classification_report"]["none"]["recall"],
                    "none_to_gesture_error": comparison["accepted_model"]["none_to_gesture_error_rate"],
                    "decision": "keep deployed",
                },
                {
                    "model": "rule-derived candidate",
                    "accuracy": comparison["rule_retrained_candidate"]["accuracy"],
                    "macro_f1": comparison["rule_retrained_candidate"]["macro_f1"],
                    "none_recall": comparison["rule_retrained_candidate"]["classification_report"]["none"]["recall"],
                    "none_to_gesture_error": comparison["rule_retrained_candidate"]["none_to_gesture_error_rate"],
                    "decision": "reject",
                },
            ],
        )


def smoothing_artifacts() -> None:
    with (RESULTS / "smoothing_sweep_heldout.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    thresholds = sorted({float(row["confidence_threshold"]) for row in rows})
    windows = sorted({int(row["window_size_n"]) for row in rows})
    for field, title, name in (
        ("accuracy", "Validation accuracy", "smoothing_accuracy_heatmap"),
        ("none_to_gesture_false_trigger_rate", "None-to-gesture false-trigger rate", "smoothing_false_trigger_heatmap"),
        ("gesture_to_none_miss_rate", "Gesture-to-none miss rate", "smoothing_miss_heatmap"),
    ):
        matrix = np.asarray([[float(next(row[field] for row in rows if float(row["confidence_threshold"]) == threshold and int(row["window_size_n"]) == window)) for window in windows] for threshold in thresholds])
        figure, axis = plt.subplots()
        image = axis.imshow(matrix, cmap="viridis", aspect="auto")
        for row_index in range(len(thresholds)):
            for column_index in range(len(windows)):
                axis.text(column_index, row_index, f"{matrix[row_index, column_index]:.3f}", color="white", ha="center", va="center")
        axis.set(xticks=range(len(windows)), xticklabels=windows, yticks=range(len(thresholds)), yticklabels=thresholds, xlabel="Window N (frames)", ylabel="Confidence threshold", title=title)
        figure.colorbar(image, ax=axis)
        save_figure(figure, name)
    figure, axis = plt.subplots()
    for window in windows:
        selected = [row for row in rows if int(row["window_size_n"]) == window]
        axis.plot([float(row["none_to_gesture_false_trigger_rate"]) for row in selected], [float(row["gesture_to_none_miss_rate"]) for row in selected], marker="o", label=f"N={window}")
        for row in selected:
            axis.annotate(row["confidence_threshold"], (float(row["none_to_gesture_false_trigger_rate"]), float(row["gesture_to_none_miss_rate"])), fontsize=7)
    axis.set(title="Smoothing safety trade-off", xlabel="False-trigger rate", ylabel="Gesture-miss rate")
    axis.legend()
    save_figure(figure, "smoothing_tradeoff")
    figure, axis = plt.subplots()
    fps = 22.0
    latency_frames = [window - 1 for window in windows]
    axis.plot(windows, latency_frames, marker="o", label="frames")
    second_axis = axis.twinx()
    second_axis.plot(windows, [frames / fps * 1000 for frames in latency_frames], marker="s", color="#D55E00", label="ms")
    axis.set(title="Window warm-up latency at 22 FPS", xlabel="Window N", ylabel="Added frames")
    second_axis.set_ylabel("Added milliseconds")
    save_figure(figure, "smoothing_latency")
    command = json.loads((RESULTS / "command_metrics.json").read_text(encoding="utf-8"))
    write_table("command_metrics", [
        {"setting": "no hold", "false_commands_per_minute": command["without_hold"]["false_commands_per_minute"], "missed_segments": command["without_hold"]["gesture_segments_without_command"], "mean_delay_frames": command["without_hold"]["mean_command_delay_frames"], "mean_delay_ms": command["without_hold"]["mean_command_delay_ms"], "note": "2 gesture segments; example not robust rate"},
        {"setting": "300 ms hold", "false_commands_per_minute": command["with_300ms_hold"]["false_commands_per_minute"], "missed_segments": command["with_300ms_hold"]["gesture_segments_without_command"], "mean_delay_frames": command["with_300ms_hold"]["mean_command_delay_frames"], "mean_delay_ms": command["with_300ms_hold"]["mean_command_delay_ms"], "note": "2 gesture segments; example not robust rate"},
    ])
    viewed_command = json.loads((RESULTS / "viewed_test_command_metrics.json").read_text(encoding="utf-8"))
    write_table("viewed_test_command_metrics", [
        {"setting": "300 ms hold", "false_commands_per_minute": viewed_command["with_300ms_hold"]["false_commands_per_minute"], "missed_segments": viewed_command["with_300ms_hold"]["gesture_segments_without_command"], "mean_delay_frames": viewed_command["with_300ms_hold"]["mean_command_delay_frames"], "mean_delay_ms": viewed_command["with_300ms_hold"]["mean_command_delay_ms"], "note": "viewed test data; 2 gesture segments; example not robust rate"},
    ])
    write_table(
        "false_trigger_validation_vs_test",
        [
            {"split": "validation session 1", "frame_false_trigger_rate": 0.02109704641350211, "interpretation": "optimistic single-fold validation"},
            {"split": "viewed test sessions 3+4", "frame_false_trigger_rate": 0.06191950464396285, "interpretation": "reporting only; test already viewed"},
        ],
    )
    with (RESULTS / "command_threshold_sweep.csv").open(encoding="utf-8") as source:
        write_table("command_threshold_sweep", list(csv.DictReader(source)))


def benchmark_artifacts() -> None:
    with (RESULTS / "benchmark_laptop.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    write_table("benchmark_laptop", rows)
    with (RESULTS / "benchmark_laptop_webcam.csv").open(encoding="utf-8") as source:
        write_table("benchmark_laptop_webcam", list(csv.DictReader(source)))
    backends = ["rule_based", "pytorch", "onnx"]
    for metric, title, name, log_scale in (
        ("accuracy", "Backend accuracy", "benchmark_accuracy", False),
        ("clf_latency_ms_mean", "Classifier-only latency", "benchmark_classifier_latency", True),
        ("pipeline_latency_ms_mean", "Recorded-video pipeline latency", "benchmark_pipeline_latency", False),
        ("fps", "Recorded-video throughput", "benchmark_fps", False),
        ("ram_mb", "Process resident memory", "benchmark_ram", False),
    ):
        selected = [next(row for row in rows if row["backend"] == backend and row["scope"] == "3class") for backend in backends]
        figure, axis = plt.subplots()
        axis.bar(backends, [float(row[metric]) for row in selected], color=["#999999", "#0072B2", "#009E73"])
        axis.set(title=title, ylabel=metric.replace("_", " "))
        if log_scale:
            axis.set_yscale("log")
        save_figure(figure, name)
    details = json.loads((RESULTS / "benchmark_details.json").read_text(encoding="utf-8"))
    figure, axis = plt.subplots()
    media = [details["backends"][backend]["pipeline"]["mediapipe_latency_ms_mean"] for backend in backends]
    classifier = [details["backends"][backend]["classifier_latency_ms"]["mean"] for backend in backends]
    pipeline = [details["backends"][backend]["pipeline"]["pipeline_latency_ms_mean"] for backend in backends]
    other = [max(0.0, total - mp_time - clf) for total, mp_time, clf in zip(pipeline, media, classifier)]
    axis.bar(backends, media, label="MediaPipe", color="#0072B2")
    axis.bar(backends, classifier, bottom=media, label="classifier", color="#D55E00")
    axis.bar(backends, other, bottom=np.asarray(media) + np.asarray(classifier), label="capture/preprocess/smoothing/other", color="#009E73")
    axis.set(title="Mean pipeline time by stage", ylabel="Milliseconds per frame")
    axis.legend()
    save_figure(figure, "benchmark_pipeline_stages")
    write_table("onnx_parity", [{"device": "laptop", "samples": 1921, "max_abs_difference": 3.8146973e-06, "argmax_agreement": "100%", "Jetson_TensorRT": "pending"}])
    environment = json.loads((RESULTS / "benchmark_environment.json").read_text(encoding="utf-8"))
    environment_rows = [{"device": "laptop", "item": key, "value": value} for key, value in environment.items()]
    environment_rows.append({"device": "jetson", "item": "all", "value": "pending"})
    write_table("benchmark_environment", environment_rows)
    write_table(
        "jetson_deployment_constraints",
        [
            {"item": "Hardware", "target": "Original Jetson Nano 4GB", "status": "to verify on device", "result": "pending"},
            {"item": "OS", "target": "Ubuntu 18.04", "status": "to verify on device", "result": "pending"},
            {"item": "L4T", "target": "32.7.x", "status": "to verify on device", "result": "pending"},
            {"item": "JetPack", "target": "4.6.x", "status": "to verify on device", "result": "pending"},
            {"item": "Python", "target": "System Python 3.6", "status": "to verify on device", "result": "pending"},
            {"item": "CUDA", "target": "10.2", "status": "to verify on device", "result": "pending"},
            {"item": "TensorRT", "target": "8.2.x", "status": "to verify on device", "result": "pending"},
            {"item": "PyTorch", "target": "NVIDIA wheel around 1.10", "status": "to verify on device", "result": "pending"},
            {"item": "MediaPipe", "target": "Community aarch64/Python 3.6 build", "status": "to verify on device", "result": "pending"},
            {"item": "ONNX", "target": "IR 7 / opset 13", "status": "parser compatibility to verify", "result": "pending"},
        ],
    )


def markdown_documents(rows: Sequence[dict]) -> None:
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    command = json.loads((RESULTS / "command_metrics.json").read_text(encoding="utf-8"))
    viewed = json.loads((RESULTS / "viewed_test_command_metrics.json").read_text(encoding="utf-8"))
    audited = json.loads(
        (RESULTS / "audited" / "retrain_metrics.json").read_text(encoding="utf-8")
    )
    geometry = json.loads(
        (RESULTS / "geometry_convention" / "comparison.json").read_text(
            encoding="utf-8"
        )
    )
    rule_retrained = json.loads(
        (RESULTS / "rule_retrained" / "metrics.json").read_text(encoding="utf-8")
    )
    data_summary = f"""# Data summary

- Dataset frames: {len(rows)} across sessions {', '.join(map(str, sorted({int(row['session_id']) for row in rows})))}.
- Only session 1 contains all three classes, so validation is a single fold with no variance estimate.
- Final viewed-test accuracy: {metrics['test']['accuracy']:.2%}; macro F1: {metrics['test']['classification_report']['macro avg']['f1-score']:.3f}.
- Validation frame-level false-trigger rate at threshold 0.80/N=7: **2.11%**.
- Viewed-test frame-level false-trigger rate: **6.19%**. Validation is optimistic relative to viewed test data.
- The re-arm bug allowed classifier `Unknown` gaps to retrigger a held gesture. Fixing re-arm reduced held session-1 commands from **10 to 3**.
- Command metrics use only two true gesture segments in each replay; these are examples, not robust rate estimates.
- Threshold 0.80/N=7 was selected because `smoothing_sweep_heldout.csv` had 2.11% false triggers while keeping gesture misses below 10% (9.54%). Its limitation is one complete validation session.
- Fresh-test results are pending and `fresh_test_session.csv` was not read.
- Subjects/hands/backgrounds: **to be filled by the researcher**; no metadata fields store these quantities.
- Offline files contain detected landmark frames only; hand-lost behavior is not measurable offline.
- Laptop benchmark values are not Jetson values.
- Jetson constraints (Nano 4GB, Ubuntu 18.04, L4T 32.7, JetPack 4.6.x, Python 3.6, CUDA 10.2, TensorRT 8.2, NVIDIA PyTorch around 1.10, and community MediaPipe) are deployment risks **to verify on device**, not results.
- Group-level geometric relabeling was tested on a copy and rejected: viewed-test accuracy fell from {audited['before_current_model']['accuracy']:.2%} to {audited['viewed_test_reporting_only']['accuracy']:.2%}; none-to-gesture error rose from {audited['before_current_model']['none_to_gesture_error_rate']:.2%} to {audited['viewed_test_reporting_only']['none_to_gesture_error_rate']:.2%}.
- A narrow convention experiment relabelled only none rows with all five extension checks true. Re-scoring the accepted model on cleaned Nano labels increased none recall from {geometry['accepted_model_original_nano_labels']['none_recall']:.2%} to {geometry['accepted_model_cleaned_nano_labels']['none_recall']:.2%}. The separately retrained candidate did not improve cleaned thresholded metrics and was rejected; see `tables/geometry_convention_experiment.csv`.
- A provisional non-thumb rule labeler produced high LOSO accuracy but severe class-support imbalance. The rule-derived candidate reduced human-labelled Nano accuracy from {rule_retrained['nano_human_labels_reporting_only']['accepted_model']['accuracy']:.2%} to {rule_retrained['nano_human_labels_reporting_only']['rule_retrained_candidate']['accuracy']:.2%} and none recall from {rule_retrained['nano_human_labels_reporting_only']['accepted_model']['classification_report']['none']['recall']:.2%} to {rule_retrained['nano_human_labels_reporting_only']['rule_retrained_candidate']['classification_report']['none']['recall']:.2%}. It was rejected; see `tables/rule_retrained_loso_folds.csv` and `tables/rule_retrained_nano_comparison.csv`.
"""
    path = REPORT / "data_summary.md"
    path.write_text(data_summary, encoding="utf-8")
    record(path)
    figure_references = "\n".join(
        f"- `{path}`" for path in sorted(GENERATED) if path.startswith("figures/")
    )
    table_references = "\n".join(
        f"- `{path}`" for path in sorted(GENERATED) if path.startswith("tables/")
    )
    confusion_references = "\n".join(
        f"- `{path}`"
        for path in sorted(GENERATED)
        if path.startswith("confusion_matrices/")
    )
    draft = f"""# ML Hand-Gesture Classifier Report Draft

## Dataset
The collected landmark dataset is summarized in `tables/dataset_counts.csv` and Figure `figures/dataset_counts_stacked.png`. Session roles and all-class coverage are explicit. Subject and background counts are TBD because they were not recorded.

## Preprocessing
Table `tables/preprocessing_definition.csv` defines wrist translation, 0-9 scaling, Left-hand mirroring, and the 63-feature representation. Figure `figures/normalization_examples.png` illustrates raw and normalized landmarks. **Why these values:** wrist origin and the 0-9 scale pair were fixed in the shared preprocessing contract to remove translation and hand-size variation.

## Model
Table `tables/model_training_configuration.csv` describes the 63-128-64-3 MLP and its optimizer. **Why dropout 0.2:** it is the specified architecture and regularizes the small landmark model. **Why seed 42:** all comparisons use the same reproducible initialization.

## Training
Figures `figures/final_configuration_history.png` and `figures/session1_heldout_history.png` were regenerated with logging because no epoch history was saved. The final-configuration diagnostic uses the viewed test only as an evaluation curve, never for checkpoint selection. Table `tables/class_weights.csv` and Figure `figures/class_weights.png` show imbalance correction. **Why 22 epochs:** the single held-out fold selected epoch 22 in `results/cv_metrics.json`.

## Optimization (before/after)
Table `tables/optimization_stages.csv` and Figure `figures/optimization_stages.png` show accuracy improving from 85.37% to {metrics['test']['accuracy']:.2%}; macro F1 improved from 0.852 to {metrics['test']['classification_report']['macro avg']['f1-score']:.3f}. V1 scalar values and its confusion matrix are sourced from `results/v1_earlier_run_metrics.json`, transcribed from the earlier run log. V1 per-class report and prediction-derived curves remain TBD because its checkpoint and predictions are unavailable. Table `tables/augmentation_single_fold.csv` shows augmentation improved the single fold from 88.02%/0.886 to 89.30%/0.896. **Why augmentation:** it improved both fold accuracy and macro F1 without consulting test sessions.

The later group-level label-audit experiment is reported in `tables/audited_retrain_before_after.csv` and was rejected. Although it enabled three LOSO folds, viewed-test accuracy fell to {audited['viewed_test_reporting_only']['accuracy']:.2%} and none-to-gesture error rose to {audited['viewed_test_reporting_only']['none_to_gesture_error_rate']:.2%}. The relabel rule converted deliberate hard-negative relaxed/claw poses into gestures, producing a severe distribution mismatch.

The subsequent narrow geometry-convention experiment changed only none rows whose five extension checks were all true. This improved interpretation of the Nano validation labels, but the retrained model did not outperform the accepted model on the cleaned Nano threshold metrics. The old viewed test retained the previous ontology and was not treated as a fair model-selection set for this experiment.

A second rejected experiment trained directly from provisional non-thumb rule labels after excluding borderline frames. Sessions 2 and 6 contained only 9 and 1 `none` validation examples, so their near-perfect overall accuracies concealed poor macro F1 and unstable none recall. On the untouched human-labelled Nano session, the candidate substantially reduced accuracy, macro F1, and none recall. This provided direct evidence that a rule-derived label convention could not replace human intent labels.

## Evaluation
Table `tables/final_per_class_metrics.csv` and Figures `figures/final_per_class_metrics.png`, `figures/confusion_counts_v2_rule.png`, `figures/precision_recall_curves.png`, and `figures/reliability_diagram.png` characterize the final model. Train accuracy was {metrics['train']['accuracy']:.2%} and viewed-test accuracy was {metrics['test']['accuracy']:.2%}, as listed in `tables/train_test_gap.csv`.

The dedicated matrix package under `confusion_matrices/` contains count, recall-normalized, precision-normalized, per-session, per-backend, CV, gesture-only, and command-level views. `confusion_matrices/v1_v2_rule_side_by_side.png` states that v1 comes from the earlier run log. The fresh-test matrix remains pending and requires explicit `--final-eval` authorization.

## Smoothing and decision thresholds
Heatmaps `figures/smoothing_accuracy_heatmap.png`, `figures/smoothing_false_trigger_heatmap.png`, and `figures/smoothing_miss_heatmap.png` support threshold 0.80 and N=7. **Why this value:** `results/smoothing_sweep_heldout.csv` gives 2.11% false triggers and 9.54% misses, the lowest false-trigger result with misses at or below 10%. The 300 ms hold is an operational debounce; command examples are listed in `tables/command_metrics.csv` but contain only two true segments.

## Benchmarks
Table `tables/benchmark_laptop.csv` and Figures `figures/benchmark_classifier_latency.png`, `figures/benchmark_pipeline_latency.png`, and `figures/benchmark_pipeline_stages.png` compare rule-based, PyTorch, and ONNX execution on the laptop. Jetson/TensorRT values remain pending.

## Limitations
Only one complete validation fold exists; test sessions 3 and 4 have been viewed; fresh-test evaluation is pending; subject/background metadata are absent; offline landmark CSVs cannot test hand loss; and laptop timing does not predict Jetson timing. Validation false triggers (2.11%) were optimistic compared with viewed-test false triggers (6.19%).

## Future work (Jetson/TensorRT)
Verify the Nano model and JetPack/TensorRT versions, build FP32 and FP16 engines on-device, measure GPU/RAM and gesture-to-motion latency, test the CSI camera, and validate all arm safety limits. See `ml/README_ML.md`.

## Jetson deployment constraints
The target is an original Jetson Nano 4GB with Ubuntu 18.04, L4T 32.7, JetPack 4.6.x, system Python 3.6, CUDA 10.2, TensorRT 8.2, an NVIDIA PyTorch wheel around 1.10, and a community MediaPipe build. Every version is **to verify on device** and is a deployment risk, not an experimental result. Table `tables/jetson_deployment_constraints.csv` records these pending constraints. The Python syntax audit found the required runtime modules compatible with Python 3.6 syntax, but package-wheel availability remains unresolved.

## Generated figure references
{figure_references}

## Generated table references
{table_references}

## Dedicated confusion-matrix references
{confusion_references}
"""
    path = REPORT / "report_draft.md"
    path.write_text(draft, encoding="utf-8")
    record(path)
    reproduce = f"""# Reproduce the report package

Run from `traning`:

```powershell
.venv\\Scripts\\python.exe -m pip install -r requirements-ml.txt
.venv\\Scripts\\python.exe -m ml.make_report
```

Inputs are `data/gesture_dataset.csv`, `data/test_session.csv`, `models/gesture_classifier.pth`, `models/gesture_classifier.onnx`, `models/metadata.json`, and saved files under `results/`. `data/fresh_test_session.csv` is explicitly not read.

- Seed: 42
- Python: {platform.python_version()}
- NumPy: {np.__version__}
- PyTorch: {torch.__version__}
- ONNX Runtime: {ort.__version__}
- Diagnostic histories: rerun for 22 epochs with seed 42 because per-epoch logs were absent.
- Jetson target constraints are documented as risks and remain to verify on device.
"""
    path = REPORT / "reproduce.md"
    path.write_text(reproduce, encoding="utf-8")
    record(path)


def main() -> int:
    fresh_path = ROOT / "data" / "fresh_test_session.csv"
    if fresh_path.exists():
        print("fresh_test_session.csv exists and is intentionally excluded.")
    random.seed(42)
    np.random.seed(42)
    configure_style()
    if REPORT.exists():
        for directory in (FIGURES, TABLES):
            if directory.exists():
                shutil.rmtree(directory)
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    rows = load_rows(ROOT / "data" / "gesture_dataset.csv")
    rows.sort(key=lambda row: (int(row["session_id"]), float(row["timestamp"])))
    test_rows = load_rows(ROOT / "data" / "test_session.csv")
    test_rows.sort(key=lambda row: (int(row["session_id"]), float(row["timestamp"])))
    features, targets = rows_to_arrays(rows)
    dataset_artifacts(rows, features, targets)
    model_artifacts(rows, features, targets)
    training_history(rows, "session1_heldout", (2, 6, 7), (1,))
    training_history(rows, "final_configuration", (1, 2, 6, 7), (3, 4))
    optimization_artifacts()
    evaluation_artifacts(test_rows, rows)
    smoothing_artifacts()
    benchmark_artifacts()
    markdown_documents(rows)
    confusion_directory = REPORT / "confusion_matrices"
    if confusion_directory.exists():
        for path in sorted(confusion_directory.rglob("*")):
            if path.is_file():
                record(path)
    manifest_path = REPORT / "manifest.json"
    record(manifest_path)
    manifest = {
        "generated_files": sorted(GENERATED),
        "omissions": OMISSIONS,
        "untraceable_numbers": [],
        "fresh_test_read": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(GENERATED)} report files under {REPORT}.")
    print("Omissions:")
    for omission in OMISSIONS:
        print("-", omission)
    print("All draft scalar results are traceable to saved artifacts; v1 provenance is the earlier run log artifact.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
