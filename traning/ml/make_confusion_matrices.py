"""Generate the dedicated confusion-matrix report package."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from sklearn.metrics import accuracy_score, confusion_matrix

from .benchmark_models import RuleBasedBackend
from .command_gate import GestureCommandGate
from .ml_classifier import MLClassifier
from .onnx_classifier import OnnxClassifier
from .smoothing import GestureSmoother
from .train_classifier import LABELS, LANDMARK_COLUMNS, load_rows, rows_to_arrays


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
OUTPUT = REPORT / "confusion_matrices"
CLASS_LABELS = ["Open Palm", "Fist", "none"]
COMMAND_LABELS = ["pickup", "drop", "no command"]


def build_parser():
    parser = argparse.ArgumentParser(description="Generate all report confusion matrices.")
    parser.add_argument("--final-eval", action="store_true")
    parser.add_argument("--fresh-data", type=Path, default=Path("data/fresh_test_session.csv"))
    return parser


def safe_name(name):
    return name.lower().replace(" ", "_").replace("/", "_").replace("+", "plus")


def normalize_rows(matrix):
    totals = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals != 0)


def normalize_columns(matrix):
    totals = matrix.sum(axis=0, keepdims=True)
    return np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals != 0)


def matrix_table(name, matrix, row_labels, column_labels, normalization="counts"):
    csv_path = OUTPUT / (safe_name(name) + ".csv")
    tex_path = OUTPUT / (safe_name(name) + ".tex")
    row_percent = normalize_rows(matrix)
    if normalization == "row":
        values = row_percent
    elif normalization == "column":
        values = normalize_columns(matrix)
    else:
        values = matrix
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["true/pred"] + list(column_labels))
        for index, label in enumerate(row_labels):
            writer.writerow([label] + [float(value) if normalization != "counts" else int(value) for value in values[index]])
    lines = ["\\begin{tabular}{l" + "r" * len(column_labels) + "}", "\\hline", "True/Pred & " + " & ".join(column_labels) + " \\\\", "\\hline"]
    for row_index, label in enumerate(row_labels):
        cells = []
        for column_index in range(len(column_labels)):
            if normalization == "counts":
                cells.append("{} ({:.1f}\\%)".format(int(matrix[row_index, column_index]), 100.0 * row_percent[row_index, column_index]))
            else:
                cells.append("{:.3f}".format(values[row_index, column_index]))
        lines.append(label.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}"])
    tex_path.write_text("\n".join(lines), encoding="utf-8")


def plot_matrix(name, matrix, row_labels, column_labels, normalization="counts", title=None):
    if normalization == "row":
        display = normalize_rows(matrix)
    elif normalization == "column":
        display = normalize_columns(matrix)
    else:
        display = matrix.astype(float)
    row_percent = normalize_rows(matrix)
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(display, cmap="Blues", vmin=0, vmax=1 if normalization != "counts" else None)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, "{}\n({:.1f}%)".format(int(matrix[row, column]), 100.0 * row_percent[row, column]), ha="center", va="center", color="black")
    axis.set(xticks=range(len(column_labels)), yticks=range(len(row_labels)), xticklabels=column_labels, yticklabels=row_labels, xlabel="Predicted class / command", ylabel="True class", title=title or name)
    axis.tick_params(axis="x", rotation=25)
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    for extension in ("png", "svg"):
        figure.savefig(OUTPUT / (safe_name(name) + "." + extension), dpi=300, bbox_inches="tight")
    plt.close(figure)
    matrix_table(name, matrix, row_labels, column_labels, normalization)


def plot_side_by_side(name, matrices, row_labels, column_labels):
    figure, axes = plt.subplots(1, len(matrices), figsize=(6 * len(matrices), 5))
    for axis, (title, matrix) in zip(axes, matrices):
        percentages = normalize_rows(matrix)
        image = axis.imshow(matrix, cmap="Blues")
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(column, row, "{}\n({:.1f}%)".format(int(matrix[row, column]), 100 * percentages[row, column]), ha="center", va="center")
        axis.set(xticks=range(len(column_labels)), yticks=range(len(row_labels)), xticklabels=column_labels, yticklabels=row_labels, title=title, xlabel="Predicted", ylabel="True")
        axis.tick_params(axis="x", rotation=25)
    figure.tight_layout()
    for extension in ("png", "svg"):
        figure.savefig(OUTPUT / (safe_name(name) + "." + extension), dpi=300, bbox_inches="tight")
    plt.close(figure)


def points(row):
    values = [float(row[column]) for column in LANDMARK_COLUMNS]
    return [values[index:index + 3] for index in range(0, len(values), 3)]


def model_predictions(rows, model_path):
    features, targets = rows_to_arrays(rows)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    predictions = session.run(["logits"], {"landmarks": features})[0].argmax(1)
    return targets, predictions


def rule_predictions(rows):
    backend = RuleBasedBackend()
    labels = {"Open Palm": 0, "Fist": 1, "Unknown": 2}
    return np.asarray([labels[backend(points(row), row["handedness"])] for row in rows])


def pytorch_predictions(rows):
    backend = MLClassifier()
    labels = {"Open Palm": 0, "Fist": 1, "Unknown": 2}
    return np.asarray(
        [labels[backend(points(row), row["handedness"])] for row in rows]
    )


def contiguous_segments(rows):
    result = []
    if not rows:
        return result
    start = 0
    for index in range(1, len(rows) + 1):
        boundary = index == len(rows) or rows[index]["target"] != rows[start]["target"] or rows[index]["session_id"] != rows[start]["session_id"]
        if boundary:
            result.append((rows[start]["target"], start, index - 1))
            start = index
    return result


def command_matrix(replay_path, hold_ms, require_raw_agree=False):
    with replay_path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    rows.sort(key=lambda row: (int(row["session_id"]), float(row["timestamp"])))
    emitted = []
    smoother = None
    gate = None
    previous_session = None
    for index, row in enumerate(rows):
        if row["session_id"] != previous_session:
            smoother = GestureSmoother(0.8, 7, 3)
            gate = GestureCommandGate(hold_ms)
            previous_session = row["session_id"]
        raw = row["predicted_label"]
        smoothed = smoother.update(raw, float(row["confidence"]))
        candidate = smoothed if not require_raw_agree or raw == smoothed else "Unknown"
        gesture = gate.update(candidate, index * 1000.0 / 22.0)
        if gesture:
            emitted.append((index, gesture))
    matrix = np.zeros((3, 3), dtype=int)
    true_index = {"Open Palm": 0, "Fist": 1, "Unknown": 2}
    command_index = {"Open Palm": 0, "Fist": 1}
    for target, start, end in contiguous_segments(rows):
        commands = [gesture for index, gesture in emitted if start <= index <= end]
        if commands:
            matrix[true_index[target], command_index[commands[0]]] += 1
        else:
            matrix[true_index[target], 2] += 1
    return matrix


def write_accuracy_table(rows):
    with (OUTPUT / "per_session_accuracy.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["session", "role", "contains_all_three_classes", "accuracy", "samples"])
        writer.writeheader()
        writer.writerows(rows)
    lines = ["\\begin{tabular}{lrrrr}", "\\hline", "Session & Role & All classes & Accuracy & Samples \\\\", "\\hline"]
    for row in rows:
        lines.append(
            "{} & {} & {} & {:.3f} & {} \\\\".format(
                row["session"],
                row["role"],
                row["contains_all_three_classes"],
                row["accuracy"],
                row["samples"],
            )
        )
    lines.extend(["\\hline", "\\end{tabular}"])
    (OUTPUT / "per_session_accuracy.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = build_parser().parse_args()
    fresh_path = ROOT / args.fresh_data
    if fresh_path.exists() and not args.final_eval:
        print("Fresh test exists but remains pending; pass --final-eval to read it.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path in OUTPUT.iterdir():
        if path.is_file():
            path.unlink()
    training_rows = load_rows(ROOT / "data" / "gesture_dataset.csv")
    test_rows = load_rows(ROOT / "data" / "test_session.csv")
    v1_metrics = json.loads(
        (ROOT / "results" / "v1_earlier_run_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    v1_matrix = np.asarray(v1_metrics["confusion_matrix"], dtype=int)
    model_path = ROOT / "models" / "gesture_classifier.onnx"
    accepted_training_rows = [
        row for row in training_rows if int(row["session_id"]) in (1, 2, 6, 7)
    ]
    train_targets, train_pred = model_predictions(accepted_training_rows, model_path)
    test_targets, test_pred = model_predictions(test_rows, model_path)
    current_test = confusion_matrix(test_targets, test_pred, labels=range(3))
    current_train = confusion_matrix(train_targets, train_pred, labels=range(3))
    rule_test = confusion_matrix(test_targets, rule_predictions(test_rows), labels=range(3))
    plot_matrix("final_viewed_test_counts", current_test, CLASS_LABELS, CLASS_LABELS, "counts", "Final model: viewed test counts")
    plot_matrix("final_viewed_test_row_normalized", current_test, CLASS_LABELS, CLASS_LABELS, "row", "Final model: viewed test recall view")
    plot_matrix("final_viewed_test_column_normalized", current_test, CLASS_LABELS, CLASS_LABELS, "column", "Final model: viewed test precision view")
    plot_side_by_side("v1_v2_rule_side_by_side", [("v1 earlier run log", v1_matrix), ("v2 accepted final", current_test), ("rule-based", rule_test)], CLASS_LABELS, ["Open Palm", "Fist", "Unknown/none"])
    for name, matrix in (("v1_earlier_run_log", v1_matrix), ("v2_final", current_test), ("rule_based", rule_test), ("final_training", current_train)):
        plot_matrix(name, matrix, CLASS_LABELS, CLASS_LABELS if name != "rule_based" else ["Open Palm", "Fist", "Unknown/none"])
    cv = json.loads((ROOT / "results" / "cv_metrics.json").read_text(encoding="utf-8"))
    cv_off = np.asarray(cv["augment_off"]["folds"][0]["confusion_matrix"])
    cv_on = np.asarray(cv["augment_on"]["folds"][0]["confusion_matrix"])
    plot_side_by_side("cv_augmentation_off_vs_on", [("augmentation off", cv_off), ("augmentation on", cv_on)], CLASS_LABELS, CLASS_LABELS)
    plot_matrix("cv_augmentation_off", cv_off, CLASS_LABELS, CLASS_LABELS)
    plot_matrix("cv_augmentation_on", cv_on, CLASS_LABELS, CLASS_LABELS)

    accuracy_rows = []
    for session in sorted({int(row["session_id"]) for row in training_rows}):
        session_rows = [row for row in training_rows if int(row["session_id"]) == session]
        targets, predictions = model_predictions(session_rows, model_path)
        matrix = confusion_matrix(targets, predictions, labels=range(3))
        plot_matrix("session_{}_confusion".format(session), matrix, CLASS_LABELS, CLASS_LABELS)
        accuracy_rows.append({"session": session, "role": "train" if session in (1, 2, 6, 7) else "viewed_test", "contains_all_three_classes": len(set(targets.tolist())) == 3, "accuracy": float(accuracy_score(targets, predictions)), "samples": len(targets)})
    write_accuracy_table(accuracy_rows)

    pytorch_test_predictions = pytorch_predictions(test_rows)
    pytorch_matrix = confusion_matrix(
        test_targets, pytorch_test_predictions, labels=range(3)
    )
    onnx_matrix = current_test.copy()
    plot_matrix("backend_rule_based", rule_test, CLASS_LABELS, ["Open Palm", "Fist", "Unknown/none"])
    plot_matrix("backend_pytorch", pytorch_matrix, CLASS_LABELS, CLASS_LABELS)
    plot_matrix("backend_onnx", onnx_matrix, CLASS_LABELS, CLASS_LABELS)
    (OUTPUT / "backend_parity.json").write_text(json.dumps({"pytorch_onnx_identical": bool(np.array_equal(pytorch_matrix, onnx_matrix)), "pytorch": pytorch_matrix.tolist(), "onnx": onnx_matrix.tolist()}, indent=2), encoding="utf-8")

    for replay_name, replay_path in (("session1", ROOT / "results" / "session1_validation_replay.csv"), ("viewed_test", ROOT / "results" / "viewed_test_replay.csv")):
        for hold in (0.0, 300.0):
            for raw_agree in (False, True):
                name = "command_{}_hold{}_rawagree{}".format(replay_name, int(hold), str(raw_agree).lower())
                matrix = command_matrix(replay_path, hold, raw_agree)
                plot_matrix(name, matrix, CLASS_LABELS, COMMAND_LABELS)

    gesture_test_indices = np.where(test_targets != 2)[0]
    ml_gesture = confusion_matrix(test_targets[gesture_test_indices], test_pred[gesture_test_indices], labels=[0, 1])
    rule_predictions_all = rule_predictions(test_rows)
    rule_gesture = confusion_matrix(test_targets[gesture_test_indices], rule_predictions_all[gesture_test_indices], labels=[0, 1])
    plot_side_by_side("gestures_only_ml_vs_rule", [("ML", ml_gesture), ("rule-based", rule_gesture)], ["Open Palm", "Fist"], ["Open Palm", "Fist"])
    plot_matrix("gestures_only_ml", ml_gesture, ["Open Palm", "Fist"], ["Open Palm", "Fist"])
    plot_matrix("gestures_only_rule", rule_gesture, ["Open Palm", "Fist"], ["Open Palm", "Fist"])
    (OUTPUT / "gestures_only_handling.txt").write_text("Rows predicted as none/Unknown remain errors in accuracy calculations but are outside the displayed 2x2 columns; therefore each displayed row may sum below the true support.\n", encoding="utf-8")

    false_trigger_rows = [
        {"stage": "v1 earlier run log", "none_to_gesture_errors": int(v1_matrix[2, 0] + v1_matrix[2, 1]), "none_support": int(v1_matrix[2].sum()), "rate": float((v1_matrix[2, 0] + v1_matrix[2, 1]) / v1_matrix[2].sum())},
        {"stage": "v2 accepted final", "none_to_gesture_errors": int(current_test[2, 0] + current_test[2, 1]), "none_support": int(current_test[2].sum()), "rate": float((current_test[2, 0] + current_test[2, 1]) / current_test[2].sum())},
        {"stage": "rule-based", "none_to_gesture_errors": int(rule_test[2, 0] + rule_test[2, 1]), "none_support": int(rule_test[2].sum()), "rate": float((rule_test[2, 0] + rule_test[2, 1]) / rule_test[2].sum())},
        {"stage": "v2 after smoothing", "none_to_gesture_errors": "frame-level", "none_support": int(current_test[2].sum()), "rate": 0.06191950464396285},
    ]
    with (OUTPUT / "none_false_trigger_summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(false_trigger_rows[0]))
        writer.writeheader(); writer.writerows(false_trigger_rows)
    (OUTPUT / "none_false_trigger_summary.tex").write_text("\n".join(["\\begin{tabular}{lrrr}", "Stage & Errors & Support & Rate \\\\", "\\hline"] + ["{} & {} & {} & {:.3f} \\\\".format(row["stage"], row["none_to_gesture_errors"], row["none_support"], row["rate"]) for row in false_trigger_rows] + ["\\end{tabular}"]), encoding="utf-8")

    pending = np.zeros((3, 3), dtype=int)
    if args.final_eval:
        if not fresh_path.exists():
            raise FileNotFoundError(fresh_path)
        fresh_rows = load_rows(fresh_path)
        fresh_targets, fresh_predictions = model_predictions(fresh_rows, model_path)
        pending = confusion_matrix(fresh_targets, fresh_predictions, labels=range(3))
        plot_matrix("fresh_test_final_eval", pending, CLASS_LABELS, CLASS_LABELS)
    else:
        (OUTPUT / "fresh_test_pending.txt").write_text("Fresh test confusion matrix pending. Re-run with --final-eval to authorize reading data/fresh_test_session.csv.\n", encoding="utf-8")

    summary = {
        "class_order": CLASS_LABELS,
        "v1_source": "earlier run log supplied by user",
        "fresh_test": "evaluated" if args.final_eval else "pending",
        "pytorch_onnx_identical": bool(np.array_equal(pytorch_matrix, onnx_matrix)),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Generated confusion matrices under", OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
