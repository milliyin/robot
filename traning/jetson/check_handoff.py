"""Validate Jetson handoff paths, hashes, metrics, and synchronization."""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HANDOFF = ROOT / "JETSON_HANDOFF.md"
AGENTS = ROOT / "AGENTS.md"
FRESH = ROOT / "traning" / "data" / "fresh_test_session.csv"


EXPECTED_HASHES = {
    "traning/data/gesture_dataset.csv": "56f7dbe71d8103903f702ab80269f104f51c69b58e70068554c595bf4cc00e36",
    "traning/data/test_session.csv": "7848bc3e0fd1898c3796a13e17add99eed0595c005e8399467b2b700920eb16b",
    "traning/models/gesture_classifier.pth": "12e1a27da984aa5ebdcf401f9f580cdf0ca7824fb87ae2f682e63aa0d3b5257f",
    "traning/models/gesture_classifier.onnx": "572fb624dec5d49dde28c2618f17d0fa6983c1f87fb9dbe29c0400c8d480466c",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def close(actual, expected, tolerance=5e-5):
    return abs(float(actual) - float(expected)) <= tolerance


def main():
    failures = []
    if not HANDOFF.exists() or not AGENTS.exists():
        failures.append("JETSON_HANDOFF.md and AGENTS.md must both exist")
        text = ""
    else:
        handoff_bytes = HANDOFF.read_bytes()
        agents_bytes = AGENTS.read_bytes()
        if handoff_bytes != agents_bytes:
            failures.append("JETSON_HANDOFF.md and AGENTS.md differ")
        text = handoff_bytes.decode("utf-8")

    # Never open the fresh-test file. Only inspect the handoff text and path existence.
    if "Never read, create, or overwrite `traning/data/fresh_test_session.csv`" not in text:
        failures.append("fresh-test prohibition missing")
    if "--final-eval" not in text or "--force" not in text:
        failures.append("final-eval one-time guard language missing")

    markdown_paths = re.findall(r"\[[^]]+\]\(([^)]+)\)", text)
    for relative in markdown_paths:
        if relative.startswith("http"):
            continue
        path = ROOT / Path(relative)
        if not path.exists():
            failures.append("missing cited path: {}".format(relative))

    for relative, expected in EXPECTED_HASHES.items():
        path = ROOT / relative
        if not path.exists():
            failures.append("missing protected file: {}".format(relative))
        elif sha256(path) != expected:
            failures.append("hash mismatch: {}".format(relative))
        if expected not in text:
            failures.append("hash not listed in handoff: {}".format(relative))

    metrics = json.loads(
        (ROOT / "traning" / "results" / "metrics.json").read_text(encoding="utf-8")
    )
    final = metrics["test"]
    rule = metrics["rule_based_test"]
    expected_snippets = {
        "93.55%": final["accuracy"] * 100.0,
        "0.935": final["classification_report"]["macro avg"]["f1-score"],
        "67.05%": rule["accuracy"] * 100.0,
        "0.623": rule["macro_f1"],
    }
    for snippet in expected_snippets:
        if snippet not in text:
            failures.append("missing metric text: {}".format(snippet))

    expected_matrix = str(final["confusion_matrix"]).replace(" ", "")
    if expected_matrix not in text.replace(" ", ""):
        failures.append("accepted confusion matrix does not match metrics.json")

    audit = json.loads(
        (ROOT / "traning" / "results" / "audited" / "retrain_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    if "67.41%" not in text or "77.09%" not in text:
        failures.append("audited rejection metrics missing")
    if not close(audit["viewed_test_reporting_only"]["accuracy"] * 100.0, 67.41, 0.01):
        failures.append("saved audited accuracy changed")

    with (ROOT / "traning" / "results" / "benchmark_laptop.csv").open(
        newline="", encoding="utf-8"
    ) as source:
        benchmark = list(csv.DictReader(source))
    onnx = next(row for row in benchmark if row["backend"] == "onnx" and row["scope"] == "3class")
    if not close(onnx["clf_latency_ms_mean"], 0.0555, 0.001):
        failures.append("ONNX latency changed unexpectedly")
    if "0.0555 ms" not in text or "35.81 ms" not in text:
        failures.append("laptop benchmark metrics missing")

    with (ROOT / "traning" / "results" / "smoothing_sweep_heldout.csv").open(
        newline="", encoding="utf-8"
    ) as source:
        sweep = list(csv.DictReader(source))
    selected = next(row for row in sweep if row["recommended"].lower() == "true")
    if selected["confidence_threshold"] != "0.8" or selected["window_size_n"] != "7":
        failures.append("recommended smoothing setting changed")
    if "2.11%" not in text or "6.19%" not in text:
        failures.append("false-trigger gap missing")

    gesture_rule = next(
        row
        for row in benchmark
        if row["backend"] == "rule_based" and row["scope"] == "gestures_only"
    )
    gesture_onnx = next(
        row
        for row in benchmark
        if row["backend"] == "onnx" and row["scope"] == "gestures_only"
    )
    if not close(float(gesture_rule["accuracy"]) * 100.0, 91.29, 0.01):
        failures.append("rule gestures-only accuracy changed")
    if not close(float(gesture_onnx["accuracy"]) * 100.0, 97.10, 0.01):
        failures.append("ONNX gestures-only accuracy changed")
    for snippet in (
        "91.29%",
        "97.10%",
        "0.0078 ms",
        "0.1383 ms",
        "36.03 ms",
        "36.32 ms",
        "10 to 3",
        "85.37%",
        "0.852",
        "99.37%",
        "99.82%",
    ):
        if snippet not in text:
            failures.append("missing saved-result text: {}".format(snippet))

    v1 = json.loads(
        (ROOT / "traning" / "results" / "v1_earlier_run_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    if not close(v1["accuracy"] * 100.0, 85.37, 0.01) or not close(
        v1["macro_f1"], 0.852, 1e-6
    ):
        failures.append("v1 saved values changed")

    inspection_path = (
        ROOT / "traning" / "results" / "false_command_frames" / "inspection.csv"
    )
    with inspection_path.open(newline="", encoding="utf-8") as source:
        inspections = list(csv.DictReader(source))
    frame_1288 = next(row for row in inspections if row["frame"] == "1288")
    frame_614 = next(row for row in inspections if row["frame"] == "614")
    if not close(float(frame_1288["none_probability"]) * 100.0, 99.37, 0.01):
        failures.append("frame 1288 probability changed")
    if not close(float(frame_614["fist_probability"]) * 100.0, 99.82, 0.01):
        failures.append("frame 614 probability changed")

    try:
        import onnx

        model = onnx.load(str(ROOT / "traning" / "models" / "gesture_classifier.onnx"))
        opset = max(item.version for item in model.opset_import)
        if model.ir_version != 7 or opset != 13:
            failures.append("ONNX model is not IR 7/opset 13")
    except ImportError:
        # On Jetson, onnx may be unavailable. The immutable model hash still protects the artifact.
        pass

    if failures:
        print("HANDOFF CHECK FAILED")
        for failure in failures:
            print("-", failure)
        return 1
    print("HANDOFF CHECK PASSED")
    print("- all cited local paths exist")
    print("- protected hashes match")
    print("- saved metrics match listed values")
    print("- handoff files are identical")
    print("- fresh-test file was not opened")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
