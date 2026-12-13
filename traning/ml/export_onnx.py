"""Export the trained PyTorch gesture classifier to ONNX opset 13."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .model import GestureClassifierModel
from .train_classifier import load_rows, rows_to_arrays, seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export gesture classifier to ONNX.")
    parser.add_argument("--model", type=Path, default=Path("models/gesture_classifier.pth"))
    parser.add_argument("--metadata", type=Path, default=Path("models/metadata.json"))
    parser.add_argument("--test-data", type=Path, default=Path("data/test_session.csv"))
    parser.add_argument("--output", type=Path, default=Path("models/gesture_classifier.onnx"))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    seed_everything()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    model = GestureClassifierModel(metadata["input_dim"], len(metadata["labels"]))
    state_dict = torch.load(args.model, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.zeros((1, metadata["input_dim"]), dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        args.output,
        input_names=["landmarks"],
        output_names=["logits"],
        dynamic_axes={"landmarks": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13,
    )
    onnx_model = onnx.load(str(args.output))
    onnx_model.ir_version = 7
    onnx.save(onnx_model, str(args.output))
    onnx_model = onnx.load(str(args.output))
    onnx.checker.check_model(onnx_model)

    test_features, _ = rows_to_arrays(load_rows(args.test_data))
    if len(test_features) < 1000:
        raise ValueError("At least 1,000 real test samples are required for ONNX validation.")
    test_features = test_features[: max(1000, len(test_features))]
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(test_features)).numpy()
    session = ort.InferenceSession(
        str(args.output), providers=["CPUExecutionProvider"]
    )
    onnx_logits = session.run(["logits"], {"landmarks": test_features})[0]
    max_difference = float(np.max(np.abs(torch_logits - onnx_logits)))
    prediction_match = float(
        np.mean(torch_logits.argmax(axis=1) == onnx_logits.argmax(axis=1))
    )
    opset = max(item.version for item in onnx_model.opset_import)
    print(f"Exported with ONNX IR {onnx_model.ir_version}, opset {opset}.")
    print(f"Compared samples: {len(test_features)}")
    print(f"Maximum absolute output difference: {max_difference:.8g}")
    print(f"Argmax prediction agreement: {prediction_match:.2%}")
    if max_difference >= 1e-4:
        raise AssertionError("PyTorch and ONNX outputs differ by at least 1e-4.")
    if prediction_match != 1.0:
        raise AssertionError("PyTorch and ONNX argmax predictions are not identical.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
