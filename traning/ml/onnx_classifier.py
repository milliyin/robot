"""ONNX Runtime hand-gesture classifier backend."""

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import onnxruntime as ort

from .preprocessing import normalize


DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


class OnnxClassifier:
    """Classify landmarks with ONNX Runtime on the CPU."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODELS_DIR / "gesture_classifier.onnx",
        metadata_path: Path = DEFAULT_MODELS_DIR / "metadata.json",
    ) -> None:
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        self.labels = metadata["labels"]
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        self._confidence = 0.0

    def classify(
        self,
        points: Sequence[Sequence[float]],
        handedness: Optional[str] = None,
    ) -> str:
        """Return an existing application gesture label."""
        features = normalize(points, handedness=handedness)[None, :]
        logits = self.session.run(["logits"], {"landmarks": features})[0][0]
        shifted = logits - np.max(logits)
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        index = int(np.argmax(probabilities))
        self._confidence = float(probabilities[index])
        label = self.labels[index]
        return "Unknown" if label == "none" else label

    def get_confidence(self) -> float:
        """Return confidence from the most recent classification."""
        return self._confidence

    def __call__(
        self,
        points: Sequence[Sequence[float]],
        handedness: Optional[str] = None,
    ) -> str:
        return self.classify(points, handedness)
