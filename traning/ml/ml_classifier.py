"""PyTorch hand-gesture classifier backend."""

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from .model import GestureClassifierModel
from .preprocessing import normalize


DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


class MLClassifier:
    """Classify landmarks with the trained PyTorch model."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODELS_DIR / "gesture_classifier.pth",
        metadata_path: Path = DEFAULT_MODELS_DIR / "metadata.json",
    ) -> None:
        self.metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        self.labels = self.metadata["labels"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GestureClassifierModel(
            self.metadata["input_dim"], len(self.labels)
        ).to(self.device)
        try:
            state_dict = torch.load(
                model_path, map_location=self.device, weights_only=True
            )
        except TypeError:
            state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self._confidence = 0.0

    def classify(
        self,
        points: Sequence[Sequence[float]],
        handedness: Optional[str] = None,
    ) -> str:
        """Return an existing application gesture label."""
        features = normalize(points, handedness=handedness)
        tensor = torch.from_numpy(features[None, :]).to(self.device)
        with torch.no_grad():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        index = int(probabilities.argmax().item())
        self._confidence = float(probabilities[index].item())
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
