"""Shared PyTorch gesture-classifier architecture."""

from torch import nn


class GestureClassifierModel(nn.Module):
    """Small multilayer perceptron for normalized hand landmarks."""

    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, landmarks):
        return self.network(landmarks)
