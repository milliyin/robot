"""Shared hand-landmark preprocessing for training and inference."""

from typing import Optional, Sequence

import numpy as np


LANDMARK_COUNT = 21
COORDINATE_COUNT = 3
WRIST_INDEX = 0
SCALE_INDEX = 9
MIN_SCALE = 1e-8


def normalize(
    landmarks: Sequence[Sequence[float]],
    handedness: Optional[str] = None,
    mirror_left: bool = True,
) -> np.ndarray:
    """Return 21 wrist-relative, scale-normalized landmarks as 63 float32 values.

    When ``mirror_left`` is enabled, a hand marked ``Left`` has its centered
    x coordinates negated so left and right hands share one orientation.
    """
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (LANDMARK_COUNT, COORDINATE_COUNT):
        raise ValueError("Expected landmarks with shape (21, 3).")
    if not np.isfinite(points).all():
        raise ValueError("Landmarks must contain only finite values.")

    centered = points - points[WRIST_INDEX]
    scale = float(np.linalg.norm(centered[SCALE_INDEX]))
    if scale <= MIN_SCALE:
        raise ValueError("Cannot normalize landmarks with zero wrist-to-MCP distance.")

    centered /= scale
    if mirror_left and handedness is not None and handedness.lower() == "left":
        centered[:, 0] *= -1.0

    centered[WRIST_INDEX] = 0.0
    return centered.reshape(LANDMARK_COUNT * COORDINATE_COUNT).astype(
        np.float32, copy=False
    )
