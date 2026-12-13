"""Optional confidence filtering and temporal gesture smoothing."""

from collections import Counter, deque
from typing import Deque


class GestureSmoother:
    """Threshold confidence, vote over frames, and handle lost hands."""

    def __init__(
        self,
        confidence_threshold: float = 0.80,
        window_size: int = 7,
        hand_lost_frames: int = 3,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        if window_size <= 0 or hand_lost_frames <= 0:
            raise ValueError("window_size and hand_lost_frames must be positive.")
        self.confidence_threshold = confidence_threshold
        self.window_size = window_size
        self.window: Deque[str] = deque(maxlen=window_size)
        self.hand_lost_frames = hand_lost_frames
        self.missing_frames = 0

    def update(self, label: str, confidence: float) -> str:
        """Add a detected frame and return the current majority label."""
        self.missing_frames = 0
        filtered = label if confidence >= self.confidence_threshold else "Unknown"
        self.window.append(filtered)
        if len(self.window) < self.window_size:
            return "Unknown"
        counts = Counter(self.window)
        return max(counts, key=lambda item: (counts[item], item == filtered))

    def hand_lost(self) -> str:
        """Return Unknown after the configured consecutive missing frames."""
        self.missing_frames += 1
        if self.missing_frames >= self.hand_lost_frames:
            self.window.clear()
            return "Unknown"
        if not self.window:
            return "Unknown"
        counts = Counter(self.window)
        return counts.most_common(1)[0][0]
