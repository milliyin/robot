"""Time-based gesture persistence and command re-arm logic."""

from typing import Optional


class GestureCommandGate:
    """Emit each stable gesture once per explicit re-arm cycle."""

    def __init__(self, min_hold_ms: float = 300.0) -> None:
        if min_hold_ms < 0.0:
            raise ValueError("min_hold_ms must not be negative.")
        self.min_hold_ms = min_hold_ms
        self.candidate = "Unknown"
        self.candidate_since_ms: Optional[float] = None
        self.emitted = False
        self.emitted_gestures = set()

    def update(self, gesture: str, now_ms: float) -> Optional[str]:
        """Return a newly stable gesture, or None when no command should fire."""
        if gesture == "Unknown":
            return None
        if gesture != self.candidate:
            self.candidate = gesture
            self.candidate_since_ms = now_ms
            self.emitted = False
        if self.emitted or self.candidate_since_ms is None:
            return None
        if gesture in self.emitted_gestures:
            self.emitted = True
            return None
        if now_ms - self.candidate_since_ms < self.min_hold_ms:
            return None
        self.emitted = True
        self.emitted_gestures.add(gesture)
        return gesture

    def reset(self) -> None:
        """Re-arm all gestures after confirmed hand loss or invalidation."""
        self.candidate = "Unknown"
        self.candidate_since_ms = None
        self.emitted = False
        self.emitted_gestures.clear()
