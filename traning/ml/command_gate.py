"""Time-based gesture persistence and command re-arm logic."""

from typing import Optional


class GestureCommandGate:
    """Emit a stable gesture once, then wait for a transition or reset."""

    def __init__(self, min_hold_ms: float = 300.0) -> None:
        if min_hold_ms < 0.0:
            raise ValueError("min_hold_ms must not be negative.")
        self.min_hold_ms = min_hold_ms
        self.candidate = "Unknown"
        self.candidate_since_ms: Optional[float] = None
        self.emitted = False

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
        if now_ms - self.candidate_since_ms < self.min_hold_ms:
            return None
        self.emitted = True
        return gesture

    def reset(self) -> None:
        """Re-arm the gate after no hand or an Unknown classification."""
        self.candidate = "Unknown"
        self.candidate_since_ms = None
        self.emitted = False
