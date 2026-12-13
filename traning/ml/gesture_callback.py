"""Shared compatible gesture-to-command mapping."""

from typing import Optional


def gesture_to_command(gesture: str) -> Optional[str]:
    """Map existing gesture labels to robot command names."""
    if gesture == "Open Palm":
        return "pickup"
    if gesture == "Fist":
        return "drop"
    return None
