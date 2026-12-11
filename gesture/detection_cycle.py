import math


class DetectionCycle:
    WAITING = "waiting"
    READY = "ready"
    COOLDOWN = "cooldown"

    def __init__(self, now, delay_seconds=10.0):
        self.delay_seconds = delay_seconds
        self.mode = self.WAITING
        self.deadline = now + delay_seconds
        self.ready_since = None
        self.detected_gesture = None

    def update(self, now):
        if self.mode in (self.WAITING, self.COOLDOWN) and now >= self.deadline:
            self.mode = self.READY
            self.ready_since = now
            self.detected_gesture = None
            return True
        return False

    def record(self, gesture, now):
        if self.mode != self.READY or gesture not in ("Open Palm", "Fist"):
            return False
        self.mode = self.COOLDOWN
        self.deadline = now + self.delay_seconds
        self.detected_gesture = gesture
        return True

    def restart_cooldown(self, now):
        if self.mode != self.COOLDOWN:
            raise RuntimeError("Cooldown can only restart after a detected gesture.")
        self.deadline = now + self.delay_seconds

    def remaining_seconds(self, now):
        if self.mode == self.READY:
            return 0
        return max(0, int(math.ceil(self.deadline - now)))
