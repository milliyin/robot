import math


FINGER_JOINTS = (
    (8, 6),
    (12, 10),
    (16, 14),
    (20, 18),
)


def _distance(point_a, point_b):
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def classify_gesture(points):
    """Classify 21 MediaPipe hand landmarks as Open Palm, Fist, or Unknown."""
    if len(points) != 21:
        raise ValueError("Expected 21 hand landmarks.")

    wrist = points[0]
    extended_fingers = 0

    for tip_index, pip_index in FINGER_JOINTS:
        tip_distance = _distance(points[tip_index], wrist)
        pip_distance = _distance(points[pip_index], wrist)
        if tip_distance > pip_distance * 1.12:
            extended_fingers += 1

    if extended_fingers == 4:
        return "Open Palm"
    if extended_fingers == 0:
        return "Fist"
    return "Unknown"
