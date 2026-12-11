import math


FINGER_JOINTS = (
    (8, 6),
    (12, 10),
    (16, 14),
    (20, 18),
)
MIN_HAND_SPAN = 0.08
MIN_WRIST_TO_MIDDLE_MCP = 0.04


def _distance(point_a, point_b):
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def has_valid_hand_landmarks(points):
    """Return whether all 21 landmarks form a plausible in-frame hand."""
    if len(points) != 21:
        return False

    normalized_points = []
    for point in points:
        if len(point) < 3:
            return False
        x, y, z = (float(point[0]), float(point[1]), float(point[2]))
        if not all(math.isfinite(value) for value in (x, y, z)):
            return False
        if x < 0.0 or x > 1.0 or y < 0.0 or y > 1.0:
            return False
        normalized_points.append((x, y, z))

    x_span = max(point[0] for point in normalized_points) - min(
        point[0] for point in normalized_points
    )
    y_span = max(point[1] for point in normalized_points) - min(
        point[1] for point in normalized_points
    )
    if max(x_span, y_span) < MIN_HAND_SPAN:
        return False
    if _distance(normalized_points[0], normalized_points[9]) < MIN_WRIST_TO_MIDDLE_MCP:
        return False
    return True


def classify_gesture(points):
    """Classify 21 MediaPipe hand landmarks as Open Palm, Fist, or Unknown."""
    if len(points) != 21:
        raise ValueError("Expected 21 hand landmarks.")
    if not has_valid_hand_landmarks(points):
        return "Unknown"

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
