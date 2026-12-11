ROI_SIZE = 300


def centered_roi_bounds(frame_shape, size=ROI_SIZE):
    height, width = frame_shape[:2]
    roi_width = min(int(size), int(width))
    roi_height = min(int(size), int(height))
    left = (width - roi_width) // 2
    top = (height - roi_height) // 2
    return left, top, left + roi_width, top + roi_height
