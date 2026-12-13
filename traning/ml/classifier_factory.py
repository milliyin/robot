"""Construct optional ML gesture classifier backends."""

from .ml_classifier import MLClassifier
from .onnx_classifier import OnnxClassifier
from .tensorrt_classifier import TensorRTClassifier


def create_classifier(backend: str):
    """Create the requested non-rule-based classifier."""
    if backend == "pytorch":
        return MLClassifier()
    if backend == "onnx":
        return OnnxClassifier()
    if backend == "tensorrt":
        return TensorRTClassifier()
    raise ValueError(f"Unsupported ML classifier backend: {backend}")
