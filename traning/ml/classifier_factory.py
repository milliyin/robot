"""Construct optional ML gesture classifier backends."""


def create_classifier(backend: str):
    """Create the requested non-rule-based classifier."""
    if backend == "pytorch":
        from .ml_classifier import MLClassifier

        return MLClassifier()
    if backend == "onnx":
        from .onnx_classifier import OnnxClassifier

        return OnnxClassifier()
    if backend == "tensorrt":
        from .tensorrt_classifier import TensorRTClassifier

        return TensorRTClassifier()
    raise ValueError(f"Unsupported ML classifier backend: {backend}")
