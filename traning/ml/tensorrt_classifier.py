"""TensorRT classifier placeholder for later Jetson implementation."""

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .preprocessing import normalize

try:
    import tensorrt as trt
except ImportError:
    trt = None

try:
    import pycuda.driver as cuda
    import pycuda.autoinit
except ImportError:
    cuda = None


DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


class TensorRTClassifier:
    """Run a serialized TensorRT engine on the target Jetson."""

    def __init__(
        self,
        engine_path: Path = DEFAULT_MODELS_DIR / "gesture_classifier.engine",
        metadata_path: Path = DEFAULT_MODELS_DIR / "metadata.json",
    ) -> None:
        self.engine_path = Path(engine_path)
        self.labels = json.loads(Path(metadata_path).read_text(encoding="utf-8"))[
            "labels"
        ]
        if trt is None or cuda is None:
            raise RuntimeError(
                "TensorRTClassifier requires TensorRT and PyCUDA on the Jetson. "
                "Build the engine there with ml.build_engine first."
            )
        if not self.engine_path.exists():
            raise FileNotFoundError(f"TensorRT engine does not exist: {self.engine_path}")
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Could not deserialize TensorRT engine: {self.engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.input_shape = (1, 63)
        self.output_shape = (1, len(self.labels))
        self.input_index = self.engine.get_binding_index("landmarks")
        self.output_index = self.engine.get_binding_index("logits")
        if self.input_index < 0 or self.output_index < 0:
            raise RuntimeError(
                "TensorRT engine must expose bindings named landmarks and logits."
            )
        self.context.set_binding_shape(self.input_index, self.input_shape)
        self._input = cuda.mem_alloc(np.zeros(self.input_shape, np.float32).nbytes)
        self._output = cuda.mem_alloc(np.zeros(self.output_shape, np.float32).nbytes)
        self.bindings = [0] * self.engine.num_bindings
        self.bindings[self.input_index] = int(self._input)
        self.bindings[self.output_index] = int(self._output)
        self._confidence = 0.0

    def classify(
        self,
        points: Sequence[Sequence[float]],
        handedness: Optional[str] = None,
    ) -> str:
        """Preprocess, execute TensorRT, apply softmax, and map metadata labels."""
        features = normalize(points, handedness=handedness).reshape(self.input_shape)
        output = np.empty(self.output_shape, dtype=np.float32)
        cuda.memcpy_htod(self._input, features)
        if not self.context.execute_v2(bindings=self.bindings):
            raise RuntimeError("TensorRT 8.2 execute_v2 failed.")
        cuda.memcpy_dtoh(output, self._output)
        logits = output[0]
        shifted = logits - logits.max()
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        index = int(np.argmax(probabilities))
        self._confidence = float(probabilities[index])
        return "Unknown" if self.labels[index] == "none" else self.labels[index]

    def get_confidence(self) -> float:
        """Return confidence from the most recent inference."""
        return self._confidence

    def __call__(
        self,
        points: Sequence[Sequence[float]],
        handedness: Optional[str] = None,
    ) -> str:
        return self.classify(points, handedness)
