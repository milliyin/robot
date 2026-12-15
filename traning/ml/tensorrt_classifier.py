"""TensorRT classifier placeholder for later Jetson implementation."""

import ctypes
import ctypes.util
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


class PyCudaMemory:
    """Allocate and copy TensorRT buffers with PyCUDA when available."""

    def allocate(self, size):
        return cuda.mem_alloc(size)

    def host_to_device(self, destination, source):
        cuda.memcpy_htod(destination, source)

    def device_to_host(self, destination, source):
        cuda.memcpy_dtoh(destination, source)

    def free(self, allocation):
        allocation.free()


class CudaRuntimeMemory:
    """Use the CUDA Runtime through ctypes without third-party Python bindings."""

    HOST_TO_DEVICE = 1
    DEVICE_TO_HOST = 2

    def __init__(self, library=None):
        self.library = library or self._load_library()
        self.library.cudaMalloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
        ]
        self.library.cudaMalloc.restype = ctypes.c_int
        self.library.cudaFree.argtypes = [ctypes.c_void_p]
        self.library.cudaFree.restype = ctypes.c_int
        self.library.cudaMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self.library.cudaMemcpy.restype = ctypes.c_int
        self.library.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.library.cudaGetErrorString.restype = ctypes.c_char_p

    @staticmethod
    def _load_library():
        candidates = [
            ctypes.util.find_library("cudart"),
            "libcudart.so",
            "libcudart.so.10.2",
        ]
        errors = []
        for candidate in candidates:
            if not candidate:
                continue
            try:
                return ctypes.CDLL(candidate)
            except OSError as exc:
                errors.append(str(exc))
        raise RuntimeError(
            "Could not load the CUDA Runtime library. Tried libcudart.so and "
            "libcudart.so.10.2: {}".format("; ".join(errors))
        )

    def _check(self, result, action):
        if result == 0:
            return
        message = self.library.cudaGetErrorString(result)
        detail = message.decode("utf-8") if message else "unknown CUDA error"
        raise RuntimeError("{} failed: {} ({})".format(action, detail, result))

    def allocate(self, size):
        pointer = ctypes.c_void_p()
        self._check(
            self.library.cudaMalloc(ctypes.byref(pointer), int(size)),
            "cudaMalloc",
        )
        return pointer

    def host_to_device(self, destination, source):
        contiguous = np.ascontiguousarray(source)
        self._check(
            self.library.cudaMemcpy(
                destination,
                ctypes.c_void_p(contiguous.ctypes.data),
                contiguous.nbytes,
                self.HOST_TO_DEVICE,
            ),
            "cudaMemcpy host-to-device",
        )

    def device_to_host(self, destination, source):
        contiguous = np.ascontiguousarray(destination)
        self._check(
            self.library.cudaMemcpy(
                ctypes.c_void_p(contiguous.ctypes.data),
                source,
                contiguous.nbytes,
                self.DEVICE_TO_HOST,
            ),
            "cudaMemcpy device-to-host",
        )
        if contiguous is not destination:
            np.copyto(destination, contiguous)

    def free(self, allocation):
        self._check(self.library.cudaFree(allocation), "cudaFree")


def create_memory_backend():
    """Prefer PyCUDA, then fall back to the system CUDA Runtime library."""
    if cuda is not None:
        return PyCudaMemory()
    return CudaRuntimeMemory()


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
        if trt is None:
            raise RuntimeError(
                "TensorRTClassifier requires TensorRT on the Jetson. Build the "
                "engine there with ml.build_engine first."
            )
        if not self.engine_path.exists():
            raise FileNotFoundError(f"TensorRT engine does not exist: {self.engine_path}")
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Could not deserialize TensorRT engine: {self.engine_path}")
        self.context = self.engine.create_execution_context()
        self.memory = create_memory_backend()
        self.input_shape = (1, 63)
        self.output_shape = (1, len(self.labels))
        self.input_index = self.engine.get_binding_index("landmarks")
        self.output_index = self.engine.get_binding_index("logits")
        if self.input_index < 0 or self.output_index < 0:
            raise RuntimeError(
                "TensorRT engine must expose bindings named landmarks and logits."
            )
        self.context.set_binding_shape(self.input_index, self.input_shape)
        self._input = self.memory.allocate(
            np.zeros(self.input_shape, np.float32).nbytes
        )
        self._output = self.memory.allocate(
            np.zeros(self.output_shape, np.float32).nbytes
        )
        self.bindings = [0] * self.engine.num_bindings
        self.bindings[self.input_index] = self._pointer_value(self._input)
        self.bindings[self.output_index] = self._pointer_value(self._output)
        self._confidence = 0.0

    @staticmethod
    def _pointer_value(allocation):
        if isinstance(allocation, ctypes.c_void_p):
            return allocation.value
        return int(allocation)

    def classify(
        self,
        points: Sequence[Sequence[float]],
        handedness: Optional[str] = None,
    ) -> str:
        """Preprocess, execute TensorRT, apply softmax, and map metadata labels."""
        features = normalize(points, handedness=handedness).reshape(self.input_shape)
        output = np.empty(self.output_shape, dtype=np.float32)
        self.memory.host_to_device(self._input, features)
        if not self.context.execute_v2(bindings=self.bindings):
            raise RuntimeError("TensorRT 8.2 execute_v2 failed.")
        self.memory.device_to_host(output, self._output)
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

    def close(self):
        """Release allocated CUDA buffers."""
        if getattr(self, "_input", None) is not None:
            self.memory.free(self._input)
            self._input = None
        if getattr(self, "_output", None) is not None:
            self.memory.free(self._output)
            self._output = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
