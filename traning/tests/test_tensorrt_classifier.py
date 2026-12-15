import ctypes
import unittest
from unittest import mock

import numpy as np

from ml.tensorrt_classifier import CudaRuntimeMemory, create_memory_backend


class FakeCudaFunction:
    def __init__(self, result=0):
        self.result = result
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.result


class FakeCudaLibrary:
    def __init__(self):
        self.cudaMalloc = FakeCudaFunction()
        self.cudaFree = FakeCudaFunction()
        self.cudaMemcpy = FakeCudaFunction()
        self.cudaGetErrorString = FakeCudaFunction()


class TensorRTMemoryTest(unittest.TestCase):
    def test_cuda_runtime_memory_configures_ctypes_functions(self):
        library = FakeCudaLibrary()

        memory = CudaRuntimeMemory(library)

        self.assertIs(memory.library, library)
        self.assertEqual(memory.HOST_TO_DEVICE, 1)
        self.assertEqual(memory.DEVICE_TO_HOST, 2)

    def test_runtime_backend_is_used_without_pycuda(self):
        with mock.patch("ml.tensorrt_classifier.cuda", None), mock.patch(
            "ml.tensorrt_classifier.CudaRuntimeMemory", autospec=True
        ) as runtime_type:
            backend = create_memory_backend()

        self.assertIs(backend, runtime_type.return_value)

    def test_pointer_value_accepts_ctypes_pointer(self):
        from ml.tensorrt_classifier import TensorRTClassifier

        pointer = ctypes.c_void_p(1234)
        self.assertEqual(TensorRTClassifier._pointer_value(pointer), 1234)


if __name__ == "__main__":
    unittest.main()
