"""CUDA backend decoding and explicit-device failures, without a GPU requirement."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from facial_attendance.liveness.models.yunet_cuda import CudaYuNetEngine


class CudaYuNetTests(unittest.TestCase):
    def engine(self, *, faces=1):
        outputs = []
        for channels in (1, 1, 4, 10):
            for stride in (8, 16, 32):
                outputs.append(np.zeros((1, (32 // stride) ** 2, channels), np.float32))
        if faces:
            outputs[0][0, :faces] = outputs[3][0, :faces] = 1
            for index in range(faces):
                outputs[6][0, index] = (4 - index, 4, np.log(2), np.log(3))
        engine = CudaYuNetEngine.__new__(CudaYuNetEngine)
        engine.session = Mock()
        engine.session.run.return_value = outputs
        engine.input_name = "input"
        engine.output_names = ["outputs"]
        return engine

    def test_original_bgr_values_padding_and_decoding(self):
        engine = self.engine()
        frame = np.full((31, 30, 3), (10, 20, 30), dtype=np.uint8)
        _, faces = engine.detect(frame)
        np.testing.assert_allclose(faces[0, :4], (24, 20, 16, 24), atol=1e-5)
        np.testing.assert_array_equal(faces[0, 4:14], np.zeros(10))
        self.assertEqual(faces[0, 14], 1)
        blob = engine.session.run.call_args.args[1]["input"]
        self.assertEqual(blob.shape, (1, 3, 32, 32))
        np.testing.assert_array_equal(blob[0, :, 0, 0], (10, 20, 30))
        np.testing.assert_array_equal(blob[0, :, -1, -1], np.zeros(3))

    def test_no_face_and_duplicate_nms(self):
        frame = np.zeros((32, 32, 3), np.uint8)
        self.assertIsNone(self.engine(faces=0).detect(frame)[1])
        self.assertEqual(len(self.engine(faces=2).detect(frame)[1]), 1)

    def test_cuda_unavailable_refuses_instead_of_falling_back(self):
        with patch.dict(
            sys.modules,
            {
                "onnx": SimpleNamespace(),
                "onnxruntime": SimpleNamespace(),
                "torch": SimpleNamespace(
                    cuda=SimpleNamespace(is_available=lambda: False)
                ),
            },
        ):
            with self.assertRaisesRegex(RuntimeError, "no CPU fallback"):
                CudaYuNetEngine("unused.onnx")

    def test_missing_optional_dependency_names_installation(self):
        with patch.dict(sys.modules, {"onnx": None}):
            with self.assertRaisesRegex(RuntimeError, "requirements-detector-cuda"):
                CudaYuNetEngine("unused.onnx")
