"""Optional CUDA execution of the pinned YuNet, with OpenCV-compatible decoding.

Decode and NMS follow OpenCV 5.0.0 modules/objdetect/src/face_detect.cpp.
Source-coordinate mapping remains owned by YuNetFaceDetector.
"""

import cv2
import numpy as np


class CudaYuNetEngine:
    def __init__(self, path):
        # Keep CUDA-only dependencies outside the default CPU startup path.
        try:
            import onnx
            import onnxruntime as ort
            import torch
        except ImportError as error:
            raise RuntimeError(
                "CUDA detector requires requirements-detector-cuda.txt"
            ) from error
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Requested CUDA detector is unavailable; no CPU fallback"
            )
        ort.preload_dlls()
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime has no CUDA provider; no CPU fallback")
        model = onnx.load(str(path))
        # OpenCV overrides the published 640-square input metadata at runtime.
        # Make the same convolutional graph accept padded camera dimensions;
        # weights and operations remain unchanged, and no model file is written.
        for index, name in ((2, "height"), (3, "width")):
            model.graph.input[0].type.tensor_type.shape.dim[index].dim_param = name
        del model.graph.value_info[:]
        for output in model.graph.output:
            output.type.tensor_type.shape.dim[1].dim_param = "anchors_" + output.name
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        self.session = ort.InferenceSession(
            model.SerializeToString(),
            options,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {"use_tf32": 0, "cudnn_conv_algo_search": "HEURISTIC"},
                )
            ],
        )
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA detector initialization failed; no CPU fallback")
        self.session.disable_fallback()
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [
            f"{name}_{stride}"
            for name in ("cls", "obj", "bbox", "kps")
            for stride in (8, 16, 32)
        ]

    def setInputSize(self, size):
        self.size = size

    def detect(self, frame):
        height, width = frame.shape[:2]
        padded_height, padded_width = (height + 31) // 32 * 32, (width + 31) // 32 * 32
        padded = cv2.copyMakeBorder(
            frame,
            0,
            padded_height - height,
            0,
            padded_width - width,
            cv2.BORDER_CONSTANT,
            value=0,
        )
        outputs = self.session.run(
            self.output_names, {self.input_name: cv2.dnn.blobFromImage(padded)}
        )
        faces = []
        for index, stride in enumerate((8, 16, 32)):
            scores = np.sqrt(
                np.clip(outputs[index].reshape(-1), 0, 1)
                * np.clip(outputs[index + 3].reshape(-1), 0, 1)
            )
            selected = np.flatnonzero(scores >= 0.9)
            if not len(selected):
                continue
            boxes = outputs[index + 6].reshape(-1, 4)[selected]
            landmarks = outputs[index + 9].reshape(-1, 10)[selected]
            columns = padded_width // stride
            grid = np.stack((selected % columns, selected // columns), axis=1).astype(
                np.float32
            )
            centers = (grid + boxes[:, :2]) * stride
            sizes = np.exp(boxes[:, 2:]) * stride
            landmarks = (landmarks + np.tile(grid, (1, 5))) * stride
            faces.extend(
                np.concatenate(
                    (centers - sizes / 2, sizes, landmarks, scores[selected, None]),
                    axis=1,
                )
            )
        if not faces:
            return 1, None
        faces = np.asarray(faces, dtype=np.float32)
        if len(faces) > 1:
            keep = cv2.dnn.NMSBoxes(
                faces[:, :4].astype(int).tolist(),
                faces[:, 14].tolist(),
                0.9,
                0.3,
                eta=1.0,
                top_k=5000,
            )
            faces = faces[np.asarray(keep, dtype=int).reshape(-1)]
        return 1, faces
