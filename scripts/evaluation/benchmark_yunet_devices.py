"""Compare end-to-end YuNet CPU/CUDA latency on checksum-bound camera frames."""

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(os.environ["GPU_JOB_OUTPUT"]) / "benchmark.json"
    if output.exists():
        parser.error("Refusing to overwrite existing benchmark evidence")

    import cv2
    import onnxruntime as ort
    import torch

    from facial_attendance.liveness.dataset_files import file_sha256
    from facial_attendance.liveness.models.face_detector import (
        DEFAULT_MODEL,
        YuNetFaceDetector,
    )

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    detectors = {device: YuNetFaceDetector(device=device) for device in ("cpu", "cuda")}
    reference_path = (
        ROOT
        / "evidence/liveness/liveness-continuation/camera-evaluation/6715d53461e6d123d34ca714c7b24b8b66a726949889bcf4f72955fceb1aa430/latest.json"
    )
    reference = json.loads(reference_path.read_text())
    frames = []
    for trial in reference["trials"]:
        video = ROOT / "data/liveness/camera-trials" / (trial["trial_id"] + ".mp4")
        if file_sha256(video) != trial["recording_sha256"]:
            raise ValueError(f"Recording checksum mismatch: {video.name}")
        capture = cv2.VideoCapture(str(video))
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            for index in (0, count // 2, max(0, count - 2)):
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(
                        f"Cannot read benchmark frame: {video.name}:{index}"
                    )
                frames.append((trial["trial_id"], index, frame))
        finally:
            capture.release()
    for _, _, frame in frames[:3]:
        for detector in detectors.values():
            detector.detect(frame, with_landmarks=True)
    rows = []
    for name, index, frame in frames:
        times = {"cpu": [], "cuda": []}
        results = {}
        for repeat in range(5):
            for device in ("cpu", "cuda") if repeat % 2 == 0 else ("cuda", "cpu"):
                started = perf_counter()
                results[device] = detectors[device].detect(frame, with_landmarks=True)
                times[device].append((perf_counter() - started) * 1000)
        rows.append(
            {
                "trial": name,
                "frame_index": index,
                "shape": list(frame.shape),
                "cpu_ms": times["cpu"],
                "cuda_ms": times["cuda"],
                **results,
            }
        )
    report = {
        "scope": "75 video frames, five alternating repetitions after warmup; resize, transfers, inference, decoding and NMS included; no camera/Tk FPS claim.",
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "ort": ort.__version__,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "source_model_sha256": file_sha256(DEFAULT_MODEL),
        "reference_sha256": file_sha256(reference_path),
        "source_sha256": {
            str(path.relative_to(ROOT)): file_sha256(path)
            for path in (
                Path(__file__),
                ROOT / "src/facial_attendance/liveness/models/face_detector.py",
                ROOT / "src/facial_attendance/liveness/models/yunet_cuda.py",
            )
        },
        "rows": rows,
        "face_count_agreement": sum(
            len(row["cpu"]) == len(row["cuda"]) for row in rows
        ),
        "exact_integer_box_agreement": sum(
            [x[0] for x in row["cpu"]] == [x[0] for x in row["cuda"]] for row in rows
        ),
    }
    for device in detectors:
        values = sorted(value for row in rows for value in row[device + "_ms"])
        report[device] = {
            "calls": len(values),
            "median_ms": median(values),
            "p95_ms": values[int(0.95 * (len(values) - 1))],
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "rows"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
