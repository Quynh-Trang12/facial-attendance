"""Replay the 25 checksum-bound camera recordings through GUI crop inference.

Preserves the model, transform and threshold. Saves every frame score so the
original uniform-64 median and exact early-stop bounds can be checked without
rerunning a model or treating correlated frames as independent trials.
"""

import argparse
import json
import math
import os
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--detector-device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    output = args.output or Path(os.environ["GPU_JOB_OUTPUT"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "frames.jsonl").exists():
        parser.error("Refusing to overwrite existing frame evidence")

    import cv2
    import torch

    from facial_attendance.liveness.dataset_files import file_sha256
    from facial_attendance.ui.diagnostics import Diagnostics
    from facial_attendance.ui.liveness_preview import ReleasedLiveness
    from facial_attendance.ui.recognition_adapter import TrainedPreviewAdapters
    from facial_attendance.ui.webcam_prototype import PrototypeController, StubAdapters

    if not torch.cuda.is_available():
        parser.error("CUDA is required for this replay; no CPU fallback")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    reference_path = (
        ROOT
        / "evidence/liveness/liveness-continuation/camera-evaluation/6715d53461e6d123d34ca714c7b24b8b66a726949889bcf4f72955fceb1aa430/latest.json"
    )
    reference = json.loads(reference_path.read_text())
    checkpoint = ROOT / "artifacts/models/liveness/liveness-inference.pt"
    detector = ROOT / "artifacts/detectors/face_detection_yunet_2023mar.onnx"
    release = ReleasedLiveness(
        checkpoint, detector, device="cuda", detector_device=args.detector_device
    )
    stub = StubAdapters("Live match")
    stub.diagnostics = Diagnostics()
    bindings = {
        "reference_sha256": file_sha256(reference_path),
        "checkpoint_sha256": file_sha256(checkpoint),
        "detector_sha256": file_sha256(detector),
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(),
        "detector_device": args.detector_device,
        "source_sha256": {
            str(path.relative_to(ROOT)): file_sha256(path)
            for path in (
                Path(__file__),
                ROOT / "src/facial_attendance/ui/liveness_preview.py",
                ROOT / "src/facial_attendance/liveness/models/face_detector.py",
                ROOT / "src/facial_attendance/liveness/models/yunet_cuda.py",
                ROOT / "src/facial_attendance/liveness/models/binary_model.py",
                ROOT / "src/facial_attendance/liveness/inference/liveness_adapter.py",
            )
        },
    }
    trials, benchmark_inputs = [], []
    with (output / "frames.jsonl").open("x") as stream:
        for declared in reference["trials"]:
            video = (
                ROOT / "data/liveness/camera-trials" / (declared["trial_id"] + ".mp4")
            )
            if file_sha256(video) != declared["recording_sha256"]:
                raise ValueError(f"Recording checksum mismatch: {video.name}")
            capture = cv2.VideoCapture(str(video))
            if not capture.isOpened():
                raise ValueError(f"Cannot open {video.name}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            rows, index, last_at = [], 0, -1.0
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    if not math.isfinite(timestamp) or timestamp <= last_at:
                        timestamp = index / fps
                    if timestamp <= last_at:
                        raise ValueError("Non-monotonic video timestamps")
                    last_at = timestamp
                    started = perf_counter()
                    boxes = release.detect(frame)
                    detection_ms = (perf_counter() - started) * 1000
                    prediction = {"status": "uncertain", "spoof_score": None}
                    parity_difference = None
                    if len(boxes) == 1:
                        request = PrototypeController().begin_capture(frame, boxes)
                        _, prediction = release.evaluate((request, stub, False))
                        if not rows or len(benchmark_inputs) == len(trials):
                            # First scorable frame per clip: compare the full-frame
                            # adapter with the GUI's independently located crop.
                            release.adapter.detector = release.detector
                            direct = release.adapter.predict_frame(frame)
                            if direct["status"] != prediction["status"]:
                                raise ValueError("GUI/full-frame inference disagrees")
                            parity_difference = abs(
                                direct["spoof_score"] - prediction["spoof_score"]
                            )
                            if len(benchmark_inputs) == len(trials):
                                benchmark_inputs.append(
                                    (declared["trial_id"], frame.copy())
                                )
                    row = {
                        "trial_id": declared["trial_id"],
                        "subject_id": declared["subject_id"],
                        "kind": declared["kind"],
                        "frame_index": index,
                        "timestamp_s": timestamp,
                        "face_count": len(boxes),
                        "detection_ms": detection_ms,
                        "gui_fullframe_score_difference": parity_difference,
                        **prediction,
                    }
                    rows.append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    index += 1
            finally:
                capture.release()
            every = max(1, math.ceil(index / 64))
            sampled = rows[::every][:64]
            scores = [
                row["spoof_score"] for row in sampled if row["spoof_score"] is not None
            ]
            score = median(scores) if scores else None
            status = (
                "uncertain"
                if score is None
                else "spoof"
                if score >= reference["threshold"]
                else "live"
            )
            trials.append(
                {
                    **declared,
                    "decoded_frames": index,
                    "fps": fps,
                    "duration_s": last_at,
                    "replayed_uniform64_median": score,
                    "replayed_status": status,
                    "reference_agreement": status == declared["status"],
                }
            )
            stream.flush()
            print(
                f"{len(trials)}/25 scored: {video.name}; {index} frames; {status}",
                flush=True,
            )
    (output / "recordings.json").write_text(
        json.dumps(
            {
                "bindings": bindings,
                "threshold": reference["threshold"],
                "trials": trials,
            },
            indent=2,
        )
        + "\n"
    )

    # Actual Face/Emotion CPU cost is included here; dense scoring above only
    # benchmarks liveness. Empty-gallery matching is not a whole-app FPS test.
    adapters = TrainedPreviewAdapters(
        ROOT / "artifacts/models/recognition/face-recognition-resnet18.pt",
        emotion_checkpoint=ROOT / "artifacts/models/emotion/best.pt",
        crop_to_detector_box=True,
    )
    adapters.diagnostics = Diagnostics(True)
    timings = []
    for device in ("cpu", "cuda"):
        model = (
            release
            if device == "cuda"
            else ReleasedLiveness(
                checkpoint,
                detector,
                device=device,
                detector_device=args.detector_device,
            )
        )
        for _ in range(3):
            frame = benchmark_inputs[0][1]
            request = PrototypeController().begin_capture(frame, model.detect(frame))
            model.evaluate((request, adapters, True))
        for trial_id, frame in benchmark_inputs:
            for emotion in (False, True):
                for _ in range(3):
                    if device == "cuda":
                        torch.cuda.synchronize()
                    start = perf_counter()
                    boxes = model.detect(frame)
                    detected_at = perf_counter()
                    request = PrototypeController().begin_capture(frame, boxes)
                    _, prediction = model.evaluate((request, adapters, emotion))
                    if device == "cuda":
                        torch.cuda.synchronize()
                    finished = perf_counter()
                    timings.append(
                        {
                            "trial_id": trial_id,
                            "device": device,
                            "emotion": emotion,
                            "detection_ms": (detected_at - start) * 1000,
                            "models_ms": (finished - detected_at) * 1000,
                            "liveness_ms": prediction.get("liveness_ms"),
                            "total_ms": (finished - start) * 1000,
                        }
                    )
        print(f"Pipeline benchmark complete: {device}", flush=True)
    (output / "pipeline.json").write_text(
        json.dumps(
            {
                "bindings": bindings,
                "scope": "Actual video frames, real CPU Face/Emotion and explicit liveness device; no native UI, camera capture or populated-gallery throughput measurement.",
                "timings": timings,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
