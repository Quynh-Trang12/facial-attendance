"""Compare actual crop inference on CPU/CUDA with identical generated RGB inputs.

Measures preprocessing, transfer, model and result transfer; not webcam accuracy
or whole-app FPS. CUDA is explicit and never falls back to CPU.
"""

import argparse
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "artifacts/models/liveness/liveness-inference.pt",
    )
    parser.add_argument(
        "--devices", nargs="+", choices=("cpu", "cuda"), default=["cpu", "cuda"]
    )
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.iterations < 2 or args.warmup < 1:
        parser.error("Use at least two iterations and one warmup")
    output = args.output
    if output is None and os.environ.get("GPU_JOB_OUTPUT"):
        output = Path(os.environ["GPU_JOB_OUTPUT"]) / "liveness-benchmark.json"
    if output is None or output.exists():
        parser.error("Supply a new --output path (or GPU_JOB_OUTPUT)")
    import numpy as np
    import torch
    from PIL import Image

    from facial_attendance.liveness.dataset_files import file_sha256
    from facial_attendance.liveness.inference.liveness_adapter import LivenessAdapter

    if "cuda" in args.devices and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; no CPU fallback")
    torch.set_num_threads(1)
    images = [
        Image.fromarray(
            np.random.default_rng(seed).integers(0, 256, (280, 240, 3), dtype=np.uint8)
        )
        for seed in range(4)
    ]
    report = {
        "created_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "system": platform.platform(),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "source_sha256": {
            str(path.relative_to(ROOT)): file_sha256(path)
            for path in (
                Path(__file__),
                ROOT / "src/facial_attendance/liveness/inference/liveness_adapter.py",
                ROOT / "src/facial_attendance/ui/liveness_preview.py",
                ROOT / "src/facial_attendance/ui/runtime_trace.py",
            )
        },
        "torch_threads": 1,
        "scope": "Four seeded generated RGB crops; actual adapter including preprocessing and transfers. No physical face, spoof accuracy, camera or UI FPS measurement.",
        "warmup": args.warmup,
        "iterations": args.iterations,
        "devices": {},
    }
    reference = None
    for device in args.devices:
        adapter = LivenessAdapter(args.checkpoint, device=device)
        for i in range(args.warmup):
            adapter.predict_face(images[i % len(images)])
        timings, scores, decisions = [], [], []
        for i in range(args.iterations):
            if device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            prediction = adapter.predict_face(images[i % len(images)])
            if device == "cuda":
                torch.cuda.synchronize()
            timings.append((perf_counter() - start) * 1000)
            scores.append(prediction["spoof_score"])
            decisions.append(prediction["status"])
        ordered = sorted(timings)
        report["devices"][device] = {
            "hardware": torch.cuda.get_device_name()
            if device == "cuda"
            else platform.processor(),
            "precision": prediction["precision"],
            "mean_ms": sum(timings) / len(timings),
            "p50_ms": ordered[len(ordered) // 2],
            "p95_ms": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
            "scores": scores[:4],
            "decision_agreement_with_first_device": True
            if reference is None
            else reference[1] == decisions,
            "max_score_difference_with_first_device": 0
            if reference is None
            else max(abs(a - b) for a, b in zip(reference[0], scores, strict=True)),
        }
        if reference is None:
            reference = scores, decisions
        del adapter
    from facial_attendance.ui.runtime_trace import RuntimeTrace

    trace = RuntimeTrace(
        output.parent / "benchmark-trace.sqlite3",
        {"input": "generated", "benchmark": True},
    )
    times = []
    for i in range(500):
        start = perf_counter()
        trace.record(
            "inference", token=(1, i), score=0.5, inference_ms=4, reason="benchmark"
        )
        times.append((perf_counter() - start) * 1000)
    trace.close()
    report["trace_enqueue"] = {
        "n": len(times),
        "p95_ms": sorted(times)[int(len(times) * 0.95)],
        "mean_ms": sum(times) / len(times),
        "written": trace.written,
        "dropped": trace.dropped,
        "error": trace.error,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
