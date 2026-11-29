"""Check prefix decisions against the unchanged uniform-64 camera reference.

This is regression analysis of previously inspected recordings, not threshold
selection or an independent estimate of webcam accuracy.
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from facial_attendance.liveness.inference.median_evidence import median_evidence  # noqa: E402 — direct CLI source bootstrap


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Refusing to overwrite an analysis report")
    recordings = json.loads((args.input / "recordings.json").read_text())
    frames = defaultdict(list)
    with (args.input / "frames.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            frames[row["trial_id"]].append(row)
    trials = []
    for trial in recordings["trials"]:
        dense = frames[trial["trial_id"]]
        if len(dense) != trial["decoded_frames"]:
            raise ValueError("Incomplete frame evidence")
        selected = dense[:: max(1, math.ceil(len(dense) / 64))][:64]
        scores = []
        first = None
        prefix_status = []
        for index, row in enumerate(selected):
            score = row.get("spoof_score")
            if score is not None:
                scores.append(score)
            evidence = median_evidence(
                scores,
                remaining_frames=len(selected) - index - 1,
                threshold=recordings["threshold"],
            )
            if first is None and evidence.status != "uncertain":
                first = {
                    "sampled_frames": index + 1,
                    "timestamp_s": row["timestamp_s"],
                    **asdict(evidence),
                }
            prefix_status.append(
                "uncertain"
                if not scores
                else "spoof"
                if median(scores) >= recordings["threshold"]
                else "live"
            )
        expected = trial["status"]
        if evidence.status != expected or (
            first is not None and first["status"] != expected
        ):
            raise ValueError(
                f"Replay/early-decision disagrees with original trial {trial['trial_id']}"
            )
        last_wrong = max(
            (i for i, status in enumerate(prefix_status) if status != expected),
            default=-1,
        )
        trials.append(
            {
                "trial_id": trial["trial_id"],
                "kind": trial["kind"],
                "subject_id": trial["subject_id"],
                "reference_status": expected,
                "recording_sha256": trial["recording_sha256"],
                "planned_samples": len(selected),
                "valid_samples": len(scores),
                "exact_early_decision": first,
                "earliest_observed_stable_prefix": last_wrong + 2,
                "observed_stable_prefix_limit": "Retrospective observation, not a guarantee on future inputs.",
            }
        )
    report = {
        "scope": "Frozen model, preprocessing, threshold and uniform-64 sample indices. Previously exposed 25 recordings; no threshold tuning or independent holdout.",
        "reference_replay_agreement": sum(
            t["reference_agreement"] for t in recordings["trials"]
        ),
        "exact_early_agreement": sum(
            t["exact_early_decision"] is not None
            and t["exact_early_decision"]["status"] == t["reference_status"]
            for t in trials
        ),
        "threshold": recordings["threshold"],
        "bindings": recordings["bindings"],
        "planned_samples": sum(t["planned_samples"] for t in trials),
        "early_samples": sum(
            t["exact_early_decision"]["sampled_frames"] for t in trials
        ),
        "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in ("trials", "bindings")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
