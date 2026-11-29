"""Count consecutive frame predictions against each saved camera trial label.

Whole-recording labels are not independently verified frame-level annotations.
Missing/uncertain predictions break a streak; no frames are silently skipped.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def streaks(rows, expected):
    runs = []
    current = None
    for row in rows:
        state = row.get("status")
        correct = state == expected
        if current is None or current["correct"] != correct:
            current = {
                "correct": correct,
                "frames": 0,
                "first_frame": row["frame_index"],
                "last_frame": row["frame_index"],
                "start_s": row["timestamp_s"],
                "end_s": row["timestamp_s"],
            }
            runs.append(current)
        current["frames"] += 1
        current["last_frame"] = row["frame_index"]
        current["end_s"] = row["timestamp_s"]
    good = [run for run in runs if run["correct"]]
    bad = [run for run in runs if not run["correct"]]
    return {
        "frames": len(rows),
        "correct_frames": sum(run["frames"] for run in good),
        "uncertain_or_missing_frames": sum(
            row.get("status") not in ("live", "spoof") for row in rows
        ),
        "initial_correct_streak": runs[0]["frames"]
        if runs and runs[0]["correct"]
        else 0,
        "longest_correct_streak": max(
            good, key=lambda run: run["frames"], default=None
        ),
        "longest_incorrect_streak": max(
            bad, key=lambda run: run["frames"], default=None
        ),
        "first_correct_streak": good[0] if good else None,
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite existing evidence")
    reference_path = args.input / "recordings.json"
    frames_path = args.input / "frames.jsonl"
    reference = json.loads(reference_path.read_text())
    frames = defaultdict(list)
    for line in frames_path.read_text().splitlines():
        row = json.loads(line)
        frames[row["trial_id"]].append(row)
    trials = []
    for declared in reference["trials"]:
        rows = frames[declared["trial_id"]]
        if len(rows) != declared["decoded_frames"] or any(
            row["frame_index"] != index for index, row in enumerate(rows)
        ):
            raise ValueError("Missing or unordered dense frame evidence")
        for row in rows:
            score = row.get("spoof_score")
            if score is not None and row.get("status") in ("live", "spoof"):
                expected_status = "spoof" if score >= reference["threshold"] else "live"
                if row["status"] != expected_status:
                    raise ValueError(
                        "Saved frame label disagrees with frozen threshold"
                    )
        expected = "live" if declared["kind"] == "live" else "spoof"
        uniform = rows[:: max(1, math.ceil(len(rows) / 64))][:64]
        dense_streaks = streaks(rows, expected)
        uniform_streaks = streaks(uniform, expected)
        opposite = "spoof" if expected == "live" else "live"
        dense_streaks["longest_opposite_streak"] = streaks(rows, opposite)[
            "longest_correct_streak"
        ]
        uniform_streaks["longest_opposite_streak"] = streaks(uniform, opposite)[
            "longest_correct_streak"
        ]
        for group in (dense_streaks, uniform_streaks):
            run = group["longest_opposite_streak"]
            if run is not None:
                run.update(correct=False, predicted_status=opposite)
        trials.append(
            {
                "trial_id": declared["trial_id"],
                "kind": declared["kind"],
                "expected": expected,
                "recording_sha256": declared["recording_sha256"],
                "dense": dense_streaks,
                "uniform64": uniform_streaks,
            }
        )
    report = {
        "scope": "Saved per-frame CUDA AENet scores against whole-trial live/spoof labels; not independently annotated frame truth or webcam completion cadence. Dense streaks require consecutive decoded frames; uniform64 streaks require consecutive selected samples and span skipped camera frames.",
        "bindings": reference["bindings"],
        "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "threshold": reference["threshold"],
        "input_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (reference_path, frames_path)
        },
        "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for trial in trials:
        dense = trial["dense"]
        longest = dense["longest_correct_streak"]
        wrong = dense["longest_incorrect_streak"]
        print(
            trial["trial_id"],
            f"correct={dense['correct_frames']}/{dense['frames']}",
            f"longest_correct={longest['frames'] if longest else 0}",
            f"longest_incorrect={wrong['frames'] if wrong else 0}",
            f"uniform_longest_correct={trial['uniform64']['longest_correct_streak']['frames'] if trial['uniform64']['longest_correct_streak'] else 0}",
        )


if __name__ == "__main__":
    main()
