"""Select and freeze a Phase 1.1 policy from saved validation scores only."""

import csv
from fractions import Fraction
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.common import MODELS, OUTPUTS, digest_file, read_json, write_json
from src.experiment import write_rows

PHASE = Path(__file__).resolve().parent
FREEZE = PHASE / "threshold_freeze.json"
HOLDOUT = {
    "subset": "LibriSpeech test-clean",
    "archive": "https://www.openslr.org/resources/12/test-clean.tar.gz",
    "md5": "32fa31d27d2e1cad72775fee3f4849a9",
    "reference_count": 3,
    "queries_per_speaker": 20,
    "seed": 42,
    "rule": "Identities must be disjoint from every dev-clean split; score only this frozen policy.",
}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def get_scores(rows):
    labels = np.array([int(row["label"]) for row in rows])
    scores = np.array([float(row["score"]) for row in rows])
    if not np.isfinite(scores).all() or set(labels) != {0, 1}:
        raise ValueError("Both verification classes and finite saved scores are required.")
    return labels, scores


def metrics(labels, scores, threshold):
    accepted = scores >= threshold
    fp = int(np.count_nonzero(accepted & (labels == 0)))
    fn = int(np.count_nonzero(~accepted & (labels == 1)))
    n_negative = int(np.count_nonzero(labels == 0))
    n_positive = int(np.count_nonzero(labels == 1))
    tn, tp = n_negative - fp, n_positive - fn
    return {
        "threshold": float(threshold), "impostor": n_negative, "genuine": n_positive,
        "false_accepts": fp, "false_rejects": fn, "true_rejects": tn, "true_accepts": tp,
        "far": fp / n_negative, "frr": fn / n_positive,
        "accuracy": (tn + tp) / (n_negative + n_positive),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / n_positive,
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


def sweep(labels, scores):
    thresholds = np.r_[np.nextafter(scores.max(), np.inf), np.unique(scores)[::-1]]
    return [metrics(labels, scores, threshold) for threshold in thresholds]


def exact_rates(row):
    return (Fraction(row["false_accepts"], row["impostor"]),
            Fraction(row["false_rejects"], row["genuine"]))


def choose_eer_point(rows):
    def sort_key(row):
        far, frr = exact_rates(row)
        return abs(far - frr), far + frr, -row["threshold"]
    return min(rows, key=sort_key)


def choose_constrained(rows, limit):
    eligible = [row for row in rows if exact_rates(row)[0] <= limit]
    return min(eligible, key=lambda row: (row["false_rejects"], row["false_accepts"], -row["threshold"]))


def interpolated_eer(rows):
    previous = rows[0]
    for point in rows[1:]:
        far, frr = exact_rates(point)
        if far >= frr:
            old_far, old_frr = exact_rates(previous)
            fraction = (old_frr - old_far) / ((far - frr) - (old_far - old_frr))
            return float(old_far + fraction * (far - old_far))
        previous = point
    raise ValueError("The validation threshold sweep has no EER crossing.")


def calibrate():
    model = read_json(MODELS / "frozen.json")
    scores_file = OUTPUTS / f"validation_{model['candidate']}.csv"
    scores_hash = digest_file(scores_file)
    model_path = MODELS / "speaker_verifier.joblib"
    if digest_file(model_path) != model["model_sha256"]:
        raise ValueError("The original Joblib artifact does not match its freeze.")
    labels, scores = get_scores(read_rows(scores_file))
    sweep_rows = sweep(labels, scores)
    original = metrics(labels, scores, model["threshold"])
    rows = [{"point": "original", **original},
            {"point": "eer", **choose_eer_point(sweep_rows)}]
    for percentage in (10, 5, 1):
        rows.append({
            "point": f"far_at_most_{percentage}pct",
            **choose_constrained(sweep_rows, Fraction(percentage, 100)),
        })
    recommendation = next(row for row in rows if row["point"] == "far_at_most_5pct")
    freeze = {
        "phase": "1.1",
        "status": "experimental_voice_attendance_operating_point",
        "model_candidate": model["candidate"],
        "model_sha256": model["model_sha256"],
        "original_freeze_sha256": digest_file(MODELS / "frozen.json"),
        "validation_scores_file": scores_file.name,
        "validation_scores_sha256": scores_hash,
        "calibration_code_sha256": digest_file(Path(__file__)),
        "threshold": recommendation["threshold"],
        "original_threshold": model["threshold"],
        "selection": "Lowest validation FRR at empirical FAR at most 5%; ties favor fewer false accepts then higher threshold.",
        "rationale": "5% materially tightens validation FAR without the high validation false rejection burden of the 1% candidate.",
        "score_rule": "Accept when the unrounded mean of three decision scores is at least the frozen threshold.",
        "validation": recommendation,
        "validation_roc_auc": float(roc_auc_score(labels, scores)),
        "validation_interpolated_eer": interpolated_eer(sweep_rows),
        "independent_evaluation_plan": HOLDOUT,
    }
    if FREEZE.exists():
        existing = read_json(FREEZE)
        if {key: value for key, value in existing.items() if key != "frozen_at_utc"} != freeze:
            raise ValueError("Phase 1.1 is already frozen with different calibration inputs or policy.")
    else:
        write_json(FREEZE, {**freeze, "frozen_at_utc": datetime.now(timezone.utc).isoformat()})
    write_rows(PHASE / "threshold_comparison.csv", rows)
    write_rows(PHASE / "validation_threshold_sweep.csv", sweep_rows)
    for row in rows:
        print(f"{row['point']}: {row['threshold']:.17g} | FAR {row['far']:.3%} | FRR {row['frr']:.3%}")
    print(f"Validation-only policy frozen at {freeze['threshold']:.17g}.")


if __name__ == "__main__":
    calibrate()
