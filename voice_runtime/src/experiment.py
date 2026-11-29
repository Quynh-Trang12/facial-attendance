"""Reproducible experiment I/O and cohort descriptions."""

import csv
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform

from .common import OUTPUTS, ROOT, digest_file, read_json
from .dataset import MANIFEST, stats
from .protocol import split_speakers


def now():
    return datetime.now(timezone.utc).isoformat()


def environment():
    names = [
        "numpy", "scipy", "scikit-learn", "librosa", "soundfile", "sounddevice", "joblib",
        "matplotlib", "threadpoolctl", "numba", "soxr", "nbformat", "nbclient", "ipykernel",
    ]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": {name: version(name) for name in names},
    }


def experiment_cohort(config):
    manifest = read_json(MANIFEST)
    ids, splits = split_speakers(
        manifest["records"], config["seed"], config["train_fraction"], config["validation_fraction"],
    )
    return manifest, ids, splits


def code_signature():
    filenames = [
        "train.py", "evaluate.py", "src/audio.py", "src/cache.py", "src/protocol.py",
        "src/metrics.py", "src/inference.py", "src/experiment.py", "src/profiles.py",
    ]
    return {name: digest_file(ROOT / name) for name in filenames}


def split_summary(records, features):
    accepted = [record for record in records if record["id"] in features]
    return {"original": stats(records), "usable": stats(accepted)}


def trial_summary(trials, records):
    chapters = {record["id"]: record["chapter"] for record in records}
    genuine = [trial for trial in trials if trial.label == 1]
    impostor = [trial for trial in trials if trial.label == 0]
    return {
        "genuine": len(genuine),
        "impostor": len(impostor),
        "genuine_all_references_cross_chapter": sum(
            all(chapters[trial.query] != chapters[ref] for ref in trial.references)
            for trial in genuine
        ),
        "genuine_any_reference_cross_chapter": sum(
            any(chapters[trial.query] != chapters[ref] for ref in trial.references)
            for trial in genuine
        ),
        "genuine_by_speaker": dict(sorted(Counter(trial.speaker for trial in genuine).items())),
        "impostor_by_claim": dict(sorted(Counter(trial.claimed for trial in impostor).items())),
    }


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    first = rows[0]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=first.keys())
        writer.writeheader()
        writer.writerows(rows)


def trial_rows(trials, scores, threshold):
    return [{**asdict(trial), "references": "|".join(trial.references),
             "score": float(score), "threshold": threshold, "accepted": int(score >= threshold)}
            for trial, score in zip(trials, scores, strict=True)]
