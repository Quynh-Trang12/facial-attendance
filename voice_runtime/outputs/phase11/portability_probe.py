"""Compare deterministic numerical probes against Windows reference inference."""

import json
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.audio import extract_features
from src.common import DATA, digest_file, read_json, write_json
from src.inference import score_query

from .calibrate import PHASE
from .microphone import policy_verifier

REFERENCE = PHASE / "windows_parity_probe.json"


def run_probes():
    verifier, policy = policy_verifier()
    sample_rate = 24000
    t = np.arange(3 * sample_rate, dtype=np.float64) / sample_rate
    with threadpool_limits(limits=2):
        vectors = []
        for frequency in (130, 145, 175, 230, 275):
            # A deterministic numerical input for resampling and feature comparisons.
            signal = (0.2 * np.sin(2 * np.pi * frequency * t)
                      + 0.04 * np.sin(2 * np.pi * (frequency * 2 * t + 3 * t * t)))
            vectors.append(extract_features(signal.astype(np.float32), sample_rate, verifier.audio))
        scores = [score_query(verifier.model, np.stack(vectors[:3]), query) for query in vectors[3:]]
    return {
        "description": "Deterministic numerical input; independent of physical microphone testing.",
        "model_sha256": policy["model_sha256"], "threshold": verifier.threshold,
        "features": [item.tolist() for item in vectors], "scores": scores,
        "decisions": [score >= verifier.threshold for score in scores],
    }


def check_wheels():
    files = sorted((DATA / "phase11" / "macos-wheels").glob("*.whl"))
    if not files:
        raise ValueError("No macOS wheels were downloaded.")
    write_json(PHASE / "macos_wheel_hashes.json", {
        "target": "CPython 3.13, macOS 12+ ARM64; download resolution only",
        "sha256": {path.name: digest_file(path) for path in files},
    })
    print(f"Recorded SHA-256 for {len(files)} macOS and universal wheels.")


def check_pins():
    for line in (PHASE / "requirements.inference.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            name, pinned = line.split("==")
            if version(name) != pinned:
                raise ValueError(f"{name} differs from the pinned inference environment.")


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write-windows-reference", action="store_true")
    mode.add_argument("--record-macos-wheel-hashes", action="store_true")
    args = parser.parse_args()
    if args.record_macos_wheel_hashes:
        check_wheels()
        return
    check_pins()
    probe = run_probes()
    if args.write_windows_reference:
        with REFERENCE.open("x", encoding="utf-8") as file:
            import json
            json.dump(probe, file, indent=2, allow_nan=False)
            file.write("\n")
        print(f"Wrote reference probes to {REFERENCE}.")
        return
    expected = read_json(REFERENCE)
    for key in ("model_sha256", "threshold", "decisions"):
        if probe[key] != expected[key]:
            raise ValueError(f"Inference parity failed for {key}.")
    np.testing.assert_allclose(probe["features"], expected["features"], atol=2e-3, rtol=5e-5)
    np.testing.assert_allclose(probe["scores"], expected["scores"], atol=5e-5, rtol=0)
    print("Pinned dependency, feature, score and decision parity checks passed.")


if __name__ == "__main__":
    main()
