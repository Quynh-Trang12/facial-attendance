"""Run consent-based microphone trials with the frozen Phase 1.1 policy."""

import argparse
import csv
import sqlite3
from datetime import datetime
from pathlib import Path

from demo.microphone import confirm_consent, print_devices, record
from enroll import enrollment
from src.audio import InvalidAudio
from src.common import MODELS, ROOT, digest_file, read_json
from src.inference import SpeakerVerifier, load_model
from src.profiles import ProfileStore

from .calibrate import FREEZE, PHASE

PROFILES = ROOT / "profiles" / "phase11_voice_profiles.sqlite3"
TRIAL_LOG = PHASE / "microphone_trials.csv"
LOG_TEMPLATE = PHASE / "microphone_trials_template.csv"
FIELDS = (
    "timestamp_local", "session", "participant", "claimed_identity", "expected_relationship",
    "language", "condition", "input_device", "score", "threshold", "decision",
    "processing_ms", "error", "model_sha256", "threshold_freeze_sha256",
)


def policy_verifier(profiles=PROFILES):
    policy = read_json(FREEZE)
    model, original = load_model()
    if (policy["model_sha256"] != original["model_sha256"]
            or policy["original_freeze_sha256"] != digest_file(MODELS / "frozen.json")
            or policy["original_threshold"] != original["threshold"]):
        raise ValueError("The Phase 1.1 policy and original model artifacts do not match.")
    store = ProfileStore(original["feature_signature"], original["reference_count"], profiles)
    return SpeakerVerifier(model, {**original, "threshold": policy["threshold"]}, store), policy


def record_log(path, row):
    with path.open("a+", newline="", encoding="utf-8") as handle:
        handle.seek(0)
        header = next(csv.reader(handle), None)
        if header is not None and tuple(header) != FIELDS:
            raise ValueError("Microphone log has an unexpected header.")
        handle.seek(0, 2)
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if header is None:
            writer.writeheader()
        writer.writerow(row)


def verify_trial(args, log=TRIAL_LOG, profiles=PROFILES):
    decision, score, threshold, processing_ms, error, model_hash = "Verification Error", None, None, None, "", ""
    freeze_hash = ""
    try:
        verifier, policy = policy_verifier(profiles)
        threshold, model_hash = verifier.threshold, policy["model_sha256"]
        freeze_hash = digest_file(FREEZE)
        print(f"Operating threshold {threshold:.17g}")
        verifier.store.get(args.profile_id)
        confirm_consent("Verification captures four seconds for local comparison and logs the result.")
        input("Press Enter when ready. Follow the condition specified by the study operator.")
        result = verifier.verify_speaker(args.profile_id, record(args.device))
        score, processing_ms = result.score, result.processing_ms
        if result.error:
            decision = "Invalid Audio" if result.error == "invalid_audio" else "Verification Error"
            error = result.detail or result.error
        else:
            decision = "Voice Match" if result.matched else "Voice Mismatch"
    except InvalidAudio as exc:
        decision, error = "Invalid Audio", str(exc)
    except (OSError, RuntimeError, ValueError, sqlite3.Error, EOFError, KeyboardInterrupt) as exc:
        error = str(exc) or "Cancelled."
    record_log(log, {
        "timestamp_local": datetime.now().astimezone().isoformat(),
        "session": args.session, "participant": args.participant,
        "claimed_identity": args.profile_id, "expected_relationship": args.expected,
        "language": args.language, "condition": args.condition, "input_device": args.device,
        "score": score, "threshold": threshold, "decision": decision, "processing_ms": processing_ms,
        "error": error, "model_sha256": model_hash, "threshold_freeze_sha256": freeze_hash,
    })
    if score is not None:
        print(f"Verification score {score:.17g}")
    if processing_ms is not None:
        print(f"Processing time {processing_ms:.1f} ms")
    print(f"{decision}. {error}" if error else decision)
    print(f"Trial saved to {log}.")
    return {"Voice Match": 0, "Voice Mismatch": 1}.get(decision, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("devices", help="List audio input devices.")
    add = sub.add_parser("enroll", help="Enroll three separate voice samples after consent.")
    add.add_argument("profile_id")
    add.add_argument("display_name")
    add.add_argument("--device", type=int)
    check = sub.add_parser("verify", help="Verify one claimed profile and record the trial outcome.")
    check.add_argument("profile_id")
    check.add_argument("--device", type=int)
    check.add_argument("--session", required=True)
    check.add_argument("--participant", required=True, help="Pseudonymous speaker or input ID.")
    check.add_argument("--expected", required=True, choices=("genuine", "impostor", "invalid", "replay"))
    check.add_argument("--language", required=True, choices=("en", "vi", "none", "other"))
    check.add_argument("--condition", required=True)
    delete = sub.add_parser("delete", help="Delete the enrolled feature vectors.")
    delete.add_argument("profile_id")
    args = parser.parse_args()
    try:
        if args.command == "devices":
            print_devices()
        elif args.command == "delete":
            ProfileStore("", path=PROFILES).delete(args.profile_id)
            print(f"Deleted {args.profile_id}.")
        elif args.command == "enroll":
            verifier, _ = policy_verifier()
            enrollment(verifier.store, verifier.audio, args.profile_id, args.display_name, args.device)
        else:
            return verify_trial(args)
    except (OSError, RuntimeError, ValueError, sqlite3.Error, EOFError, KeyboardInterrupt) as exc:
        print(f"Microphone command failed. {exc or 'Cancelled.'}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
