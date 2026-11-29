"""Enroll and manage local voice profiles."""

import argparse
import sqlite3

from demo.microphone import confirm_consent, print_devices, record
from src.audio import AudioConfig, InvalidAudio, extract_features
from src.inference import load_model
from src.profiles import ProfileStore, validate_identity

PROMPTS = (
    "Say your name and describe your morning.",
    "Describe a familiar place in a full sentence.",
    "Say what you will do later today in a full sentence.",
)


def enrollment(store, audio, profile_id, name, device):
    validate_identity(profile_id, name)
    if any(existing_id == profile_id for existing_id, _ in store.list()):
        raise ValueError("This profile ID already exists.")
    confirm_consent(
        "Enrollment captures three voice samples and stores their features locally. "
        "You can delete the profile with the delete command."
    )
    features = []
    for index, prompt in enumerate(PROMPTS, 1):
        while True:
            input(f"Sample {index}/3. {prompt} Press Enter when ready.")
            try:
                vector = extract_features(*record(device), audio)
            except InvalidAudio as exc:
                print(f"Invalid Audio. {exc}")
                if input("Type RETRY to try this sample again: ").strip() == "RETRY":
                    continue
                raise ValueError("Enrollment cancelled before saving.") from exc
            features.append(vector)
            print(f"Sample {index}/3 accepted.")
            break
    store.enroll(profile_id, name, features, consent=True)
    print(f"Enrolled {name} ({profile_id}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="Record three separate samples and create a profile.")
    add.add_argument("profile_id")
    add.add_argument("display_name")
    add.add_argument("--device", type=int, help="Microphone input device index.")
    commands.add_parser("list", help="List saved profiles.")
    commands.add_parser("devices", help="List audio devices.")
    delete = commands.add_parser("delete", help="Delete a saved profile.")
    delete.add_argument("profile_id")
    args = parser.parse_args()
    try:
        if args.command == "devices":
            print_devices()
            return 0
        if args.command in {"list", "delete"}:
            # Profile management remains available if the model has been removed.
            store = ProfileStore("")
            if args.command == "list":
                for profile_id, name in store.list():
                    print(f"{profile_id}\t{name}")
            else:
                store.delete(args.profile_id)
                print(f"Deleted {args.profile_id}.")
            return 0
        _, metadata = load_model()
        store = ProfileStore(metadata["feature_signature"], metadata["reference_count"])
        enrollment(store, AudioConfig(**metadata["audio"]), args.profile_id, args.display_name, args.device)
        return 0
    except (OSError, RuntimeError, ValueError, sqlite3.Error, EOFError, KeyboardInterrupt) as exc:
        print(f"Enrollment error. {exc or 'Cancelled.'}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
