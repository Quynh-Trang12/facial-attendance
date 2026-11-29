"""Local microphone capture shared by the enrollment and verification commands."""

from . import __doc__ as _demo_doc

import sounddevice as sd

from src.audio import InvalidAudio

RECORD_SECONDS = 4


def print_devices():
    print(sd.query_devices())
    print("Choose an input device index with --device.")


def confirm_consent(prompt):
    if input(f"{prompt} Type YES to consent: ").strip() != "YES":
        raise ValueError("Consent was declined. No audio was captured.")


def record(device=None):
    try:
        info = sd.query_devices(device, "input")
        rate = round(info["default_samplerate"])
        sd.check_input_settings(device=device, channels=1, dtype="float32", samplerate=rate)
        print(f"Recording for {RECORD_SECONDS} seconds. Speak now.", flush=True)
        samples = sd.rec(RECORD_SECONDS * rate, samplerate=rate, channels=1,
                         dtype="float32", device=device)
        status = sd.wait()
        if status:
            raise InvalidAudio(f"Microphone capture error: {status}")
        return samples, rate
    except sd.PortAudioError as exc:
        raise InvalidAudio(f"Microphone unavailable: {exc}") from exc
