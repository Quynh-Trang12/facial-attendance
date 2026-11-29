"""Test-only recording substitute for the actual stdio worker and frozen model."""

import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path.cwd()))

from phase2_worker import ROOT, Rejected, load_runtime, serve
from src.audio import load_audio


class FixtureMicrophone:
    def __init__(self, control, config):
        self.control = control
        self.config = config

    def status(self):
        return {
            "permission": "synthetic",
            "device": "Fixture WAV",
            "sample_rate": 24000,
        }

    def record(self, cancelled):
        command = self.control.read_text().strip()
        if command == "denied":
            raise Rejected("microphone_denied", "Synthetic permission denial.")
        if command == "block":
            cancelled.wait(8)
            raise Rejected("cancelled", "Synthetic capture cancelled.")
        started = perf_counter()
        paced = command == "paced"
        if paced:
            if cancelled.wait(4.0):
                raise Rejected("cancelled", "Synthetic capture cancelled.")
            command = "query-similar.wav"
        audio = load_audio(ROOT / "fixtures" / command, self.config)
        return audio, (perf_counter() - started) * 1000


if __name__ == "__main__":
    model = load_runtime(Path(sys.argv[1]))
    source, output = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr
    serve(model, FixtureMicrophone(Path(sys.argv[2]), model.audio), source, output)
