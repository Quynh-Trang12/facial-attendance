"""Benchmark the integrated stdio client/worker with the test-only WAV microphone."""

import json
import os
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from facial_attendance.ui.voice_client import VoiceClient
from tests.test_phase2_voice import BUNDLE, CLAIM, FIXTURE_WORKER, VOICE, wait_for


def summarize(samples):
    return {
        "count": len(samples),
        "median": median(samples),
        "min": min(samples),
        "max": max(samples),
        "p95": quantiles(samples, n=100, method="inclusive")[94],
    }


def benchmark():
    from pathlib import Path

    cold, cached, warm, health = [], [], [], []
    with TemporaryDirectory() as location:
        path = Path(location)
        database, control = path / "profiles.sqlite3", path / "audio-source"
        command = [str(VOICE), "-B", str(FIXTURE_WORKER), str(database), str(control)]

        def run(cache, warm_requests=False):
            with patch.dict(os.environ, {"NUMBA_CACHE_DIR": str(cache)}):
                started = monotonic()
                client = VoiceClient(command, BUNDLE)
                try:
                    boot = wait_for(client, "boot", 36)
                    assert boot["ok"], boot
                    startup_ms = (monotonic() - started) * 1000

                    def call(operation, **fields):
                        request = client.request(operation, **CLAIM.binding, **fields)
                        reply = wait_for(client, request)
                        assert reply["ok"] and reply["id"] == request, reply
                        return reply

                    if not warm_requests:
                        return startup_ms, None
                    enrollment = {
                        "enrollment": "latency-fixture",
                        "consent": True,
                        "name": CLAIM.name,
                    }
                    for index in (1, 2, 3):
                        control.write_text(f"reference-{index}.wav")
                        assert (
                            call("enroll_sample", **enrollment, sample=index)["result"][
                                "samples"
                            ]
                            == index
                        )
                    call("enroll_commit", **enrollment)
                    control.write_text("query-similar.wav")
                    for _ in range(5):
                        call("verify")
                    for _ in range(30):
                        reply = call("verify")
                        assert reply["result"]["matched"] is True
                        warm.append(
                            {
                                "inference_ms": reply["result"]["inference_ms"],
                                "request_ms": reply["round_trip_ms"],
                                "ipc_overhead_ms": reply["round_trip_ms"]
                                - reply["worker_ms"],
                            }
                        )
                        reply = call("health")
                        health.append(reply["round_trip_ms"])
                    control.write_text("paced")
                    paced = call("verify")
                    return startup_ms, {
                        "recording_ms": paced["result"]["recording_ms"],
                        "inference_ms": paced["result"]["inference_ms"],
                        "request_ms": paced["round_trip_ms"],
                    }
                finally:
                    client.close()
                    client._thread.join(4)
                    assert client._done.is_set()

        for index in range(3):
            cache = path / f"empty-{index}"
            cache.mkdir()
            cold.append(run(cache)[0])
        for index in range(3):
            startup, paced = run(cache, warm_requests=index == 2)
            cached.append(startup)
    return {
        "audio_source": "Synthetic WAV reference fixtures; no physical capture or camera.",
        "startup_empty_jit_cache_ms": summarize(cold),
        "startup_populated_jit_cache_ms": summarize(cached),
        "warm": {key: summarize([sample[key] for sample in warm]) for key in warm[0]},
        "warm_health_round_trip_ms": summarize(health),
        "paced_four_second_audio_substitute_ms": paced,
        "raw": {
            "startup_empty_ms": cold,
            "startup_cached_ms": cached,
            "warm": warm,
            "health_ms": health,
        },
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
