"""Private stdio worker for the frozen speaker verifier."""

import argparse
import ctypes as c
import fcntl
import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter

from outputs.phase11.microphone import policy_verifier
from outputs.phase11.portability_probe import check_pins
from src.audio import InvalidAudio, extract_features, extract_file
from src.common import ROOT, digest_file
from src.inference import score_query
from src.profiles import MissingProfile, ProfileError

MAX_FRAME = 4096
MODEL_SHA = "a108b58f092fca561cc96bfa2f2d358ab24724f6004304f652ae8c70038c246a"
FREEZE_SHA = "fec49119a1f8639d5b1e866fe8226a5dfdce2f26a7436cf46de9664b13b99c00"
THRESHOLD = 0.1328387753555281
RECORD_SECONDS = 4


class Rejected(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def load_runtime(database):
    check_pins()
    if (
        digest_file(ROOT / "models/speaker_verifier.joblib") != MODEL_SHA
        or digest_file(ROOT / "outputs/phase11/threshold_freeze.json") != FREEZE_SHA
    ):
        raise ValueError("Voice artifact checksum mismatch.")
    verifier, _ = policy_verifier(database)
    if verifier.threshold != THRESHOLD:
        raise ValueError("Voice threshold mismatch.")
    import numpy as np
    from threadpoolctl import threadpool_limits

    # Hold the limit throughout the worker lifetime, including the warm-up.
    threadpool_limits(limits=2)
    fixtures = ROOT / "fixtures"
    references = np.stack(
        [
            extract_file(fixtures / f"reference-{index}.wav", verifier.audio)
            for index in range(1, 4)
        ]
    )
    query = extract_file(fixtures / "query-similar.wav", verifier.audio)
    if abs(score_query(verifier.model, references, query) - 4.0205126955823065) > 5e-5:
        raise ValueError("Voice warm-up score differs from the frozen fixture.")
    return verifier


def microphone_permission():
    """Query current macOS permission without requesting access or opening a stream."""
    if sys.platform != "darwin":
        return "unknown"
    try:
        objc = c.CDLL("/usr/lib/libobjc.A.dylib")
        av = c.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
        objc.objc_getClass.argtypes, objc.objc_getClass.restype = (
            (c.c_char_p,),
            c.c_void_p,
        )
        objc.sel_registerName.argtypes, objc.sel_registerName.restype = (
            (c.c_char_p,),
            c.c_void_p,
        )
        status = c.CFUNCTYPE(c.c_long, c.c_void_p, c.c_void_p, c.c_void_p)(
            ("objc_msgSend", objc)
        )
        state = status(
            objc.objc_getClass(b"AVCaptureDevice"),
            objc.sel_registerName(b"authorizationStatusForMediaType:"),
            c.c_void_p.in_dll(av, "AVMediaTypeAudio"),
        )
        return {0: "not_determined", 1: "restricted", 2: "denied", 3: "authorized"}.get(
            state, "unknown"
        )
    except (OSError, ValueError, AttributeError):
        return "unknown"


class Microphone:
    def __init__(self, device, lock_path):
        import sounddevice as sd

        self.sd = sd
        self.device = device
        self.lock_path = lock_path

    def status(self):
        permission = microphone_permission()
        try:
            device = self.sd.query_devices(self.device, "input")
            rate = round(device["default_samplerate"])
            self.sd.check_input_settings(
                device=self.device, samplerate=rate, channels=1, dtype="float32"
            )
            return {
                "permission": permission,
                "device": device["name"],
                "sample_rate": rate,
            }
        except (self.sd.PortAudioError, ValueError):
            return {"permission": permission, "device": None, "sample_rate": None}

    def record(self, cancelled):
        import numpy as np

        if cancelled.is_set():
            raise Rejected("cancelled", "Recording cancelled.")
        status = self.status()
        if status["permission"] in {"denied", "restricted"}:
            raise Rejected(
                "microphone_denied",
                "Allow microphone access for the launching app in macOS Settings.",
            )
        if not status["device"]:
            raise Rejected(
                "microphone_unavailable", "No compatible microphone is available."
            )
        rate = status["sample_rate"]
        frames = RECORD_SECONDS * rate
        samples = np.empty((frames, 1), dtype=np.float32)
        started = perf_counter()
        self.lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.lock_path.open("ab") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise Rejected(
                    "busy", "Another session is using the microphone."
                ) from error
            try:
                with self.sd.InputStream(
                    device=self.device, samplerate=rate, channels=1, dtype="float32"
                ) as stream:
                    for start in range(0, frames, max(1, rate // 10)):
                        if cancelled.is_set():
                            raise Rejected("cancelled", "Recording cancelled.")
                        length = min(max(1, rate // 10), frames - start)
                        chunk, overflow = stream.read(length)
                        if overflow:
                            raise InvalidAudio(
                                "Microphone capture overflowed. Try again."
                            )
                        samples[start : start + length] = chunk
            except self.sd.PortAudioError as error:
                denied = microphone_permission() in {"denied", "restricted"}
                code = "microphone_denied" if denied else "microphone_unavailable"
                raise Rejected(
                    code, "Could not open or read the microphone."
                ) from error
        return (samples, rate), (perf_counter() - started) * 1000


def text_field(request, key, size):
    value = request.get(key)
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= size
        or value.strip() != value
    ):
        raise Rejected("bad_request", f"Invalid {key}.")
    return value


def binding(request):
    identity = text_field(request, "identity", 512)
    registration = text_field(request, "registration", 100)
    session = text_field(request, "session", 100)
    key = hashlib.sha256(
        json.dumps([identity, registration], ensure_ascii=True).encode()
    ).hexdigest()
    return identity, registration, session, key


class Worker:
    def __init__(self, verifier, microphone, send):
        self.verifier = verifier
        self.microphone = microphone
        self.send = send
        self.lock = Lock()
        self.active = None
        self.enrollment = None

    def health(self):
        return {
            "ready": True,
            "threshold": self.verifier.threshold,
            "microphone": self.microphone.status(),
        }

    def dispatch(self, operation, request, cancelled):
        if operation == "health":
            return self.health()
        person = binding(request)
        identity, registration, session, key = person
        common = {
            "identity": identity,
            "registration": registration,
            "session": session,
        }
        store = self.verifier.store
        if operation in {"lookup", "verify", "delete"}:
            try:
                store.get(key)
            except MissingProfile:
                if operation == "lookup":
                    return {**common, "exists": False}
                raise
            if operation == "lookup":
                return {**common, "exists": True}
            if operation == "delete":
                store.delete(key)
                return {**common, "deleted": True}
            audio, elapsed = self.microphone.record(cancelled)
            if cancelled.is_set():
                raise Rejected("cancelled", "Verification cancelled.")
            result = self.verifier.verify_speaker(key, audio)
            if result.error:
                raise Rejected(
                    result.error, result.detail or "Voice verification failed."
                )
            return {
                **common,
                "score": result.score,
                "threshold": result.threshold,
                "matched": result.matched,
                "inference_ms": result.processing_ms,
                "recording_ms": elapsed,
            }
        if operation not in {"enroll_sample", "enroll_commit"}:
            raise Rejected("bad_request", "Unknown operation.")
        token = text_field(request, "enrollment", 64)
        name = text_field(request, "name", 100)
        if request.get("consent") is not True:
            raise Rejected(
                "consent_required", "Explicit voice enrollment consent is required."
            )
        with self.lock:
            if operation == "enroll_sample" and request.get("sample") == 1:
                if self.enrollment is None:
                    try:
                        store.get(key)
                    except MissingProfile:
                        self.enrollment = (token, person, name, [])
                    else:
                        raise Rejected(
                            "profile_exists",
                            "This registered identity already has a voice profile.",
                        )
            current = self.enrollment
            if current is None or current[:3] != (token, person, name):
                raise Rejected(
                    "identity_changed",
                    "Enrollment is bound to another identity or session.",
                )
            vectors = current[3]
            if operation == "enroll_commit":
                if len(vectors) != 3 or cancelled.is_set():
                    raise Rejected(
                        "incomplete_enrollment", "Three valid samples are required."
                    )
                store.enroll(key, name, vectors, consent=True)
                self.enrollment = None
                return {**common, "enrolled": True}
            if (
                type(request.get("sample")) is not int
                or request["sample"] != len(vectors) + 1
                or len(vectors) >= 3
            ):
                raise Rejected("bad_request", "Wrong enrollment sample number.")
        audio, elapsed = self.microphone.record(cancelled)
        started = perf_counter()
        vector = extract_features(*audio, self.verifier.audio)
        with self.lock:
            if cancelled.is_set() or self.enrollment is not current:
                raise Rejected("cancelled", "Enrollment sample cancelled.")
            vectors.append(vector)
        return {
            **common,
            "samples": len(vectors),
            "recording_ms": elapsed,
            "inference_ms": (perf_counter() - started) * 1000,
        }

    def start(self, identifier, operation, request, received):
        def job():
            try:
                data = self.dispatch(operation, request, cancelled)
                response = {"ok": True, "result": data}
            except Rejected as error:
                response = failure(error.code, str(error))
            except InvalidAudio as error:
                response = failure("invalid_audio", str(error))
            except MissingProfile:
                response = failure(
                    "missing_profile", "No voice profile for this registered identity."
                )
            except ProfileError as error:
                response = failure("invalid_profile", str(error))
            except (
                OSError,
                RuntimeError,
                sqlite3.Error,
                TypeError,
                ValueError,
            ) as error:
                print(
                    f"Voice operation {operation}: {type(error).__name__}",
                    file=sys.stderr,
                )
                response = failure("processing_error", "Voice operation failed.")
            with self.lock:
                self.send(
                    {
                        "id": identifier,
                        **response,
                        "worker_ms": (perf_counter() - received) * 1000,
                    }
                )
                self.active = None

        with self.lock:
            if self.active is not None:
                self.send(
                    {
                        "id": identifier,
                        **failure("busy", "A voice operation is in progress."),
                    }
                )
                return
            cancelled = Event()
            thread = Thread(target=job, daemon=True, name="voice-operation")
            self.active = (identifier, cancelled, thread)
            thread.start()

    def cancel(self, target=None, enrollment=None):
        with self.lock:
            if self.active is not None and (target is None or target == self.active[0]):
                self.active[1].set()
            if target is None or (
                self.enrollment is not None and self.enrollment[0] == enrollment
            ):
                self.enrollment = None
            return self.active[2] if self.active is not None else None


def failure(code, message):
    return {"ok": False, "error": {"code": code, "message": message}}


def serve(verifier, microphone, source, output):
    output_lock = Lock()

    def send(response):
        frame = (
            json.dumps(response, ensure_ascii=True, allow_nan=False).encode() + b"\n"
        )
        with output_lock:
            output.write(frame)
            output.flush()

    worker = Worker(verifier, microphone, send)
    send({"id": "boot", "ok": True, "result": worker.health()})
    try:
        while line := source.readline(MAX_FRAME + 1):
            if len(line) > MAX_FRAME or not line.endswith(b"\n"):
                send({"id": None, **failure("bad_request", "Invalid message length.")})
                break
            received = perf_counter()
            identifier = None
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise Rejected("bad_request", "A request must be an object.")
                identifier = text_field(request, "id", 64)
                operation = text_field(request, "op", 32)
                if operation == "cancel":
                    worker.cancel(
                        text_field(request, "target", 64), request.get("enrollment")
                    )
                    send({"id": identifier, "ok": True, "result": {}})
                elif operation == "shutdown":
                    thread = worker.cancel()
                    if thread is not None:
                        thread.join(timeout=0.8)
                    send({"id": identifier, "ok": True, "result": {}})
                    break
                else:
                    worker.start(identifier, operation, request, received)
            except (Rejected, UnicodeError, json.JSONDecodeError):
                send({"id": identifier, **failure("bad_request", "Malformed request.")})
    finally:
        worker.cancel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--device", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    source, output = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr
    try:
        verifier = load_runtime(args.database)
        microphone = Microphone(
            args.device, args.database.with_name(".microphone.lock")
        )
    except (OSError, ImportError, RuntimeError, ValueError) as error:
        print(f"Voice worker startup: {error}", file=sys.stderr)
        output.write(
            json.dumps(
                {
                    "id": "boot",
                    **failure(
                        "startup_failed", "Check voice dependencies and artifacts."
                    ),
                }
            ).encode()
            + b"\n"
        )
        output.flush()
        return 1
    serve(verifier, microphone, source, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
