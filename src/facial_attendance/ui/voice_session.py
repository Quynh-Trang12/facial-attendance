"""Bind voice operations to the live attendance gate on the GUI thread."""

import sqlite3
from dataclasses import dataclass
from math import isfinite
from time import monotonic
from uuid import uuid4

THRESHOLD = 0.1328387753555281
RECORD_SECONDS = 4


class SimulationStore:
    def _insert(self, *_args):
        raise sqlite3.OperationalError("Experimental mode cannot write attendance.")


def simulation_paths(artifacts):
    directory = artifacts / "experimental-multimodal"
    paths = (directory / "face.sqlite3", directory / "voice.sqlite3")
    if (
        artifacts.is_symlink()
        or directory.is_symlink()
        or any(
            path.is_symlink()
            or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1))
            for path in paths
        )
    ):
        raise ValueError("Use separate local demo databases.")
    return paths


@dataclass(frozen=True)
class FaceClaim:
    session: str
    attempt: str
    identity: str
    registration: str
    name: str

    @property
    def binding(self):
        return {
            "identity": self.identity,
            "registration": self.registration,
            "session": f"{self.session}/{self.attempt}",
        }


@dataclass(frozen=True)
class PendingVoice:
    identifier: str
    operation: str
    claim: FaceClaim | None
    started: float


class VoiceSession:
    def __init__(self, client, *, clock=monotonic):
        self.client = client
        self.clock = clock
        self.ready = False
        self.microphone = {}
        self.claim = None
        self.profile = None
        self.pending = None
        self.deferred = None
        self.intent = None
        self.draining = None
        self.enrollment = None
        self.samples = 0
        self.message = "Starting voice worker…"
        self.combined_success = False
        self.score = None

    @property
    def idle(self):
        return (
            self.pending is None
            and self.intent is None
            and self.deferred is None
            and self.draining is None
        )

    @property
    def capturing(self):
        return self.pending is not None and self.pending.operation in {
            "enroll_sample",
            "verify",
        }

    def cancel(self, message="Voice operation cancelled."):
        outstanding = self.pending
        if outstanding is not None and outstanding.claim is not None:
            self.draining = outstanding.identifier
            self.pending = None
        if self.draining is not None or self.enrollment is not None:
            self.client.request(
                "cancel",
                target=self.draining or uuid4().hex,
                enrollment=self.enrollment,
            )
        self.intent = self.deferred = self.enrollment = None
        self.samples = 0
        self.message = message
        self.score = None
        self.combined_success = False

    def close(self):
        self.cancel()
        self.client.close()

    def begin_enrollment(self, claim):
        if (
            self.ready
            and self.idle
            and self.claim is not None
            and self.claim == claim
            and self.profile is False
            and self.enrollment is None
        ):
            self.enrollment = uuid4().hex
            self.samples = 0
            self.intent = "enroll_sample"
            self.combined_success = False
            self.score = None
            self.message = "Waiting for a current live face to record sample 1/3."

    def action(self, operation):
        if not self.ready or not self.idle:
            return
        if operation == "health":
            self._send(operation)
        elif self.claim is not None:
            allowed = (
                operation in {"verify", "delete"}
                and self.profile is True
                and self.enrollment is None
                or operation == "enroll_sample"
                and self.enrollment is not None
                and self.samples < 3
            )
            if allowed:
                self.intent = operation
                self.score = None
                self.combined_success = False
                self.message = "Waiting for a current live face."

    def update(self, continuity, current):
        if continuity != self.claim:
            if self.ready:
                self.cancel(
                    "Live face or session changed. A fresh voice attempt is required."
                    if self.claim is not None
                    else "Waiting for a verified live face."
                )
            self.claim = continuity
            self.profile = None
        for response in self.client.poll():
            self._receive(response)
        if current is None or current != self.claim:
            return
        if self.deferred is not None:
            operation, result = self.deferred
            self.deferred = None
            self._complete(operation, result)
        if not self.ready or self.pending is not None or self.draining is not None:
            return
        if self.intent is not None:
            operation, self.intent = self.intent, None
            self._send(operation, current)
        elif self.profile is None:
            self._send("lookup", current)

    def _send(self, operation, claim=None):
        data = claim.binding if claim is not None else {}
        if operation in {"enroll_sample", "enroll_commit"}:
            data.update(
                enrollment=self.enrollment,
                name=claim.name,
                consent=True,
                sample=self.samples + 1,
            )
        try:
            identifier = self.client.request(operation, **data)
        except ValueError:
            identifier = None
        if identifier is None:
            self.message = "Voice Verification Unavailable · Request could not be sent."
            if operation == "lookup":
                self.profile = "error"
            return
        self.pending = PendingVoice(identifier, operation, claim, self.clock())
        if operation == "enroll_sample":
            self.message = f"Recording sample {self.samples + 1}/3…"
        elif operation == "enroll_commit":
            self.message = "Saving completed voice profile…"
        elif operation == "verify":
            self.message = "Recording voice…"

    def _receive(self, message):
        identifier = message["id"]
        if identifier in {"boot", "worker"}:
            if message["ok"]:
                self._update_health(message["result"])
                self.message = (
                    "Start an experimental session, then show one registered live face."
                )
            else:
                self.ready = False
                self.claim = self.pending = self.deferred = self.intent = (
                    self.draining
                ) = self.enrollment = None
                self.samples = 0
                self.profile = self.score = None
                self.combined_success = False
                self._failure(message["error"])
            return
        if identifier == self.draining:
            self.draining = None
            return
        pending = self.pending
        if pending is None or identifier != pending.identifier:
            return
        self.pending = None
        operation, claim = pending.operation, pending.claim
        if operation == "health":
            if message["ok"]:
                self._update_health(message["result"])
            else:
                self._failure(message["error"])
            return
        if claim != self.claim:
            return
        if not message["ok"]:
            error = message["error"]
            if operation == "lookup":
                self.profile = (
                    False if error.get("code") == "missing_profile" else "error"
                )
            if operation == "verify" and error.get("code") == "missing_profile":
                self.profile = False
            if operation == "enroll_commit" or error.get("code") in {
                "identity_changed",
                "profile_exists",
            }:
                self.cancel()
            self._failure(error)
            return
        result = message["result"]
        if any(result.get(key) != expected for key, expected in claim.binding.items()):
            if operation == "lookup":
                self.profile = "error"
            self._failure(
                {
                    "code": "protocol_error",
                    "message": "Voice result identity or session did not match.",
                }
            )
            return
        if operation == "lookup":
            self.profile = (
                result["exists"] if type(result.get("exists")) is bool else "error"
            )
            self.message = (
                "Voice profile available."
                if self.profile is True
                else (
                    "No voice profile. Enrollment is optional."
                    if self.profile is False
                    else "Voice Verification Unavailable · Invalid profile response."
                )
            )
        elif operation == "delete":
            if result.get("deleted") is True:
                self.profile = False
                self.message = "Voice profile deleted."
            else:
                self._failure(
                    {"code": "protocol_error", "message": "Invalid deletion response."}
                )
        else:
            self.deferred = operation, result

    def _complete(self, operation, result):
        if operation == "verify":
            score, threshold, matched = (
                result.get("score"),
                result.get("threshold"),
                result.get("matched"),
            )
            if (
                type(score) is not float
                or not isfinite(score)
                or threshold != THRESHOLD
                or type(matched) is not bool
                or matched != (score >= THRESHOLD)
            ):
                self._failure(
                    {
                        "code": "protocol_error",
                        "message": "Invalid voice decision response.",
                    }
                )
                return
            self.score = score
            self.combined_success = matched
            self.message = (
                "Voice Match · Combined verification passed (simulation)."
                if matched
                else "Voice Mismatch."
            )
        elif operation == "enroll_commit" and result.get("enrolled") is True:
            self.enrollment = None
            self.samples = 0
            self.profile = True
            self.message = "Voice profile saved for this registered identity."
        elif (
            operation == "enroll_sample"
            and type(result.get("samples")) is int
            and result["samples"] == self.samples + 1
        ):
            self.samples = result["samples"]
            if self.samples == 3:
                self.intent = "enroll_commit"
            else:
                self.message = (
                    f"Sample {self.samples}/3 accepted. Record the next sample."
                )
        else:
            self.cancel()
            self._failure(
                {"code": "protocol_error", "message": "Invalid enrollment response."}
            )

    def _update_health(self, result):
        self.ready = (
            result.get("ready") is True and result.get("threshold") == THRESHOLD
        )
        microphone = result.get("microphone")
        self.microphone = {}
        if isinstance(microphone, dict):
            permission, device = microphone.get("permission"), microphone.get("device")
            if isinstance(permission, str):
                self.microphone["permission"] = permission
            if isinstance(device, str):
                self.microphone["device"] = device

    def _failure(self, error):
        self.combined_success = False
        self.score = None
        code, detail = error["code"], error["message"]
        if code == "microphone_denied":
            self.microphone["permission"] = "denied"
        prefix = {
            "invalid_audio": "Invalid Audio",
            "missing_profile": "No voice profile",
            "cancelled": "Voice operation cancelled",
        }.get(code, "Voice Verification Unavailable")
        self.message = f"{prefix} · {detail}"
