"""Bounded stdio transport for the optional local speaker-verification worker."""

import json
import os
import select
import subprocess
import time
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from uuid import uuid4

MAX_FRAME = 4096
BOOT_TIMEOUT = 35
REQUEST_TIMEOUT = 12


def error_event(identifier, code, message):
    return {"id": identifier, "ok": False, "error": {"code": code, "message": message}}


class WorkerProtocolError(ValueError):
    pass


class VoiceClient:
    def __init__(
        self,
        command,
        cwd,
        *,
        boot_timeout=BOOT_TIMEOUT,
        request_timeout=REQUEST_TIMEOUT,
    ):
        self._commands = Queue(maxsize=4)
        self._events = Queue(maxsize=8)
        self._stopped = Event()
        self._done = Event()
        self._boot_timeout = boot_timeout
        self._request_timeout = request_timeout
        self._thread = Thread(
            target=self._run, args=(command, cwd), name="voice-client"
        )
        self._thread.start()

    @classmethod
    def local(cls, database, device=None):
        project = Path(__file__).resolve().parents[3]
        runtime = project / "voice_runtime"
        command = [
            str(project / ".venv-voice/bin/python"),
            "-B",
            "phase2_worker.py",
            "--database",
            str(database),
        ]
        if device is not None:
            command.extend(["--device", str(device)])
        return cls(command, runtime)

    def request(self, operation, **payload):
        if self._stopped.is_set() or self._done.is_set():
            return None
        identifier = uuid4().hex
        frame = self._frame(identifier, operation, payload)
        try:
            self._commands.put_nowait((identifier, frame))
        except Full:
            return None
        return identifier

    def poll(self):
        while True:
            try:
                yield self._events.get_nowait()
            except Empty:
                return

    def close(self):
        """Schedule shutdown and bounded reaping without waiting in the GUI callback."""
        self._stopped.set()

    @staticmethod
    def _frame(identifier, operation, payload):
        frame = (
            json.dumps(
                {"id": identifier, "op": operation, **payload}, allow_nan=False
            ).encode()
            + b"\n"
        )
        if len(frame) > MAX_FRAME:
            raise ValueError("Voice request is too large.")
        return frame

    @staticmethod
    def _response(line, pending):
        try:
            message = json.loads(line)
            identifier = message["id"]
            ok = message["ok"]
            if (
                not isinstance(identifier, str)
                or identifier not in pending
                or type(ok) is not bool
                or not isinstance(message["result" if ok else "error"], dict)
            ):
                raise ValueError
            if not ok:
                if not all(
                    isinstance(message["error"].get(key), str)
                    for key in ("code", "message")
                ):
                    raise ValueError
        except (KeyError, ValueError, TypeError, UnicodeError) as error:
            raise WorkerProtocolError(
                "Malformed or uncorrelated voice response."
            ) from error
        return message

    def _run(self, command, cwd):
        process = None
        pending = {"boot": (time.monotonic(), self._boot_timeout)}
        buffer = bytearray()
        shutdown_at = None
        try:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                env={
                    key: value
                    for key, value in os.environ.items()
                    if key not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"}
                },
            )
            while True:
                now = time.monotonic()
                if self._stopped.is_set() and shutdown_at is None:
                    process.stdin.write(self._frame("shutdown", "shutdown", {}))
                    process.stdin.flush()
                    pending["shutdown"] = (now, 1.5)
                    shutdown_at = now
                if shutdown_at is None and "boot" not in pending and len(pending) < 4:
                    try:
                        identifier, frame = self._commands.get_nowait()
                    except Empty:
                        pass
                    else:
                        process.stdin.write(frame)
                        process.stdin.flush()
                        pending[identifier] = (now, self._request_timeout)
                if shutdown_at is not None:
                    if now - shutdown_at > 1.5:
                        break
                elif any(now - started > limit for started, limit in pending.values()):
                    raise TimeoutError
                if not select.select([process.stdout], [], [], 0.025)[0]:
                    continue
                chunk = os.read(process.stdout.fileno(), MAX_FRAME)
                if not chunk:
                    if shutdown_at is not None:
                        break
                    raise EOFError
                buffer.extend(chunk)
                while b"\n" in buffer:
                    line, _, remainder = buffer.partition(b"\n")
                    buffer = bytearray(remainder)
                    if len(line) >= MAX_FRAME:
                        raise WorkerProtocolError(
                            "Voice response exceeded its size limit."
                        )
                    response = self._response(line, pending)
                    received = time.monotonic()
                    identifier = response["id"]
                    started, _ = pending.pop(identifier)
                    if identifier == "shutdown":
                        return
                    if shutdown_at is None:
                        response["round_trip_ms"] = (received - started) * 1000
                        self._events.put_nowait(response)
                    if identifier == "boot" and not response["ok"]:
                        return
                if len(buffer) >= MAX_FRAME:
                    raise WorkerProtocolError("Voice response exceeded its size limit.")
        except (OSError, EOFError, TimeoutError, WorkerProtocolError, Full) as error:
            if shutdown_at is None:
                if isinstance(error, TimeoutError):
                    code, message = (
                        "timeout",
                        "Voice worker did not respond before the deadline.",
                    )
                elif isinstance(error, WorkerProtocolError):
                    code, message = "protocol_error", str(error)
                else:
                    code, message = (
                        "worker_unavailable",
                        "Voice worker could not start or stopped responding.",
                    )
                try:
                    self._events.put_nowait(error_event("worker", code, message))
                except Full:
                    pass
        finally:
            if process is not None:
                process.stdin.close()
                process.stdout.close()
                try:
                    process.wait(timeout=0.4)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=0.4)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            self._done.set()
