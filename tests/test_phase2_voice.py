"""Regression coverage for the experimental voice worker and face-session boundary."""

import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch

from facial_attendance.attendance.verification import AttendanceVerification
from facial_attendance.ui.voice_client import VoiceClient
from facial_attendance.ui.voice_session import (
    THRESHOLD,
    FaceClaim,
    SimulationStore,
    VoiceSession,
    simulation_paths,
)
from facial_attendance.ui.webcam_app import main
from facial_attendance.ui.webcam_prototype import Completion, PrototypeController
from tests.test_attendance import BOX, FRAME, PERSON
from tests.test_attendance_verification_candidate import (
    REGISTRATION_RELEASE,
    prediction,
)

ROOT = Path(__file__).resolve().parents[1]
VOICE = ROOT / ".venv-voice/bin/python"
BUNDLE = ROOT / "voice_runtime"
FIXTURE_WORKER = Path(__file__).with_name("phase2_voice_fixture_worker.py")
CLAIM = FaceClaim("session", "attempt", "person-1", "registration-1", "Same Name")


def wait_for(client, identifier, timeout=15):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        for message in client.poll():
            if message["id"] == identifier or message["id"] == "worker":
                return message
        sleep(0.005)
    raise AssertionError(f"Timed out waiting for {identifier}.")


class FakeClient:
    def __init__(self):
        self.requests = []
        self.events = []

    def request(self, operation, **payload):
        identifier = str(len(self.requests) + 1)
        self.requests.append((identifier, operation, payload))
        return identifier

    def poll(self):
        yield from self.events
        self.events.clear()

    def respond(self, result, identifier=None):
        self.events.append(
            {"id": identifier or self.requests[-1][0], "ok": True, "result": result}
        )

    def close(self):
        pass


class VoiceSessionTests(unittest.TestCase):
    def setUp(self):
        self.channel = FakeClient()
        self.model = VoiceSession(self.channel)
        self.channel.respond({"ready": True, "threshold": THRESHOLD}, "boot")
        self.model.update(CLAIM, CLAIM)
        self.assertEqual(self.channel.requests[-1][1:], ("lookup", CLAIM.binding))

    def lookup(self, exists=True):
        self.channel.respond({**CLAIM.binding, "exists": exists})
        self.model.update(CLAIM, CLAIM)

    def verification(self):
        self.lookup()
        self.model.action("verify")
        self.model.update(CLAIM, None)
        self.assertEqual(self.channel.requests[-1][1], "lookup")
        self.model.update(CLAIM, CLAIM)
        identifier, op, fields = self.channel.requests[-1]
        self.assertEqual((op, fields), ("verify", CLAIM.binding))
        return identifier

    def decision(self, identifier, *, score=THRESHOLD + 1, claim=CLAIM):
        self.channel.respond(
            {
                **claim.binding,
                "score": score,
                "threshold": THRESHOLD,
                "matched": score >= THRESHOLD,
            },
            identifier,
        )

    def test_current_face_required_at_start_and_at_consumption(self):
        identifier = self.verification()
        self.decision(identifier)
        self.model.update(CLAIM, None)
        self.assertFalse(self.model.combined_success)
        self.model.update(CLAIM, CLAIM)
        self.assertTrue(self.model.combined_success)

    def test_face_loss_during_recording_rejects_match(self):
        identifier = self.verification()
        self.decision(identifier)
        self.model.update(None, None)
        self.assertFalse(self.model.combined_success)
        self.assertEqual(self.channel.requests[-1][1], "cancel")

    def test_identity_change_drops_stale_voice_result_even_with_same_display_name(self):
        identifier = self.verification()
        self.decision(identifier)
        other = replace(CLAIM, identity="person-2")
        self.model.update(other, other)
        self.assertFalse(self.model.combined_success)
        self.assertEqual(self.channel.requests[-1][2]["identity"], other.identity)

    def test_session_end_or_new_attempt_invalidates_old_callback(self):
        identifier = self.verification()
        self.model.cancel()
        self.decision(identifier)
        second = replace(CLAIM, session="next")
        self.model.update(second, second)
        self.assertFalse(self.model.combined_success)
        self.assertIsNone(self.model.score)

    def test_voice_mismatch_and_invalid_identity_never_pass(self):
        identifier = self.verification()
        self.decision(identifier, score=THRESHOLD - 0.01)
        self.model.update(CLAIM, CLAIM)
        self.assertIn("Voice Mismatch", self.model.message)
        self.assertFalse(self.model.combined_success)
        self.model.action("verify")
        self.model.update(CLAIM, CLAIM)
        self.decision(
            self.channel.requests[-1][0], claim=replace(CLAIM, registration="another")
        )
        self.model.update(CLAIM, CLAIM)
        self.assertFalse(self.model.combined_success)
        self.assertIn("did not match", self.model.message)

    def test_missing_profile_cannot_verify_and_enrollment_waits_for_three_valid_samples(
        self,
    ):
        self.lookup(False)
        self.model.action("verify")
        self.model.update(CLAIM, CLAIM)
        self.assertEqual(self.channel.requests[-1][1], "lookup")
        self.model.begin_enrollment(replace(CLAIM, registration="another"))
        self.assertIsNone(self.model.enrollment)
        self.model.begin_enrollment(CLAIM)
        self.model.update(CLAIM, CLAIM)
        for number in (1, 2, 3):
            self.assertEqual(self.channel.requests[-1][1], "enroll_sample")
            self.assertEqual(self.channel.requests[-1][2]["sample"], number)
            self.channel.respond({**CLAIM.binding, "samples": number})
            self.model.update(CLAIM, CLAIM)
            if number < 3:
                self.model.action("enroll_sample")
                self.model.update(CLAIM, CLAIM)
        self.assertEqual(self.channel.requests[-1][1], "enroll_commit")
        self.channel.respond({**CLAIM.binding, "enrolled": True})
        self.model.update(CLAIM, CLAIM)
        self.assertIs(self.model.profile, True)

    def test_worker_failure_during_verification_revokes_success(self):
        identifier = self.verification()
        self.channel.events.append(
            {
                "id": "worker",
                "ok": False,
                "error": {"code": "timeout", "message": "Timeout."},
            }
        )
        self.decision(identifier)
        self.model.update(CLAIM, CLAIM)
        self.model.update(CLAIM, CLAIM)
        self.assertFalse(self.model.combined_success)
        self.assertFalse(self.model.ready)
        self.assertIn("Unavailable", self.model.message)


class FaceGateIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.gallery = {PERSON.person_id: PERSON.name, "other": PERSON.name}
        self.verifier = AttendanceVerification(
            SimulationStore(),
            REGISTRATION_RELEASE,
            {
                "checkpoint_sha256": PERSON.checkpoint_sha256,
                "preprocessing_version": PERSON.preprocessing_version,
            },
            self.gallery.get,
            max_age_seconds=1.0,
            clock=lambda: self.now,
        )
        self.service = self.verifier.service
        self.service.start_session()
        self.verifier.sync_session()
        self.sequence = 0

    def observe(self, person=PERSON, score=0.05):
        self.now += 0.31
        self.sequence += 1
        request = PrototypeController().begin_capture(FRAME, [BOX])
        token = 1, self.sequence
        self.verifier.expect(token, request, self.now)
        return self.verifier.accept(
            token, request, (Completion(request.context, person),), prediction(score)
        )

    def test_requires_face_and_temporal_liveness_with_no_attendance_writer(self):
        for _ in range(4):
            self.assertFalse(self.observe())
            self.assertIsNone(self.verifier.voice_context(require_current=True))
        self.assertTrue(self.observe())
        context = self.verifier.voice_context(require_current=True)
        self.assertEqual(context[2], PERSON.person_id)
        self.verifier.pending_capture()
        self.assertEqual(self.verifier.voice_context(require_current=False), context)
        self.assertIsNone(self.verifier.voice_context(require_current=True))
        self.assertTrue(self.observe())
        self.assertEqual(self.service.record().code, "save_failed")
        self.assertIsNone(self.verifier.record_automatically())
        self.assertFalse(self.observe(score=0.99))
        self.assertIsNone(self.verifier.voice_context(require_current=False))

    def test_switching_faces_resets_attempt_even_with_same_name(self):
        for _ in range(5):
            self.observe()
        old = self.verifier.voice_context(require_current=True)
        other = replace(PERSON, person_id="other")
        self.assertFalse(self.observe(other))
        self.assertIsNone(self.verifier.voice_context(require_current=False))
        for _ in range(4):
            self.observe(other)
        new = self.verifier.voice_context(require_current=True)
        self.assertNotEqual(new[1], old[1])
        self.assertEqual(new[2], "other")
        self.verifier.invalidate("multiple_faces")
        self.assertIsNone(self.verifier.voice_context(require_current=False))

    def test_stale_capture_and_session_cancel_revoke_voice_context(self):
        for _ in range(5):
            self.observe()
        self.assertIsNotNone(self.verifier.voice_context(require_current=True))
        self.now += 0.501
        self.assertIsNone(self.verifier.voice_context(require_current=False))
        self.service.end_session()
        self.assertIsNone(self.verifier.voice_context(require_current=True))

    def test_cli_rejects_real_writer_overrides_and_group_mode_is_opt_in(self):
        for extra in (
            "--attendance",
            "--attendance-verification-test",
            "--attendance-auto-record-test",
        ):
            with self.subTest(extra=extra), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as caught:
                    main(["--local-workspace", "--experimental-multimodal", extra])
                self.assertEqual(caught.exception.code, 2)
        with patch("sys.stderr"), self.assertRaises(SystemExit) as caught:
            main(["--voice-device", "0"])
        self.assertEqual(caught.exception.code, 2)

    def test_group_preview_uses_original_generated_camera_without_voice_worker(self):
        module = "facial_attendance.ui.webcam_app"
        with (
            patch("tkinter.Tk") as root,
            patch(f"{module}.LiveWebcamApp") as app,
            patch.object(VoiceClient, "local") as worker,
        ):
            self.assertEqual(main(["--demo-camera"]), 0)
        self.assertEqual(app.call_args.args[1].__name__, "DemoCamera")
        self.assertIsNone(app.call_args.kwargs["voice"])
        self.assertIsNone(app.call_args.kwargs["attendance_verification"])
        root.return_value.after_idle.assert_called_once_with(app.return_value.start)
        worker.assert_not_called()

    def test_simulation_databases_reject_links_and_are_distinct(self):
        with TemporaryDirectory() as directory:
            artifacts = Path(directory)
            face, voice = simulation_paths(artifacts)
            self.assertNotEqual(face, voice)
            voice.parent.mkdir()
            unrelated = artifacts / "unrelated.sqlite3"
            unrelated.touch()
            voice.symlink_to(unrelated)
            with self.assertRaises(ValueError):
                simulation_paths(artifacts)
            voice.unlink()
            os.link(unrelated, voice)
            with self.assertRaises(ValueError):
                simulation_paths(artifacts)


class VoiceTransportTests(unittest.TestCase):
    def exercise_process(self, code):
        client = VoiceClient(
            [sys.executable, "-B", "-c", code],
            ROOT,
            boot_timeout=1,
            request_timeout=0.2,
        )
        self.addCleanup(client._thread.join, 4)
        self.addCleanup(client.close)
        boot = wait_for(client, "boot")
        self.assertTrue(boot["ok"])
        return client

    def test_correlates_response_written_in_multiple_pipe_chunks(self):
        client = self.exercise_process(
            "import json, sys, time\n"
            "print(json.dumps({'id': 'boot', 'ok': True, 'result': {}}), flush=True)\n"
            "for line in sys.stdin:\n"
            "    request = json.loads(line)\n"
            "    response = json.dumps({'id': request['id'], 'ok': True, 'result': {}})\n"
            "    for chunk in (response[:12], response[12:] + '\\n'):\n"
            "        sys.stdout.write(chunk); sys.stdout.flush(); time.sleep(.01)\n"
            "    if request['op'] == 'shutdown': break\n"
        )
        identifier = client.request("health")
        response = wait_for(client, identifier)
        self.assertEqual(response["id"], identifier)
        self.assertTrue(response["ok"])
        client.close()
        client._thread.join(4)
        self.assertTrue(client._done.is_set())

    def test_uncorrelated_ipc_response_is_rejected(self):
        client = self.exercise_process(
            'import sys; print(\'{"id":"boot","ok":true,"result":{}}\', flush=True); input(); '
            'print(\'{"id":"wrong","ok":true,"result":{}}\', flush=True)'
        )
        client.request("health")
        self.assertEqual(wait_for(client, "worker")["error"]["code"], "protocol_error")

    def test_timeout_and_worker_crash_are_structured(self):
        for instruction, expected in (
            ("import time; time.sleep(2)", "timeout"),
            ("sys.exit(7)", "worker_unavailable"),
        ):
            with self.subTest(expected=expected):
                client = self.exercise_process(
                    'import sys; print(\'{"id":"boot","ok":true,"result":{}}\', flush=True); input(); '
                    + instruction
                )
                client.request("health")
                self.assertEqual(wait_for(client, "worker")["error"]["code"], expected)

    def test_transport_never_waits_for_child_in_gui_call(self):
        client = self.exercise_process(
            'import sys,time; print(\'{"id":"boot","ok":true,"result":{}}\', flush=True); input(); time.sleep(.1)'
        )
        started = monotonic()
        client.request("verify")
        self.assertEqual(list(client.poll()), [])
        client.close()
        self.assertLess(monotonic() - started, 0.08)


@unittest.skipUnless(VOICE.is_file(), "Set up the isolated voice environment first")
class WorkerRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(self.enterContext(TemporaryDirectory()))
        self.database = self.scratch / "profile.sqlite3"
        self.control = self.scratch / "synthetic-input"
        self.client = VoiceClient(
            [
                str(VOICE),
                "-B",
                str(FIXTURE_WORKER),
                str(self.database),
                str(self.control),
            ],
            BUNDLE,
        )
        self.addCleanup(self.client._thread.join, 4)
        self.addCleanup(self.client.close)
        event = wait_for(self.client, "boot", 36)
        self.assertTrue(event["ok"], event)
        self.assertEqual(event["result"]["threshold"], THRESHOLD)

    def call(self, op, claim=CLAIM, **extra):
        identifier = self.client.request(op, **claim.binding, **extra)
        event = wait_for(self.client, identifier)
        self.assertEqual(event["id"], identifier)
        return event

    def enroll(self):
        info = {"enrollment": "fixture-session", "name": CLAIM.name, "consent": True}
        for sample in (1, 2, 3):
            self.control.write_text(f"reference-{sample}.wav")
            self.assertEqual(
                self.call("enroll_sample", **info, sample=sample)["result"]["samples"],
                sample,
            )
        self.assertFalse(self.call("lookup")["result"]["exists"])
        self.assertTrue(self.call("enroll_commit", **info)["result"]["enrolled"])

    def test_verified_model_enrollment_match_mismatch_invalid_and_delete(self):
        self.assertFalse(self.call("lookup")["result"]["exists"])
        self.assertEqual(self.call("verify")["error"]["code"], "missing_profile")
        self.enroll()
        for fixture, decision in (
            ("query-similar.wav", True),
            ("query-different.wav", False),
        ):
            self.control.write_text(fixture)
            result = self.call("verify")["result"]
            self.assertIs(result["matched"], decision)
            self.assertEqual(result["threshold"], THRESHOLD)
        self.control.write_text("silence.wav")
        self.assertEqual(self.call("verify")["error"]["code"], "invalid_audio")
        self.control.write_text("denied")
        self.assertEqual(self.call("verify")["error"]["code"], "microphone_denied")
        self.assertTrue(self.call("delete")["result"]["deleted"])
        self.assertFalse(self.call("lookup")["result"]["exists"])
        self.client.close()
        self.client._thread.join(4)
        self.assertTrue(self.client._done.is_set())

    def test_retry_cancellation_competing_operation_and_registration_binding(self):
        info = {"enrollment": "test", "name": CLAIM.name, "consent": True}
        self.assertEqual(
            self.call("enroll_sample", **{**info, "consent": False}, sample=1)["error"][
                "code"
            ],
            "consent_required",
        )
        self.control.write_text("silence.wav")
        self.assertEqual(
            self.call("enroll_sample", **info, sample=1)["error"]["code"],
            "invalid_audio",
        )
        self.control.write_text("reference-1.wav")
        self.assertTrue(self.call("enroll_sample", **info, sample=1)["ok"])
        self.assertEqual(
            self.call(
                "enroll_sample", replace(CLAIM, identity="another"), **info, sample=2
            )["error"]["code"],
            "identity_changed",
        )
        self.control.write_text("block")
        job = self.client.request("enroll_sample", **CLAIM.binding, **info, sample=2)
        self.assertEqual(self.call("verify")["error"]["code"], "busy")
        target = self.client.request(
            "cancel", target=job, enrollment=info["enrollment"]
        )
        observed = {}
        deadline = monotonic() + 5
        while len(observed) < 2 and monotonic() < deadline:
            observed.update({event["id"]: event for event in self.client.poll()})
            sleep(0.005)
        self.assertTrue(observed[target]["ok"])
        self.assertEqual(observed[job]["error"]["code"], "cancelled")
        self.assertFalse(self.call("lookup")["result"]["exists"])

    def test_no_profile_reuses_same_name_or_recreated_face_id(self):
        self.enroll()
        for claim in (
            replace(CLAIM, identity="another"),
            replace(CLAIM, registration="new-created-at"),
        ):
            self.assertFalse(self.call("lookup", claim)["result"]["exists"])
            self.assertEqual(
                self.call("verify", claim)["error"]["code"], "missing_profile"
            )


@unittest.skipUnless(VOICE.is_file(), "Set up the isolated voice environment first")
class WorkerIntegrityTests(unittest.TestCase):
    def test_corrupted_and_missing_model_never_reach_joblib_load(self):
        script = (
            "from pathlib import Path; from unittest.mock import patch; "
            "import phase2_worker as worker; "
            "patcher = patch.object(worker, 'digest_file', "
            "side_effect=FileNotFoundError if __import__('sys').argv[1]=='missing' else None, return_value='bad'); "
            "patcher.start(); worker.load_runtime(Path('/private/tmp/unused.sqlite3'))"
        )
        for case in ("missing", "altered"):
            with self.subTest(case=case):
                run = subprocess.run(
                    [str(VOICE), "-B", "-c", script, case],
                    cwd=BUNDLE,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(
                    "FileNotFoundError" if case == "missing" else "checksum mismatch",
                    run.stderr,
                )


@unittest.skipUnless(
    VOICE.is_file() and os.getenv("FA_NATIVE_ATTENDANCE_TESTS") == "1",
    "Native Tk and isolated voice runtime required",
)
class NativeGuiTests(unittest.TestCase):
    def test_generated_preview_remains_responsive_and_opens_no_physical_inputs(self):
        # Exercise Tk with a fresh process, as in the real launcher. Other native
        # widget tests in this suite create and tear down the default Tk root.
        child_flag = "FA_PHASE2_TK_SMOKE_CHILD"
        if os.getenv(child_flag) != "1":
            with TemporaryDirectory() as cache:
                run = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "unittest",
                        f"{__name__}.NativeGuiTests",
                        "-v",
                    ],
                    cwd=ROOT,
                    env={**os.environ, child_flag: "1", "NUMBA_CACHE_DIR": cache},
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            return

        import cv2

        from facial_attendance.ui import webcam_app

        observed = {"ticks": 0}
        original = webcam_app.LiveWebcamApp

        class ObservedApp(original):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                deadline = monotonic() + 42

                def observe():
                    observed["ticks"] += 1
                    view = self._voice_view
                    if view.model.ready or monotonic() >= deadline:
                        observed["ready"] = view.model.ready
                        observed["voice_status"] = view.model.message
                        observed["normal_writer"] = self._dashboard.attendance_view
                        view.session.invoke()
                        observed["session_started"] = (
                            view.attendance.service.session_id is not None
                        )
                        view.session.invoke()
                        observed["session_ended"] = (
                            view.attendance.service.session_id is None
                        )
                        self.close()
                    else:
                        self.root.after(30, observe)

                self.root.after(30, observe)

        with (
            patch.object(webcam_app, "LiveWebcamApp", ObservedApp),
            patch.object(
                cv2,
                "VideoCapture",
                side_effect=AssertionError("physical camera requested"),
            ),
        ):
            self.assertEqual(
                main(
                    [
                        "--demo-camera",
                        "--local-workspace",
                        "--experimental-multimodal",
                        "--face-checkpoint",
                        str(
                            ROOT
                            / "artifacts/models/recognition/face-recognition-resnet18.pt"
                        ),
                        "--emotion-checkpoint",
                        str(ROOT / "artifacts/models/emotion/best.pt"),
                    ]
                ),
                0,
            )
        self.assertGreaterEqual(observed["ticks"], 3)
        self.assertTrue(observed["ready"], observed["voice_status"])
        self.assertIsNone(observed["normal_writer"])
        self.assertTrue(observed["session_started"] and observed["session_ended"])
