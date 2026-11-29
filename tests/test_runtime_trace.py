"""Persistent evidence joins and failure boundaries, independent of UI authority."""

import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from queue import Full
from unittest.mock import patch

from facial_attendance.ui.runtime_trace import RuntimeTrace, main


class RuntimeTraceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "runtime.sqlite3"

    def test_session_frame_and_attempt_join_survives_close_and_reopen(self):
        trace = RuntimeTrace(self.path, {"precision": "cpu_float32"})
        session = trace.session_id
        trace.record(
            "inference",
            token=(1, 8),
            capture_id="capture-a",
            score=0.8,
            threshold=0.46,
            inference_ms=50,
        )
        trace.record(
            "capture_pose",
            token=(1, 8),
            capture_id="capture-a",
            attempt_id="attempt-a",
            reason="wrong_direction",
            pose_y=0.5,
            neutral_y=0.52,
            expected_y=-1,
            accepted_count=3,
        )
        trace.close()
        self.assertIsNone(trace.error)
        with contextlib.closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute(
                "SELECT a.score, b.reason, b.accepted_count FROM trace_events a JOIN trace_events b ON a.session_id=b.session_id AND a.capture_id=b.capture_id WHERE a.kind=? AND b.kind=?",
                ("inference", "capture_pose"),
            ).fetchone()
            self.assertEqual(row, (0.8, "wrong_direction", 3))
            self.assertIsNotNone(
                db.execute("SELECT ended_utc FROM trace_sessions").fetchone()[0]
            )
        second = RuntimeTrace(self.path, {})
        second.close()
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(
                main(
                    [
                        "--db",
                        str(self.path),
                        "--session",
                        session,
                        "--attempt",
                        "attempt-a",
                    ]
                ),
                0,
            )
        events = json.loads(stream.getvalue())["events"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["sequence"], 8)

    def test_same_destination_and_aliases_cannot_be_used_as_trace(self):
        profile = Path(self.temp.name) / "profile.sqlite3"
        with self.assertRaises(ValueError):
            RuntimeTrace(profile, {}, protected_paths=[profile])
        self.assertFalse(profile.exists())
        profile.write_bytes(b"preserve")
        alias = Path(self.temp.name) / "alias.sqlite3"
        os.link(profile, alias)
        with self.assertRaises(ValueError):
            RuntimeTrace(alias, {}, protected_paths=[profile])
        self.assertEqual(profile.read_bytes(), b"preserve")

    def test_refuses_profile_database_without_modifying_its_data(self):
        with contextlib.closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE profiles (value TEXT)")
            db.execute("INSERT INTO profiles VALUES ('keep')")
        before = self.path.read_bytes()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(OSError):
            RuntimeTrace(self.path, {})
        self.assertEqual(self.path.read_bytes(), before)

    def test_unknown_schema_is_preserved(self):
        with contextlib.closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA user_version=99")
        before = self.path.read_bytes()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(OSError):
            RuntimeTrace(self.path, {})
        self.assertEqual(self.path.read_bytes(), before)

    def test_queue_saturation_drops_observation_without_blocking_or_authorizing(self):
        trace = RuntimeTrace(self.path, {})
        with patch.object(trace._queue, "put_nowait", side_effect=Full):
            self.assertFalse(trace.record("preview", status="spoof"))
        self.assertEqual(trace.status()["dropped"], 1)
        trace.close()
        with contextlib.closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute("SELECT dropped_events FROM trace_sessions").fetchone()[0], 1
            )
        self.assertFalse(trace.record("preview", status="live"))

    def test_writer_failure_is_visible_in_status(self):
        trace = RuntimeTrace(self.path, {})
        with contextlib.closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DROP TABLE trace_events")
        trace.record("inference")
        with contextlib.redirect_stderr(io.StringIO()):
            trace.close()
        self.assertIn("OperationalError", trace.status()["error"])

    def test_names_images_and_embeddings_are_not_event_fields(self):
        trace = RuntimeTrace(self.path, {})
        self.addCleanup(trace.close)
        for field in ("name", "frame", "embedding"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                trace.record("inference", **{field: "not allowed"})

    def test_query_does_not_create_a_missing_database(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--db", str(self.path)])
        self.assertFalse(self.path.exists())


class PipelineTraceTests(unittest.TestCase):
    def test_inference_and_rejected_pose_join_on_original_capture(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from facial_attendance.ui.live_preview import WorkResult
        from facial_attendance.ui.registration_pose import FacePose
        from facial_attendance.ui.trial_profiles import TrialProfiles
        from facial_attendance.ui.webcam_app import LiveWebcamApp

        trace = Mock()
        request = SimpleNamespace(
            context=SimpleNamespace(capture_id="exact-frame"), bbox=(0, 0, 10, 10)
        )
        app = LiveWebcamApp.__new__(LiveWebcamApp)
        app.runtime_trace = trace
        app.live = SimpleNamespace(token=(1, 42))
        app.liveness_preview = object()
        app._presentation_request = ((1, 42), request, 10)
        prediction = {
            "status": "spoof",
            "spoof_score": 0.8,
            "threshold": 0.46,
            "precision": "cpu_float32",
            "pose": {"horizontal": 0.0, "vertical": 0.48},
            "quality": {"brightness": 70},
        }
        app._trace_completion(
            WorkResult((1, 42), (None, prediction), duration=0.1), True, 10.2
        )
        inference = trace.record.call_args.kwargs
        self.assertEqual(inference["capture_id"], "exact-frame")
        self.assertAlmostEqual(inference["capture_age_ms"], 200)
        self.assertEqual(inference["pose_y"], 0.48)
        self.assertEqual(
            json.loads(inference["details_json"])["quality"]["brightness"], 70
        )
        profiles = TrialProfiles.__new__(TrialProfiles)
        profiles.trace = trace
        profiles._capture_request = None
        profiles.source = ((1, 42), request, 10)
        profiles._neutral_pose = FacePose(0, 0.52)
        profiles._attempt_id = "registration-a"
        profiles.session = SimpleNamespace(references=[1, 2, 3])
        profiles.liveness_threshold = 0.46
        profiles._trace_event("capture_pose", "wrong_direction", pose=FacePose(0, 0.5))
        pose = trace.record.call_args.kwargs
        self.assertEqual(pose["capture_id"], inference["capture_id"])
        self.assertEqual(pose["expected_y"], -1)
        self.assertEqual(pose["accepted_count"], 3)
        app._trace_completion(WorkResult((1, 42), ((), prediction)), False, 11)
        self.assertEqual(trace.record.call_args.kwargs["reason"], "stale_or_superseded")
