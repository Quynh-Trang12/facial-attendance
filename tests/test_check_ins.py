"""Daily uniqueness, persistent history and fresh per-click verification."""

import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from facial_attendance.attendance.check_ins import CheckInStore
from facial_attendance.attendance.verification import AttendanceVerification
from facial_attendance.ui.liveness_preview import THRESHOLD, LivenessPreview
from facial_attendance.ui.trial_profiles import REGISTRATION_RELEASE
from facial_attendance.ui.webcam_prototype import (
    Completion,
    Envelope,
    PrototypeController,
)
from tests.test_attendance import BOX, FRAME, PERSON
from tests.test_attendance_verification_candidate import prediction


class DailyCheckInTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(self.temp) / "check-ins.sqlite3"
        self.wall = datetime(2026, 11, 29, 8, 2, tzinfo=timezone(timedelta(hours=7)))
        self.now = 10.0
        self.store = CheckInStore(self.path, clock=lambda: self.wall)
        self.verifier = AttendanceVerification(
            self.store,
            REGISTRATION_RELEASE,
            {
                "checkpoint_sha256": PERSON.checkpoint_sha256,
                "preprocessing_version": PERSON.preprocessing_version,
            },
            lambda person: PERSON.name if person == PERSON.person_id else None,
            max_age_seconds=1.0,
            automatic_record=True,
            check_in=True,
            clock=lambda: self.now,
        )
        self.preview = LivenessPreview(THRESHOLD)
        self.sequence = 0

    def sample(self, *, status=None, known=True):
        self.now += 0.05
        self.sequence += 1
        token = (1, self.sequence)
        request = PrototypeController().begin_capture(FRAME, [BOX])
        self.verifier.expect(token, request, self.now)
        result = (
            prediction()
            if status is None
            else prediction(0.9)
            if status == "spoof"
            else prediction(
                status="uncertain", spoof_score=None, allow_attendance=False
            )
        )
        identity = (
            PERSON
            if known
            else replace(PERSON, person_id=None, name=None, accepted=False)
        )
        self.preview.accept(
            token,
            BOX,
            self.now,
            Envelope(recognition=identity, ui_state="preview"),
            result,
        )
        allowed = self.verifier.accept(
            token,
            request,
            (Completion(request.context, identity),),
            result,
            median_live=self.preview.live_decision_for(token, now=self.now),
        )
        return allowed

    def check_in(self):
        self.verifier.begin_check_in()
        self.preview.clear()
        for index in range(45):
            allowed = self.sample()
            self.assertEqual(allowed, index == 44)
        return self.verifier.record_automatically()

    def test_click_verifies_and_persists_then_second_click_returns_original_time(self):
        first = self.check_in()
        self.assertEqual(first.code, "recorded")
        self.assertFalse(self.verifier.check_in_running)
        self.assertIsNone(self.verifier.service.session_id)
        self.wall += timedelta(hours=1)
        second = self.check_in()
        self.assertEqual(second.code, "already_recorded")
        self.assertEqual(second.record.recorded_at, first.record.recorded_at)
        reopened = CheckInStore(self.path, clock=lambda: self.wall)
        self.assertEqual(len(reopened.today()), 1)
        self.assertEqual(reopened.today()[0].person_name, PERSON.name)
        self.wall += timedelta(days=1)
        self.assertEqual(reopened.today(), [])
        self.assertEqual(self.check_in().code, "recorded")
        with closing(sqlite3.connect(self.path)) as db, db:
            self.assertEqual(
                db.execute("select count(*) from check_ins").fetchone()[0], 2
            )

    def test_clear_all_dates_allows_same_profile_to_check_in_again(self):
        self.store.clear()
        self.assertFalse(self.path.exists())
        self.assertEqual(self.check_in().code, "recorded")
        self.wall += timedelta(days=1)
        self.assertEqual(self.check_in().code, "recorded")
        self.store.clear()
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM check_ins").fetchone()[0], 0
            )
        self.assertEqual(self.check_in().code, "recorded")

    def test_spoof_unknown_uncertain_stop_without_record_and_retry_recovers(self):
        for status, known in (("spoof", True), ("uncertain", True), (None, False)):
            with self.subTest(status=status, known=known):
                self.verifier.begin_check_in()
                attempt = self.verifier._attempt_id
                self.preview.clear()
                self.assertFalse(self.sample(status=status, known=known))
                self.assertEqual(self.verifier._attempt_id, attempt)
                self.assertFalse(self.verifier.check_in_running)
                before = self.verifier.service.state.code
                self.verifier.pending_capture()
                self.verifier.invalidate("no_face")
                self.assertEqual(self.verifier.service.state.code, before)
                self.assertFalse(self.sample())
                self.assertIsNone(self.verifier.record_automatically())
                self.assertFalse(self.path.exists())
        self.assertEqual(self.check_in().code, "recorded")

    def test_old_preclick_capture_and_cancel_cannot_write(self):
        old_at = self.now
        request = PrototypeController().begin_capture(FRAME, [BOX])
        self.now += 0.1
        self.verifier.begin_check_in()
        self.verifier.expect((1, 1), request, old_at)
        self.assertFalse(
            self.verifier.accept(
                (1, 1),
                request,
                (Completion(request.context, PERSON),),
                prediction(),
                median_live=True,
            )
        )
        self.verifier.cancel_check_in()
        self.assertFalse(self.sample())
        self.assertIsNone(self.verifier.record_automatically())
        self.assertFalse(self.path.exists())

    def test_legacy_database_is_refused_and_preserved(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("create table attendance (value text)")
            db.execute("insert into attendance values ('preserve')")
        with self.assertRaises(sqlite3.DatabaseError):
            self.store._insert("attempt", "person", "Name")
        with closing(sqlite3.connect(self.path)) as db, db:
            self.assertEqual(
                db.execute("select value from attendance").fetchone()[0], "preserve"
            )
            self.assertIsNone(
                db.execute(
                    "select name from sqlite_master where name='check_ins'"
                ).fetchone()
            )

    def test_database_failure_never_reports_success(self):
        self.store._insert = Mock(side_effect=sqlite3.OperationalError("locked"))
        result = self.check_in()
        self.assertEqual(result.code, "save_failed")
        self.assertFalse(self.path.exists())


class DailyCheckInLaunchTests(unittest.TestCase):
    def test_attendance_flag_enables_real_daily_verification_without_test_flags(self):
        from facial_attendance.ui.webcam_app import main

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Mock()
            checkpoint.is_file.return_value = True
            tk = SimpleNamespace(Tk=Mock(), TclError=RuntimeError)
            with (
                patch.dict(
                    sys.modules,
                    {"cv2": SimpleNamespace(), "tkinter": tk, "PIL.ImageTk": Mock()},
                ),
                patch(
                    "facial_attendance.ui.recognition_adapter.TrainedPreviewAdapters"
                ) as adapters,
                patch(
                    "facial_attendance.ui.webcam_app.LOCAL_LIVENESS_CHECKPOINT",
                    checkpoint,
                ),
                patch("facial_attendance.ui.webcam_app.LiveWebcamApp") as app,
                patch(
                    "facial_attendance.ui.liveness_preview.ReleasedLiveness"
                ) as release,
            ):
                release.return_value.provenance = dict(REGISTRATION_RELEASE)
                adapters.return_value.face_inference.provenance = {
                    "checkpoint_sha256": PERSON.checkpoint_sha256,
                    "preprocessing_version": PERSON.preprocessing_version,
                }
                app.MAX_AGE = 1.0
                self.assertEqual(
                    main(
                        [
                            "--local-workspace",
                            "--attendance",
                            "--face-checkpoint",
                            "face.pt",
                            "--emotion-checkpoint",
                            "emotion.pt",
                            "--yunet-model",
                            "yunet.onnx",
                            "--local-profile-db",
                            str(Path(directory) / "profiles.sqlite3"),
                            "--attendance-db",
                            str(Path(directory) / "check-ins.sqlite3"),
                        ]
                    ),
                    0,
                )
            verification = app.call_args.kwargs["attendance_verification"]
            self.assertTrue(verification.check_in)
            self.assertTrue(verification.automatic_record)
            self.assertIsInstance(verification.service.check_in_store, CheckInStore)
            self.assertFalse(verification.service.check_in_store.path.exists())


@unittest.skipUnless(
    os.getenv("FA_NATIVE_ATTENDANCE_TESTS"), "Explicit native Tk fixture only"
)
class DailyCheckInWidgetTests(unittest.TestCase):
    sample = DailyCheckInTests.sample

    def setUp(self):
        DailyCheckInTests.setUp(self)
        import tkinter as tk
        from tkinter import ttk

        from facial_attendance.ui.dashboard import Dashboard, apply_theme

        self.root = tk.Tk()
        self.addCleanup(self.root.destroy)
        self.root.geometry("1050x780")
        apply_theme(self.root)
        parent = ttk.Frame(self.root)
        parent.pack(fill="both", expand=True)
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, minsize=340)
        parent.rowconfigure(2, weight=1)

        def begin():
            self.verifier.begin_check_in()
            self.preview.clear()

        self.dashboard = Dashboard(
            parent,
            restart_camera=lambda: None,
            switch_mode=lambda: None,
            trained_liveness=True,
            attendance=self.verifier.service,
            begin_check_in=begin,
            cancel_check_in=self.verifier.cancel_check_in,
        )
        self.panel = self.dashboard.attendance_view
        self.root.update()

    def test_native_receipt_and_history_preserve_vietnamese_names_with_explicit_fonts(
        self,
    ):
        from tkinter import font, ttk

        from facial_attendance.attendance.service import AttendanceState

        name = "Trần Đặng Dũng"
        record = self.store._insert("render", "unicode-person", name)
        self.panel.show_record_result(AttendanceState("recorded", record=record))
        self.root.update()
        self.assertIn(name, self.panel.feedback.cget("text"))
        row = self.panel.history.item(self.panel.history.get_children()[0], "values")
        self.assertEqual(row[0], name)
        label_font = font.Font(root=self.root, font=self.panel.feedback.cget("font"))
        self.assertEqual(
            label_font.actual("family"), self.panel._table_font.actual("family")
        )
        style = ttk.Style(self.root)
        self.assertGreaterEqual(
            int(style.lookup("CheckIn.Treeview", "rowheight")),
            self.panel._table_font.metrics("linespace") + 8,
        )

    def test_clear_callback_removes_receipt_and_rows_and_allows_new_check_in(self):
        from facial_attendance.ui.webcam_app import LiveWebcamApp

        result = DailyCheckInTests.check_in(self)
        self.panel.show_record_result(result)
        self.assertEqual(len(self.panel.history.get_children()), 1)
        app = SimpleNamespace(
            _attendance_verification=self.verifier,
            _dashboard=self.dashboard,
            _trace_check_in=Mock(),
        )
        LiveWebcamApp._clear_check_ins(app)
        self.root.update()
        self.assertEqual(self.panel.history.get_children(), ())
        self.assertEqual(self.panel.feedback.cget("text"), "Ready to check in.")
        self.assertEqual(self.panel.button.cget("text"), "Check attendance")
        self.assertEqual(DailyCheckInTests.check_in(self).code, "recorded")

    def test_native_click_check_in_receipt_history_duplicate_and_spoof_retry(self):
        panel = self.panel
        self.assertEqual(panel.button.cget("text"), "Check attendance")
        panel.button.invoke()
        self.assertEqual(panel.button.cget("text"), "Cancel check-in")
        for _ in range(45):
            self.sample()
        panel.show_record_result(self.verifier.record_automatically())
        self.root.update()
        self.assertIn("Checked in at", panel.feedback.cget("text"))
        self.assertIn(PERSON.name, panel.feedback.cget("text"))
        self.assertEqual(len(panel.history.get_children()), 1)
        self.assertEqual(panel.button.cget("text"), "Check attendance")
        panel.button.invoke()
        for _ in range(45):
            self.sample()
        panel.show_record_result(self.verifier.record_automatically())
        self.assertIn("Already checked in today", panel.feedback.cget("text"))
        self.assertEqual(len(panel.history.get_children()), 1)
        panel.button.invoke()
        self.sample(status="spoof")
        panel.refresh()
        self.assertEqual(panel.button.cget("text"), "Try again")
        self.assertNotIn("Restart", panel.feedback.cget("text"))
        panel.button.invoke()
        self.assertTrue(self.verifier.check_in_running)
        self.assertEqual(panel.button.cget("text"), "Cancel check-in")
