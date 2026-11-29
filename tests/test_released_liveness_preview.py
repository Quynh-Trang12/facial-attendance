"""Check that released liveness cannot reuse a different or expired capture."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from facial_attendance.ui.liveness_preview import (
    MIN_FACE_AREA_FRACTION,
    THRESHOLD,
    LivenessPreview,
    ReleasedLiveness,
)
from facial_attendance.ui.webcam_app import main
from facial_attendance.ui.webcam_prototype import (
    Envelope,
    PrototypeController,
    Recognition,
)

BOX = (10, 12, 70, 72)
LIVE = {
    "status": "live",
    "spoof_score": 0.2,
    "threshold": THRESHOLD,
    "allow_attendance": True,
}
SPOOF = {
    "status": "spoof",
    "spoof_score": 0.8,
    "threshold": THRESHOLD,
    "allow_attendance": False,
}


class ReleasedPreviewTests(unittest.TestCase):
    def setUp(self):
        self.preview = LivenessPreview(THRESHOLD)

    def sample(
        self,
        index,
        *,
        prediction=LIVE,
        person="test-001",
        box=BOX,
        generation=1,
        timestamp=None,
    ):
        state = Envelope(
            recognition=Recognition(person, "Test name", 0.9, True, source="model"),
            ui_state="preview",
        )
        now = index * 0.05 if timestamp is None else timestamp
        self.preview.accept((generation, index), box, now, state, prediction)
        self.assertFalse(state.can_save)
        return SimpleNamespace(token=(generation, index), sample_time=now, boxes=[box])

    def fill(self, prediction=LIVE, start=0):
        for index in range(start, start + 45):
            live = self.sample(index, prediction=prediction)
        return live

    def test_live_waits_for_exactly_45_results(self):
        for index in range(44):
            self.sample(index)
            self.assertIsNone(self.preview.view(index * 0.05))
        self.sample(44)
        reading = self.preview.view(2.2)
        self.assertEqual(reading.decision, "live")
        self.assertEqual(reading.valid_frames, 45)
        self.assertEqual(reading.observed_median_spoof_score, 0.2)
        self.assertLess(reading.maximum_final_median, THRESHOLD)
        self.assertTrue(self.preview.live_decision_for((1, 44), now=2.2))
        self.assertFalse(self.preview.live_decision_for((1, 44), now=3.1))

    def test_strong_spoof_also_waits_for_45_results(self):
        for index in range(45):
            self.sample(index, prediction={**SPOOF, "spoof_score": 1.0})
        self.assertEqual(self.preview.last_check.decision, "spoof")
        self.assertEqual(self.preview.last_check.valid_frames, 45)
        self.assertGreaterEqual(self.preview.last_check.minimum_final_median, THRESHOLD)
        self.assertFalse(self.preview.live_decision_for((1, 44), now=44 * 0.05))

    def test_mixed_batch_reaches_full_budget_before_deciding(self):
        for index in range(45):
            self.sample(
                index, prediction=LIVE if index < 22 else {**SPOOF, "spoof_score": 0.9}
            )
            if index < 44:
                self.assertIsNone(self.preview.last_check)
        self.assertEqual(self.preview.last_check.valid_frames, 45)
        self.assertEqual(self.preview.last_check.decision, "spoof")
        self.assertAlmostEqual(self.preview.last_check.observed_median_spoof_score, 0.9)

    def test_non_overlapping_batches_hide_old_display_and_permission(self):
        self.fill()
        old = self.preview.last_check
        self.sample(45, prediction=SPOOF)
        self.assertIs(self.preview.last_check, old)
        self.assertIsNone(self.preview.view(45 * 0.05))
        self.assertFalse(self.preview.live_decision_for((1, 45), now=45 * 0.05))
        for index in range(46, 89):
            self.sample(index, prediction=SPOOF)
            self.assertIs(self.preview.last_check, old)
            self.assertIsNone(self.preview.view(index * 0.05))
        self.sample(89, prediction=SPOOF)
        self.assertEqual(self.preview.last_check.decision, "spoof")
        self.assertEqual(
            self.preview.last_check_tokens, tuple((1, i) for i in range(45, 90))
        )
        self.assertEqual(self.preview.collected_frames, 0)

    def test_new_dispatch_hides_completed_label_before_first_completion(self):
        self.fill(prediction=SPOOF)
        self.assertEqual(self.preview.view(2.2).decision, "spoof")
        self.preview.begin_batch()
        self.assertIsNone(self.preview.view(2.21))
        self.assertIn("spoof", self.preview.display_text(2.21))
        self.fill(start=45)
        self.assertEqual(self.preview.view(89 * 0.05).decision, "live")

    def test_completed_scan_remains_readable_as_history_while_next_scan_collects(self):
        from facial_attendance.ui.dashboard import preview_results

        self.fill(prediction=SPOOF)
        self.preview.begin_batch()
        self.sample(45)
        card = preview_results(
            Envelope(ui_state="preview"),
            None,
            None,
            scan=self.preview.view(2.25),
            last_scan=self.preview.last_check,
            collected_frames=self.preview.collected_frames,
            batch_frames=45,
            trained_liveness=True,
            trained_emotion=False,
        )[1]
        self.assertEqual(card.value, "Collecting frames")
        self.assertIn("1/45", card.detail)
        self.assertIn("Last completed: spoof at", card.detail)
        self.assertFalse(self.preview.live_decision_for((1, 45), now=2.25))

    def test_result_hold_expires_while_next_batch_continues_without_authority(self):
        self.fill(prediction=SPOOF)
        self.preview.begin_batch()
        for index in range(45, 90):
            self.sample(index)
            now = index * 0.05
            if index < 89:
                self.assertEqual(self.preview.display_view(now).decision, "spoof")
                self.assertIsNone(self.preview.view(now))
                self.assertFalse(self.preview.live_decision_for((1, index), now=now))
        self.assertEqual(self.preview.display_view(4.45).decision, "live")
        self.preview.begin_batch()
        # A stalled stream invalidates even the held label.
        self.assertIsNone(self.preview.display_view(5.3))

    def test_hold_uses_completion_time_and_is_not_extended_by_new_samples(self):
        self.fill()
        self.preview.begin_batch()
        step = self.preview.RESULT_HOLD_SECONDS / 25
        for offset in range(1, 25):
            now = 2.2 + offset * step
            self.sample(44 + offset, timestamp=now)
            self.assertEqual(self.preview.display_view(now).decision, "live")
        deadline = 2.2 + self.preview.RESULT_HOLD_SECONDS
        self.sample(69, timestamp=deadline)
        self.assertIsNone(self.preview.display_view(deadline))
        self.assertEqual(self.preview.collected_frames, 25)

    def test_small_face_rejections_do_not_erase_valid_batch_progress(self):
        rejected = {
            "status": "uncertain",
            "reason": "face_too_small",
            "spoof_score": None,
        }
        for index in range(45):
            self.sample(index * 2, prediction=rejected)
            self.assertEqual(self.preview.collected_frames, index)
            self.assertEqual(
                self.preview.display_view(index * 0.1).decision, "uncertain"
            )
            self.sample(index * 2 + 1)
            if index < 44:
                self.assertEqual(self.preview.collected_frames, index + 1)
                self.assertFalse(
                    self.preview.live_decision_for(
                        (1, index * 2 + 1), now=(index * 2 + 1) * 0.05
                    )
                )
        self.assertEqual(self.preview.last_check.decision, "live")
        self.assertEqual(self.preview.last_check.valid_frames, 45)
        self.assertEqual(
            self.preview.last_check_tokens, tuple((1, i * 2 + 1) for i in range(45))
        )

    def test_size_instruction_survives_next_capture_and_clears_on_valid_result(self):
        self.sample(
            0,
            prediction={
                "status": "uncertain",
                "reason": "face_too_small",
                "spoof_score": None,
            },
        )
        self.preview.begin_batch()
        self.assertEqual(self.preview.instruction(0.1), "Move face closer")
        self.assertIsNone(self.preview.instruction(0.81))
        self.sample(1)
        self.assertIsNone(self.preview.instruction(0.1))
        self.preview.clear()
        self.assertIsNone(self.preview.instruction(0.1))

    def test_registration_feedback_keeps_label_while_raw_results_continue(self):
        self.sample(0)
        self.assertEqual(self.preview.registration_view(0).decision, "live")
        for index in range(1, 26):
            now = index * self.preview.RESULT_HOLD_SECONDS / 25
            self.sample(index, timestamp=now, prediction=SPOOF)
            reading = self.preview.registration_view(now)
            self.assertEqual(reading.decision, "live" if index < 25 else "spoof")
            self.assertEqual(self.preview.sample.frame_status, "spoof")
        self.assertIsNone(
            self.preview.registration_view(self.preview.RESULT_HOLD_SECONDS + 0.9)
        )
        self.assertIsNone(self.preview._registration_reading)

    def test_gap_and_expiry_discard_batch(self):
        self.fill()
        self.assertIsNone(self.preview.view(3.01))
        self.preview.advance(3.01)
        self.assertIsNone(self.preview.last_check)
        self.sample(45, timestamp=3.1)
        self.assertIsNone(self.preview.view(3.1))
        self.assertEqual(self.preview.collected_frames, 1)
        self.sample(46, timestamp=4.0)
        self.assertEqual(self.preview.collected_frames, 1)

    def test_uncertain_and_error_reset_pending_and_completed_evidence(self):
        for prediction in (None, {"status": "uncertain", "spoof_score": None}):
            self.preview.clear()
            self.fill()
            self.sample(45, prediction=prediction)
            self.assertEqual(self.preview.collected_frames, 0)
            self.assertFalse(self.preview.live_decision_for((1, 45), now=45 * 0.05))
            if prediction is None:
                self.assertIsNone(self.preview.view(45 * 0.05))
            else:
                self.assertEqual(self.preview.view(45 * 0.05).decision, "uncertain")

    def test_threshold_equality_is_spoof_and_old_completion_is_ignored(self):
        self.fill(prediction={**SPOOF, "spoof_score": THRESHOLD})
        self.sample(0)
        self.assertEqual(self.preview.last_check.decision, "spoof")
        self.assertEqual(self.preview.token, (1, 44))

    def test_identity_region_and_generation_reset_all_evidence(self):
        for change in ("identity", "box", "generation"):
            self.preview.clear()
            self.fill()
            self.sample(
                45,
                person="other" if change == "identity" else "test-001",
                box=(100, 100, 170, 170) if change == "box" else BOX,
                generation=2 if change == "generation" else 1,
            )
            self.assertIsNone(self.preview.last_check)
            self.assertEqual(self.preview.collected_frames, 1)

    def test_raw_sample_still_requires_exact_fresh_capture(self):
        live = self.fill()
        self.assertIsNotNone(self.preview.current(live, 2.3, 1))
        self.assertIsNone(self.preview.current(live, 3.3, 1))
        live.token = (1, 99)
        self.assertIsNone(self.preview.current(live, 2.3, 1))


class QualityDiagnosticsTests(unittest.TestCase):
    def test_user_selected_face_area_rejects_smaller_crop_before_model(self):
        import numpy as np

        from facial_attendance.ui.dashboard import preview_results
        from facial_attendance.ui.diagnostics import Diagnostics
        from facial_attendance.ui.webcam_prototype import StubAdapters

        model = ReleasedLiveness.__new__(ReleasedLiveness)
        model.adapter = Mock()
        model.provenance = {"threshold": THRESHOLD}
        model.minimum_face_area_fraction = 168 * 238 / (640 * 480)
        model._pose_source = None
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for width, expected in ((167, "uncertain"), (168, "live"), (169, "live")):
            with self.subTest(width=width):
                model.adapter.reset_mock()
                model.adapter.predict_face.return_value = dict(LIVE)
                request = PrototypeController().begin_capture(
                    frame, [(0, 0, width, 238)]
                )
                adapters = StubAdapters("Live match")
                adapters.diagnostics = Diagnostics()
                _, result = model.evaluate((request, adapters, False))
                self.assertEqual(result["status"], expected)
                if expected == "uncertain":
                    model.adapter.predict_face.assert_not_called()
                    self.assertEqual(result["reason"], "face_too_small")
                    self.assertFalse(result["allow_attendance"])
                    preview = LivenessPreview(THRESHOLD)
                    preview.accept(
                        (1, 1), request.bbox, 1.0, Envelope(ui_state="preview"), result
                    )
                    self.assertEqual(preview.collected_frames, 0)
                    card = preview_results(
                        Envelope(ui_state="preview"),
                        None,
                        None,
                        scan=preview.view(1.0),
                        trained_liveness=True,
                        trained_emotion=False,
                        liveness_instruction="Move face closer",
                    )[1]
                    self.assertEqual(
                        (card.value, card.detail), ("uncertain", "Move face closer")
                    )
                else:
                    model.adapter.predict_face.assert_called_once()

    def test_dark_bright_and_edge_metrics_preserve_model_prediction(self):
        import numpy as np

        from facial_attendance.ui.diagnostics import Diagnostics
        from facial_attendance.ui.webcam_prototype import StubAdapters

        model = ReleasedLiveness.__new__(ReleasedLiveness)
        model.adapter = Mock()
        model._pose_source = None
        for level in (0, 255):
            with self.subTest(level=level):
                model.adapter.predict_face.return_value = dict(LIVE)
                frame = np.full((100, 200, 3), level, dtype=np.uint8)
                request = PrototypeController().begin_capture(frame, [(0, 0, 40, 50)])
                adapters = StubAdapters("Live match")
                adapters.diagnostics = Diagnostics()
                _, result = model.evaluate((request, adapters, False))
                quality = result["quality"]
                self.assertEqual(quality["dark_fraction"], float(level == 0))
                self.assertEqual(quality["bright_fraction"], float(level == 255))
                self.assertTrue(quality["face_touches_edge"])
                self.assertAlmostEqual(quality["face_area_fraction"], 0.1)
                self.assertEqual(result["status"], LIVE["status"])
                self.assertEqual(result["spoof_score"], LIVE["spoof_score"])


class ReleasedLivenessStartupTests(unittest.TestCase):
    def test_local_workspace_uses_the_installed_release_by_default(self):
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
            ) as trained,
            patch(
                "facial_attendance.ui.webcam_app.LOCAL_LIVENESS_CHECKPOINT", checkpoint
            ),
            patch("facial_attendance.ui.webcam_app.LiveWebcamApp") as app,
            patch("facial_attendance.ui.liveness_preview.ReleasedLiveness") as released,
        ):
            released.return_value.provenance = {"precision": "cpu_float32"}
            self.assertEqual(
                main(
                    [
                        "--local-workspace",
                        "--face-checkpoint",
                        "face.pt",
                        "--emotion-checkpoint",
                        "emotion.pt",
                        "--yunet-model",
                        "yunet.onnx",
                    ]
                ),
                0,
            )
        self.assertEqual(
            app.call_args.kwargs["runtime_info"]["processing_device"], "CPU"
        )
        self.assertEqual(app.call_args.kwargs["runtime_info"]["liveness_device"], "CPU")
        released.assert_called_once_with(
            checkpoint,
            "yunet.onnx",
            device="cpu",
            detector_device="cpu",
            minimum_face_area_fraction=MIN_FACE_AREA_FRACTION,
        )
        self.assertTrue(trained.call_args.kwargs["crop_to_detector_box"])
        profile_store = app.call_args.kwargs["local_profile_store"]
        self.assertEqual(profile_store.path.name, "profiles-box.sqlite3")
        self.assertEqual(profile_store._profile_version, 1)
        self.assertIs(app.call_args.kwargs["released_liveness"], released.return_value)
        self.assertIs(app.call_args.kwargs["detector"], released.return_value.detect)

    def test_explicit_detector_and_liveness_devices_are_independent(self):
        for liveness, detector in (("cuda", "cpu"), ("cpu", "cuda"), ("cuda", "cuda")):
            with self.subTest(liveness=liveness, detector=detector):
                tk = SimpleNamespace(Tk=Mock(), TclError=RuntimeError)
                with (
                    patch.dict(
                        sys.modules,
                        {
                            "cv2": SimpleNamespace(),
                            "tkinter": tk,
                            "PIL.ImageTk": Mock(),
                        },
                    ),
                    patch(
                        "facial_attendance.ui.recognition_adapter.TrainedPreviewAdapters"
                    ),
                    patch("facial_attendance.ui.webcam_app.LiveWebcamApp") as app,
                    patch(
                        "facial_attendance.ui.liveness_preview.ReleasedLiveness"
                    ) as released,
                ):
                    released.return_value.provenance = {
                        "precision": f"{liveness}_float32"
                    }
                    self.assertEqual(
                        main(
                            [
                                "--minimum-face-area-fraction",
                                "0.10",
                                "--local-workspace",
                                "--face-checkpoint",
                                "face.pt",
                                "--emotion-checkpoint",
                                "emotion.pt",
                                "--yunet-model",
                                "yunet.onnx",
                                "--liveness-checkpoint",
                                "liveness.pt",
                                "--liveness-device",
                                liveness,
                                "--detector-device",
                                detector,
                            ]
                        ),
                        0,
                    )
                self.assertEqual(
                    released.call_args.kwargs["minimum_face_area_fraction"], 0.10
                )
                info = app.call_args.kwargs["runtime_info"]
                self.assertEqual(info["processing_device"], "CPU + GPU")
                self.assertEqual(
                    info["liveness_device"], "GPU" if liveness == "cuda" else "CPU"
                )
                self.assertEqual(
                    info["detector_device"], "GPU" if detector == "cuda" else "CPU"
                )
                self.assertEqual(released.call_args.kwargs["detector_device"], detector)
                for component in ("recognition_device", "emotion_device"):
                    self.assertEqual(info[component], "CPU")


@unittest.skipUnless(
    os.getenv("FA_LIVENESS_RELEASE") and os.getenv("FA_LIVENESS_YUNET"),
    "Set the released checkpoint and YuNet paths to exercise the supplied weights",
)
class ReleasedWeightsTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("FA_CUDA_TESTS"), "Explicit native CUDA test only")
    def test_released_cuda_evaluation_has_real_precision_and_observational_quality(
        self,
    ):
        import numpy as np

        from facial_attendance.ui.diagnostics import Diagnostics
        from facial_attendance.ui.webcam_prototype import StubAdapters

        model = ReleasedLiveness(
            os.environ["FA_LIVENESS_RELEASE"],
            os.environ["FA_LIVENESS_YUNET"],
            device="cuda",
            detector_device="cuda",
        )
        frame = np.random.default_rng(42).integers(
            0, 256, (100, 100, 3), dtype=np.uint8
        )
        self.assertEqual(model.detector.device, "cuda")
        self.assertIsInstance(model.detect(frame), list)
        request = PrototypeController().begin_capture(frame, [(10, 10, 80, 80)])
        adapters = StubAdapters("Live match")
        adapters.diagnostics = Diagnostics()
        _, prediction = model.evaluate((request, adapters, False))
        self.assertEqual(prediction["precision"], "cuda_float32")
        self.assertEqual(model.provenance["precision"], prediction["precision"])
        self.assertIn("brightness", prediction["quality"])
        self.assertIsNone(prediction["pose"])

    def test_gui_crop_matches_released_full_frame_inference(self):
        import cv2
        import numpy as np
        import torch

        from facial_attendance.ui.diagnostics import Diagnostics
        from facial_attendance.ui.webcam_prototype import StubAdapters

        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        model = ReleasedLiveness(
            os.environ["FA_LIVENESS_RELEASE"], os.environ["FA_LIVENESS_YUNET"]
        )
        frame = np.random.default_rng(42).integers(
            0, 256, size=(200, 240, 3), dtype=np.uint8
        )
        self.assertEqual(model.detect(np.zeros_like(frame)), [])
        model.adapter.detector = model.detector
        # Control only the located region; both paths execute the real model.
        with patch.object(
            model.detector,
            "detect",
            return_value=[
                ((10, 12, 60, 60), ((20, 25), (55, 25), (37, 40), (25, 55), (50, 55)))
            ],
        ):
            request = PrototypeController().begin_capture(frame, model.detect(frame))
            self.assertEqual(request.bbox, BOX)
            adapters = StubAdapters("Live match")
            adapters.diagnostics = Diagnostics()
            _, prediction = model.evaluate((request, adapters, False))
            with patch.object(
                model.detector, "detect", return_value=[(10, 12, 60, 60)]
            ):
                expected = model.adapter.predict_frame(frame)
        self.assertEqual(prediction["spoof_score"], expected["spoof_score"])
        self.assertEqual(prediction["status"], expected["status"])
        self.assertEqual(prediction["threshold"], THRESHOLD)
        self.assertIsNotNone(prediction["pose"])
        self.assertIn("blur", prediction["quality"])
        quality = prediction["quality"]
        self.assertEqual(
            (quality["source_width"], quality["source_height"]), (240, 200)
        )
        self.assertEqual((quality["face_width"], quality["face_height"]), (60, 60))
        self.assertAlmostEqual(quality["face_area_fraction"], 0.075)
        self.assertFalse(quality["face_touches_edge"])
        self.assertTrue(0 <= quality["dark_fraction"] <= 1)
        self.assertTrue(0 <= quality["bright_fraction"] <= 1)
