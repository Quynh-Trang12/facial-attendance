"""A missing or contrary frame must break consecutive-correct evidence."""

import unittest

from scripts.evaluation.analyze_camera_streaks import streaks


class CameraStreakTests(unittest.TestCase):
    def test_missing_frame_breaks_a_streak_instead_of_being_skipped(self):
        rows = [
            {"frame_index": i, "timestamp_s": i / 20, "status": state}
            for i, state in enumerate(
                ("live", "live", "uncertain", "live", "spoof", "live", "live", "live")
            )
        ]
        result = streaks(rows, "live")
        self.assertEqual(result["correct_frames"], 6)
        self.assertEqual(result["initial_correct_streak"], 2)
        self.assertEqual(result["uncertain_or_missing_frames"], 1)
        longest = result["longest_correct_streak"]
        self.assertEqual(
            (longest["first_frame"], longest["last_frame"], longest["frames"]),
            (5, 7, 3),
        )
        self.assertAlmostEqual(longest["end_s"] - longest["start_s"], 0.1)

    def test_no_correct_prediction_and_empty_input(self):
        self.assertIsNone(streaks([], "spoof")["longest_correct_streak"])
        rows = [
            {"frame_index": i, "timestamp_s": i, "status": "live"} for i in range(4)
        ]
        result = streaks(rows, "spoof")
        self.assertIsNone(result["longest_correct_streak"])
        self.assertEqual(result["longest_incorrect_streak"]["frames"], 4)
