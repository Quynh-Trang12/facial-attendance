"""Adversarial completions verify exact early-median decisions."""

import unittest
from itertools import product
from statistics import median

from facial_attendance.liveness.inference.median_evidence import median_evidence

THRESHOLD = 0.46483826637268066


class MedianEvidenceTests(unittest.TestCase):
    def test_every_early_label_matches_every_possible_completion(self):
        for total in range(1, 7):
            for scores in product((0.0, THRESHOLD, 1.0), repeat=total):
                expected = "spoof" if median(scores) >= THRESHOLD else "live"
                for prefix in range(1, total + 1):
                    evidence = median_evidence(
                        scores[:prefix],
                        remaining_frames=total - prefix,
                        threshold=THRESHOLD,
                    )
                    if evidence.status != "uncertain":
                        self.assertEqual(evidence.status, expected)
                    self.assertLessEqual(evidence.minimum_final_median, median(scores))
                    self.assertGreaterEqual(
                        evidence.maximum_final_median, median(scores)
                    )

    def test_missing_future_scores_stay_within_bounds(self):
        for observed in ((0.1,), (0.1, 0.9), (0.9, 0.9, 0.9)):
            evidence = median_evidence(
                observed, remaining_frames=4, threshold=THRESHOLD
            )
            for count in range(5):
                for future in product((0.0, THRESHOLD, 1.0), repeat=count):
                    score = median((*observed, *future))
                    self.assertLessEqual(evidence.minimum_final_median, score)
                    self.assertGreaterEqual(evidence.maximum_final_median, score)

    def test_empty_and_invalid_evidence(self):
        self.assertEqual(
            median_evidence([], remaining_frames=64, threshold=THRESHOLD).status,
            "uncertain",
        )
        for scores, remaining, threshold in (
            ([True], 1, THRESHOLD),
            ([float("nan")], 1, THRESHOLD),
            ([1.1], 1, THRESHOLD),
            ([0.2], -1, THRESHOLD),
            ([0.2], True, THRESHOLD),
            ([0.2], 1, float("inf")),
        ):
            with self.assertRaises(ValueError):
                median_evidence(scores, remaining_frames=remaining, threshold=threshold)
