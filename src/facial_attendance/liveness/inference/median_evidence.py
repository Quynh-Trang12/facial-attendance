"""Exact bounds for early decisions under the existing presentation median.

Future valid scores lie in [0, 1]. Padding the remaining sample budget with
zeros/ones bounds every possible final median, including missing future faces.
A decided label therefore cannot change when the remaining samples arrive.
"""

from dataclasses import dataclass
from math import isfinite
from statistics import median

MAX_PRESENTATION_SAMPLES = 64


@dataclass(frozen=True)
class MedianEvidence:
    status: str
    observed_median: float | None
    minimum_final_median: float | None
    maximum_final_median: float | None
    scored_frames: int
    remaining_frames: int


def median_evidence(scores, *, remaining_frames, threshold):
    if type(remaining_frames) is not int or remaining_frames < 0:
        raise ValueError("Remaining sample budget must be a nonnegative integer")
    if (
        type(threshold) not in (int, float)
        or not isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Threshold must be finite and in [0, 1]")
    values = list(scores)
    if any(
        type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1
        for value in values
    ):
        raise ValueError("Only finite valid spoof scores in [0, 1] are allowed")
    if not values:
        return MedianEvidence("uncertain", None, None, None, 0, remaining_frames)
    observed = median(values)
    lower = median([*values, *([0.0] * remaining_frames)])
    upper = median([*values, *([1.0] * remaining_frames)])
    status = (
        "spoof" if lower >= threshold else "live" if upper < threshold else "uncertain"
    )
    return MedianEvidence(status, observed, lower, upper, len(values), remaining_frames)
