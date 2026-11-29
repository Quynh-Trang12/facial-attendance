"""Standalone single-claimed-identity verification interface."""

import math
import sqlite3
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from .audio import AudioConfig, FEATURE_DIM, InvalidAudio, extract_features, load_audio
from .cache import feature_signature
from .common import MODELS, digest_file, read_json
from .metrics import matches
from .profiles import DEFAULT_DB, MissingProfile, ProfileError, ProfileStore
from .protocol import pair_features, score_trials


@dataclass(frozen=True)
class VerificationResult:
    score: float | None
    threshold: float
    matched: bool
    processing_ms: float
    error: str | None = None
    detail: str | None = None


def load_model(directory=MODELS):
    # Supply only a directory containing a locally generated, trusted artifact.
    metadata = read_json(directory / "frozen.json")
    path = directory / "speaker_verifier.joblib"
    if (metadata["format_version"] != 1 or metadata["aggregation"] != "mean_decision_score"
            or metadata["feature_dimensions"] != FEATURE_DIM or metadata["reference_count"] != 3
            or not math.isfinite(metadata["threshold"])):
        raise ValueError("Unsupported model metadata.")
    if metadata["feature_signature"] != feature_signature(AudioConfig(**metadata["audio"])):
        raise ValueError("Model audio configuration or feature dependencies differ from training.")
    if any(metadata["environment"]["dependencies"][name] != version(name)
           for name in ("scikit-learn", "joblib")):
        raise ValueError("Model classifier dependencies differ from training.")
    if digest_file(path) != metadata["model_sha256"]:
        raise ValueError("The model file differs from the frozen experiment.")
    return joblib.load(path), metadata


def score_query(model, references, query):
    score = float(score_trials(model, pair_features(references, query)[None, :, :])[0])
    if not math.isfinite(score):
        raise ValueError("The classifier returned a non-finite score.")
    return score


class SpeakerVerifier:
    def __init__(self, model, metadata, store):
        self.model = model
        self.audio = AudioConfig(**metadata["audio"])
        self.threshold = metadata["threshold"]
        self.store = store

    @classmethod
    def from_local(cls, profiles=DEFAULT_DB):
        model, metadata = load_model()
        store = ProfileStore(metadata["feature_signature"], metadata["reference_count"], profiles)
        return cls(model, metadata, store)

    def verify_speaker(self, claimed_identity_id, audio_sample):
        """Accept a path or a tuple of float samples and an integer sample rate."""
        started = perf_counter()
        try:
            references = self.store.get(claimed_identity_id)
            if isinstance(audio_sample, (str, Path)):
                samples, sample_rate = load_audio(audio_sample, self.audio)
            elif isinstance(audio_sample, tuple) and len(audio_sample) == 2:
                samples, sample_rate = audio_sample
            else:
                raise InvalidAudio("Provide a path or a (samples, sample rate) tuple.")
            query = extract_features(samples, sample_rate, self.audio)
            score = score_query(self.model, references, query)
            return VerificationResult(score, self.threshold, bool(matches(score, self.threshold)),
                                      (perf_counter() - started) * 1000)
        except MissingProfile as exc:
            error, detail = "missing_profile", str(exc)
        except ProfileError as exc:
            error, detail = "invalid_profile", str(exc)
        except InvalidAudio as exc:
            error, detail = "invalid_audio", str(exc)
        except (OSError, RuntimeError, TypeError, ValueError, sqlite3.Error) as exc:
            error, detail = "processing_error", str(exc)
        return VerificationResult(None, self.threshold, False, (perf_counter() - started) * 1000,
                                  error, detail)
