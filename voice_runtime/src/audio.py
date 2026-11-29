"""Shared audio validation, preprocessing and feature extraction."""

from dataclasses import dataclass

import librosa
import numpy as np
import soundfile as sf

FEATURE_DIM = 120


class InvalidAudio(ValueError):
    """The recording could not be used for verification."""


@dataclass(frozen=True)
class AudioConfig:
    version: int = 1
    sample_rate: int = 16000
    min_seconds: float = 2.0
    max_seconds: float = 4.0
    max_input_seconds: float = 60.0
    trim_db: int = 35
    min_rms: float = 0.001
    clip_amplitude: float = 0.999
    max_clipped_fraction: float = 0.01
    target_peak: float = 0.95
    resample_type: str = "soxr_hq"
    n_mfcc: int = 20
    n_mels: int = 64
    n_fft: int = 400
    hop_length: int = 160
    delta_width: int = 9


def load_audio(path, config=AudioConfig()):
    try:
        with sf.SoundFile(path) as file:
            if file.samplerate <= 0 or file.frames > file.samplerate * config.max_input_seconds:
                raise InvalidAudio("Unsupported recording length or sample rate.")
            return file.read(dtype="float32", always_2d=True), file.samplerate
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        if isinstance(exc, InvalidAudio):
            raise
        raise InvalidAudio("Could not decode the recording.") from exc


def preprocess(samples, source_rate, config=AudioConfig()):
    try:
        audio = np.asarray(samples, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidAudio("Audio samples must be numeric.") from exc
    if not isinstance(source_rate, (int, np.integer)) or source_rate <= 0:
        raise InvalidAudio("Invalid sample rate.")
    if audio.ndim not in (1, 2) or not audio.size or not np.isfinite(audio).all():
        raise InvalidAudio("Empty or non-finite audio.")
    if not config.min_seconds <= len(audio) / source_rate <= config.max_input_seconds:
        raise InvalidAudio("Unsupported recording length.")
    if np.mean(np.abs(audio) >= config.clip_amplitude) > config.max_clipped_fraction:
        raise InvalidAudio("Recording is clipped. Reduce the input level.")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if source_rate != config.sample_rate:
        audio = librosa.resample(
            audio, orig_sr=source_rate, target_sr=config.sample_rate,
            res_type=config.resample_type,
        )
    audio = audio - np.mean(audio)
    audio, _ = librosa.effects.trim(
        audio, top_db=config.trim_db, frame_length=config.n_fft, hop_length=config.hop_length
    )
    minimum = round(config.min_seconds * config.sample_rate)
    maximum = round(config.max_seconds * config.sample_rate)
    if len(audio) < minimum:
        raise InvalidAudio("Too little audio remains after silence trimming.")
    if len(audio) > maximum:
        offset = (len(audio) - maximum) // 2
        audio = audio[offset:offset + maximum]
    if np.sqrt(np.mean(np.square(audio))) < config.min_rms:
        raise InvalidAudio("Recording is silent or too quiet.")
    return audio * (config.target_peak / np.max(np.abs(audio)))


def mfcc_matrix(audio, config=AudioConfig()):
    return librosa.feature.mfcc(
        y=audio, sr=config.sample_rate, n_mfcc=config.n_mfcc, n_mels=config.n_mels,
        n_fft=config.n_fft, hop_length=config.hop_length, win_length=config.n_fft,
        window="hann", center=True, pad_mode="constant", fmin=0.0,
        fmax=config.sample_rate / 2, power=2.0, htk=False, mel_norm="slaney",
        dct_type=2, norm="ortho", lifter=0,
    )


def extract_features(samples, source_rate, config=AudioConfig()):
    mfcc = mfcc_matrix(preprocess(samples, source_rate, config), config)
    coefficients = np.vstack((
        mfcc,
        librosa.feature.delta(mfcc, order=1, width=config.delta_width, mode="interp"),
        librosa.feature.delta(mfcc, order=2, width=config.delta_width, mode="interp"),
    ))
    features = np.concatenate((coefficients.mean(axis=1), coefficients.std(axis=1)))
    if features.shape != (FEATURE_DIM,) or not np.isfinite(features).all():
        raise InvalidAudio("Feature extraction produced invalid values.")
    return features.astype(np.float32)


def extract_file(path, config=AudioConfig()):
    return extract_features(*load_audio(path, config), config)
