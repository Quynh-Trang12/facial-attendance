"""Content- and configuration-addressed cache for utterance vectors."""

import logging
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import FEATURE_DIM, InvalidAudio, extract_file
from .common import DATA, digest_file, fingerprint

LOGGER = logging.getLogger(__name__)


def feature_signature(audio):
    return fingerprint({
        "audio": asdict(audio),
        "implementation": digest_file(Path(__file__).with_name("audio.py")),
        "dependencies": {
            name: version(name) for name in ("librosa", "numpy", "scipy", "soundfile", "soxr", "numba")
        },
    })


class FeatureCache:
    def __init__(self, audio, base=DATA / "cache"):
        self.audio = audio
        self.key = feature_signature(audio)
        self.root = base / self.key
        self.root.mkdir(parents=True, exist_ok=True)

    def get(self, path):
        key = digest_file(path)
        destination = self.root / f"{key}.npy"
        try:
            features = np.load(destination, allow_pickle=False)
            if features.shape == (FEATURE_DIM,) and features.dtype == np.float32 and np.isfinite(features).all():
                return features, True
        except (OSError, ValueError, EOFError):
            pass
        features = extract_file(path, self.audio)
        with NamedTemporaryFile(dir=self.root, suffix=".tmp", delete=False) as file:
            temp = Path(file.name)
            try:
                np.save(file, features, allow_pickle=False)
            except BaseException:
                file.close()
                temp.unlink(missing_ok=True)
                raise
        try:
            temp.replace(destination)
        finally:
            temp.unlink(missing_ok=True)
        return features, False


def extract_records(records, audio, threads):
    start = perf_counter()
    cache = FeatureCache(audio)
    features, rejected = {}, []
    hits = 0
    with threadpool_limits(limits=threads):
        for index, record in enumerate(records, 1):
            try:
                vector, hit = cache.get(DATA / record["path"])
                features[record["id"]] = vector
                hits += int(hit)
            except (InvalidAudio, OSError) as exc:
                rejected.append({"id": record["id"], "path": record["path"], "reason": str(exc)})
            if index % 250 == 0:
                LOGGER.info("Features: %d/%d processed, %d accepted, %d cache hits",
                            index, len(records), len(features), hits)
    return features, {
        "accepted": len(features), "cache_hits": hits, "rejected": rejected,
        "seconds": perf_counter() - start, "signature": cache.key,
    }
