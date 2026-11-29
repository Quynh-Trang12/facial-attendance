"""Local enrollment storage for three feature vectors per profile."""

import json
import re
import sqlite3
from contextlib import closing

import numpy as np

from .audio import FEATURE_DIM
from .common import ROOT

DEFAULT_DB = ROOT / "profiles" / "voice_profiles.sqlite3"
VALID_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", re.ASCII)


class ProfileError(ValueError):
    """A profile operation could not be completed."""


class MissingProfile(ProfileError):
    """The claimed identity has no enrollment."""


def validate_identity(profile_id, name=None):
    if not isinstance(profile_id, str) or not VALID_ID.fullmatch(profile_id):
        raise ProfileError("Use 1–64 letters, digits, underscores or hyphens for the profile ID.")
    if name is not None and (not isinstance(name, str) or not 1 <= len(name.strip()) <= 100):
        raise ProfileError("Enter a display name of 1–100 characters.")


class ProfileStore:
    def __init__(self, signature, reference_count=3, path=DEFAULT_DB):
        self.signature = signature
        self.reference_count = reference_count
        self.path = path

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            connection.execute("PRAGMA secure_delete=ON")
            connection.execute("""CREATE TABLE IF NOT EXISTS profiles (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, feature_signature TEXT NOT NULL,
                features TEXT NOT NULL, consent_at TEXT NOT NULL
            )""")
        except sqlite3.Error:
            connection.close()
            raise
        return connection

    def _validate_vectors(self, vectors):
        try:
            vectors = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ProfileError("Invalid enrollment vectors.") from exc
        if vectors.shape != (self.reference_count, FEATURE_DIM) or not np.isfinite(vectors).all():
            raise ProfileError("Invalid enrollment vectors.")
        return vectors

    def enroll(self, profile_id, name, vectors, *, consent):
        from datetime import datetime, timezone

        validate_identity(profile_id, name)
        if not isinstance(name, str) or not name.strip():
            raise ProfileError("A display name is required.")
        if consent is not True:
            raise ProfileError("Explicit consent is required before enrollment.")
        vectors = self._validate_vectors(vectors)
        try:
            with closing(self._connect()) as db, db:
                db.execute(
                    "INSERT INTO profiles VALUES (?, ?, ?, ?, ?)",
                    (profile_id, name.strip(), self.signature, json.dumps(vectors.tolist(), allow_nan=False),
                     datetime.now(timezone.utc).isoformat()),
                )
        except sqlite3.IntegrityError as exc:
            raise ProfileError("This profile ID already exists.") from exc

    def get(self, profile_id):
        validate_identity(profile_id)
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT feature_signature, features FROM profiles WHERE id = ?", (profile_id,),
            ).fetchone()
        if row is None:
            raise MissingProfile("No enrollment exists for the claimed ID.")
        signature, serialized = row
        if signature != self.signature:
            raise ProfileError("Profile features are incompatible. Delete the profile and re-enroll.")
        try:
            return self._validate_vectors(json.loads(serialized))
        except (TypeError, json.JSONDecodeError) as exc:
            raise ProfileError("Profile features are unreadable.") from exc

    def list(self):
        with closing(self._connect()) as db:
            return db.execute("SELECT id, name FROM profiles ORDER BY id").fetchall()

    def delete(self, profile_id):
        validate_identity(profile_id)
        with closing(self._connect()) as db, db:
            result = db.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))
            if result.rowcount != 1:
                raise MissingProfile("No enrollment exists for the claimed ID.")
