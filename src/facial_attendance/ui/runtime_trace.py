"""Queryable local runtime evidence, written on a bounded background queue.

No pixels, embeddings, names or arbitrary exception messages are retained.
This database is observational and never supplies an authorization decision.
"""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

DEFAULT_TRACE_DB = (
    Path(__file__).resolve().parents[3] / "artifacts/diagnostics/runtime.sqlite3"
)
SCHEMA_VERSION = 1
FIELDS = (
    "generation",
    "sequence",
    "capture_id",
    "captured_monotonic_s",
    "attendance_session_id",
    "subject_key",
    "recognition_score",
    "recognition_accepted",
    "attempt_id",
    "status",
    "reason",
    "score",
    "threshold",
    "inference_ms",
    "liveness_ms",
    "sampled_emotion",
    "capture_age_ms",
    "pose_x",
    "pose_y",
    "neutral_x",
    "neutral_y",
    "expected_x",
    "expected_y",
    "accepted_count",
    "face_count",
    "model_version",
    "precision",
    "brightness",
    "contrast",
    "blur",
    "bbox_json",
    "details_json",
)
SCHEMA = """
CREATE TABLE trace_sessions (
    session_id TEXT PRIMARY KEY, started_utc TEXT NOT NULL,
    ended_utc TEXT, metadata_json TEXT NOT NULL, dropped_events INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE trace_events (
    event_id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES trace_sessions(session_id),
    occurred_utc TEXT NOT NULL, monotonic_s REAL NOT NULL, kind TEXT NOT NULL,
    generation INTEGER, sequence INTEGER, capture_id TEXT, captured_monotonic_s REAL, attempt_id TEXT,
    attendance_session_id TEXT, subject_key TEXT, recognition_score REAL, recognition_accepted INTEGER,
    status TEXT, reason TEXT, score REAL, threshold REAL,
    inference_ms REAL, liveness_ms REAL, sampled_emotion INTEGER, capture_age_ms REAL,
    pose_x REAL, pose_y REAL, neutral_x REAL, neutral_y REAL,
    expected_x INTEGER, expected_y INTEGER, accepted_count INTEGER, face_count INTEGER,
    model_version TEXT, precision TEXT, brightness REAL, contrast REAL, blur REAL,
    bbox_json TEXT, details_json TEXT
);
CREATE INDEX trace_frame ON trace_events(session_id, generation, sequence, event_id);
CREATE INDEX trace_attempt ON trace_events(session_id, attempt_id, event_id);
CREATE INDEX trace_kind ON trace_events(session_id, kind, event_id);
"""


class RuntimeTrace:
    """One writer; saturated queues report drops instead of blocking the preview."""

    def __init__(self, path, metadata, *, capacity=2048, protected_paths=()):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Trace queue capacity must be a positive integer")
        self.path = Path(path).resolve()
        for protected in protected_paths:
            protected = Path(protected).resolve()
            if self.path == protected or (
                self.path.exists()
                and protected.exists()
                and self.path.samefile(protected)
            ):
                raise ValueError(
                    "Runtime trace must be separate from profile and attendance databases"
                )
        self.session_id = uuid4().hex
        self.dropped = self.written = 0
        self.error = None
        self._closed = False
        self._queue = Queue(maxsize=capacity)
        self._stop = Event()
        self._ready = Event()
        self._metadata = json.dumps(metadata, sort_keys=True, allow_nan=False)
        self._thread = Thread(target=self._run, name="runtime-trace", daemon=True)
        self._thread.start()
        if not self._ready.wait(5):
            self._stop.set()
            raise OSError("Runtime trace initialization timed out")
        if self.error:
            raise OSError(f"Runtime trace unavailable: {self.error}")

    def record(self, kind, *, token=None, **fields):
        unknown = fields.keys() - set(FIELDS)
        if unknown:
            raise ValueError(f"Unknown trace fields: {sorted(unknown)}")
        if self._closed or self.error:
            return False
        if token is not None:
            fields.update(generation=token[0], sequence=token[1])
        values = (
            self.session_id,
            datetime.now(UTC).isoformat(timespec="milliseconds"),
            monotonic(),
            kind,
            *(fields.get(name) for name in FIELDS),
        )
        try:
            self._queue.put_nowait(values)
        except Full:
            self.dropped += 1
            return False
        return True

    def status(self):
        return {
            "session_id": self.session_id,
            "database": str(self.path),
            "written": self.written,
            "queued": self._queue.qsize(),
            "dropped": self.dropped,
            "error": self.error,
        }

    def _run(self):
        db = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, timeout=2)
            version = db.execute("PRAGMA user_version").fetchone()[0]
            tables = db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            if version == 0 and not tables:
                db.executescript(SCHEMA)
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            elif version != SCHEMA_VERSION or {row[0] for row in tables} != {
                "trace_sessions",
                "trace_events",
            }:
                raise ValueError(
                    "Not a supported runtime trace database; existing data was preserved"
                )
            columns_present = {
                row[1] for row in db.execute("PRAGMA table_info(trace_events)")
            }
            if columns_present != {
                "event_id",
                "session_id",
                "occurred_utc",
                "monotonic_s",
                "kind",
                *FIELDS,
            }:
                raise ValueError(
                    "Unsupported runtime trace columns; existing data was preserved"
                )
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute(
                "INSERT INTO trace_sessions (session_id, started_utc, metadata_json) VALUES (?, ?, ?)",
                (self.session_id, datetime.now(UTC).isoformat(), self._metadata),
            )
            db.commit()
            self._ready.set()
            columns = "session_id,occurred_utc,monotonic_s,kind," + ",".join(FIELDS)
            insert = f"INSERT INTO trace_events ({columns}) VALUES ({','.join('?' for _ in range(4 + len(FIELDS)))})"
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    row = self._queue.get(timeout=0.1)
                except Empty:
                    continue
                batch = [row]
                while len(batch) < self._queue.maxsize:
                    try:
                        batch.append(self._queue.get_nowait())
                    except Empty:
                        break
                with db:
                    db.executemany(insert, batch)
                    db.execute(
                        "UPDATE trace_sessions SET dropped_events=? WHERE session_id=?",
                        (self.dropped, self.session_id),
                    )
                self.written += len(batch)
            with db:
                db.execute(
                    "UPDATE trace_sessions SET ended_utc=?, dropped_events=? WHERE session_id=?",
                    (datetime.now(UTC).isoformat(), self.dropped, self.session_id),
                )
        except (OSError, ValueError, sqlite3.Error) as error:
            self.error = f"{type(error).__name__}: {error}"
            print(f"RUNTIME_TRACE_ERROR {self.error}", file=sys.stderr)
        finally:
            self._ready.set()
            if db is not None:
                db.close()

    def close(self):
        if not self._closed:
            self.record(
                "session_end", details_json=json.dumps({"dropped": self.dropped})
            )
            self._closed = True
            self._stop.set()
        self._thread.join(timeout=3)
        if self._thread.is_alive():
            self.error = "Trace flush did not finish before shutdown"
            print(f"RUNTIME_TRACE_ERROR {self.error}", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Read local runtime trace evidence as JSON. Never writes to the database."
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_TRACE_DB)
    parser.add_argument("--session")
    parser.add_argument("--attempt")
    parser.add_argument("--sequence", type=int)
    parser.add_argument("--kind")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 10000:
        parser.error("--limit must be between 1 and 10000")
    try:
        with closing(
            sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.row_factory = sqlite3.Row
            if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                raise ValueError("Unsupported runtime trace schema")
            clauses, values = [], []
            for column, value in (
                ("session_id", args.session),
                ("attempt_id", args.attempt),
                ("sequence", args.sequence),
                ("kind", args.kind),
            ):
                if value is not None:
                    clauses.append(f"{column}=?")
                    values.append(value)
            where = " WHERE " + " AND ".join(clauses) if clauses else ""
            rows = db.execute(
                "SELECT * FROM trace_events"
                + where
                + " ORDER BY event_id DESC LIMIT ?",
                [*values, args.limit],
            )
            result = {
                "sessions": [
                    dict(row)
                    for row in db.execute(
                        "SELECT * FROM trace_sessions ORDER BY started_utc DESC LIMIT ?",
                        (args.limit,),
                    )
                ],
                "events": [dict(row) for row in rows],
            }
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Cannot read runtime trace: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
