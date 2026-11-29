"""Daily check-ins, separate from the historical session attendance database."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .store import AttendanceRecord


class CheckInStore:
    def __init__(self, path, *, clock=None):
        self.path = Path(path).resolve()
        self.clock = clock or (lambda: datetime.now().astimezone())

    def _initialize(self, db):
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if tables - {"check_ins"}:
            raise sqlite3.DatabaseError(
                "Select a new check-in database; existing data was preserved."
            )
        db.execute("""CREATE TABLE IF NOT EXISTS check_ins (
            id TEXT PRIMARY KEY,
            person_id TEXT NOT NULL,
            person_name TEXT NOT NULL,
            checked_in_at TEXT NOT NULL,
            check_in_date TEXT NOT NULL,
            UNIQUE(person_id, check_in_date)
        )""")
        columns = {row[1] for row in db.execute("PRAGMA table_info(check_ins)")}
        if columns != {
            "id",
            "person_id",
            "person_name",
            "checked_in_at",
            "check_in_date",
        }:
            raise sqlite3.DatabaseError(
                "Unsupported check-in schema; select a new database."
            )

    def _insert(self, session_id, person_id, person_name):
        now = self.clock()
        if now.tzinfo is None:
            raise ValueError("Check-in clock must include a timezone")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=0)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._initialize(db)
            record = AttendanceRecord(
                uuid4().hex,
                person_id,
                person_name,
                session_id,
                now.astimezone(UTC).isoformat(),
            )
            inserted = db.execute(
                "INSERT INTO check_ins VALUES (?, ?, ?, ?, ?) ON CONFLICT(person_id, check_in_date) DO NOTHING",
                (
                    record.attendance_id,
                    person_id,
                    person_name,
                    record.recorded_at,
                    now.date().isoformat(),
                ),
            ).rowcount
        return record if inserted else None

    def today(self):
        if not self.path.exists():
            return []
        with closing(sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True)) as db:
            return [
                AttendanceRecord(row[0], row[1], row[2], "", row[3])
                for row in db.execute(
                    "SELECT id, person_id, person_name, checked_in_at FROM check_ins WHERE check_in_date=? ORDER BY checked_in_at DESC, id",
                    (self.clock().date().isoformat(),),
                )
            ]

    def clear(self):
        """Delete all daily check-ins for an explicit local demo reset."""
        if not self.path.exists():
            return
        with closing(sqlite3.connect(self.path, timeout=0)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._initialize(db)
            db.execute("DELETE FROM check_ins")

    def find_today(self, person_id):
        return next((row for row in self.today() if row.person_id == person_id), None)
