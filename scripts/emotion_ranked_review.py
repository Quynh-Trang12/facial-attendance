"""Open a local training review queue ordered by saved suitability scores."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from emotion_cleaning_pilot import review


def connect(path, *, readonly=False):
    address = path.as_uri() + ("?mode=ro" if readonly else "?mode=rw")
    db = sqlite3.connect(address, uri=True, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    return db


def prepare(evaluation, session):
    with closing(connect(evaluation, readonly=True)) as source:
        root = Path(source.execute("SELECT root FROM evaluation").fetchone()[0]).resolve()
        if session.is_relative_to(root) or session.exists():
            raise ValueError("Choose a new ranked review database outside the source dataset.")
        if source.execute("SELECT count(*) FROM current_review WHERE decision='Pending'").fetchone()[0]:
            raise ValueError("Finish the blind evaluation before opening the ranked review.")
        with TemporaryDirectory(dir=session.parent) as temporary:
            working = Path(temporary) / "ranked.sqlite"
            with closing(sqlite3.connect(working)) as target:
                source.backup(target)
                with target:
                    target.execute("CREATE TABLE ranked_review(baseline_event_id INTEGER NOT NULL)")
                    target.execute("""
                        INSERT INTO ranked_review SELECT coalesce(max(id), 0) FROM events
                    """)
                    target.execute("CREATE INDEX ranked_score ON scores(exclude_score DESC, audit_id)")
                    target.execute("CREATE INDEX ranked_event_path ON events(path, id)")
                    target.execute("""
                        INSERT INTO samples(path, audit_id, pilot_id, sample_group, file_sha256,
                                            pixel_sha256, local_check)
                        SELECT path, audit_id, 'R' || audit_id, 'ranked', file_sha256,
                               pixel_sha256, 'decoded'
                        FROM scores WHERE NOT EXISTS (
                            SELECT 1 FROM samples WHERE samples.path = scores.path
                        )
                    """)
            working.rename(session)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "review"))
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--reviewer", default="local")
    args = parser.parse_args()
    if not args.reviewer.strip():
        parser.error("reviewer cannot be blank")
    session = args.session.resolve()
    try:
        if args.command == "prepare":
            if args.evaluation is None:
                parser.error("prepare requires --evaluation")
            prepare(args.evaluation.resolve(), session)
            print(f"Ranked review database created at {session}")
        else:
            with closing(connect(session)) as db:
                root = Path(db.execute("SELECT root FROM evaluation").fetchone()[0])
                baseline = db.execute("SELECT baseline_event_id FROM ranked_review").fetchone()[0]
                review(root, db, args.reviewer, ranked=True, after_event=baseline)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
