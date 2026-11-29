"""Score the training pool and lock a blind suitability evaluation."""
import argparse
from contextlib import closing
import csv
from io import BytesIO
import json
from pathlib import Path
import random
import sqlite3

from PIL import Image
from emotion_cleaning_pilot import review, source_file
from emotion_cleaning_pilot import sha

SEED = 73
BATCH_SIZE = 64


def inventory(root, snapshot, classifier):
    raw = snapshot.read_bytes()
    data = json.loads(raw)
    if sha(raw) != classifier["snapshot_sha256"]:
        raise ValueError("Classifier and training snapshot differ.")
    if Path(data["session"]["root"]).resolve() != root:
        raise ValueError("Training pool differs from the snapshot source.")
    manifest = source_file(root, "manifest.csv")
    digest = sha(manifest.read_bytes())
    if digest != classifier["source_manifest_sha256"]:
        raise ValueError("Source manifest changed.")
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["status"] == "retained" and r["output_split"] == "train"]
    return data["training_rows"], sorted(rows, key=lambda r: r["audit_id"])


def score_pool(root, rows, fitting_rows, weights, classifier):
    from emotion_suitability import encoder, features, predict

    fit_files = {r["file_sha256"] for r in fitting_rows}
    fit_pixels = {r["pixel_sha256"] for r in fitting_rows if r["pixel_sha256"]}
    model = encoder(weights)
    for start in range(0, len(rows), BATCH_SIZE):
        batch, images = [], []
        for row in rows[start:start + BATCH_SIZE]:
            relative = row["output_path"]
            if relative.split("/")[0] != "train":
                raise ValueError(f"Invalid training path: {relative}")
            data = source_file(root, relative).read_bytes()
            digest = sha(data)
            if digest != row["file_sha256"]:
                raise ValueError(f"Source hash mismatch: {relative}")
            if digest in fit_files:
                continue
            with Image.open(BytesIO(data)) as image:
                gray = image.convert("L")
            pixels = sha(f"{gray.width}x{gray.height}:".encode() + gray.tobytes())
            if pixels in fit_pixels:
                continue
            batch.append((relative, row["audit_id"], digest, pixels))
            images.append(data)
        if images:
            for entry, score in zip(batch, predict(features(model, images), classifier), strict=True):
                yield (*entry, float(score))
        if (start // BATCH_SIZE) % 16 == 15:
            print(f"Checked {min(start + BATCH_SIZE, len(rows)):,} of {len(rows):,} training images.", flush=True)


def lock_samples(scored):
    rng = random.Random(SEED)
    random_rows = rng.sample(scored, 100)
    top_rows = sorted(scored, key=lambda r: (-r[4], r[1]))[:50]
    by_path = {r[0]: r for r in random_rows + top_rows}
    random_paths = {r[0] for r in random_rows}
    top_paths = {r[0] for r in top_rows}
    selected = list(by_path.values())
    rng.shuffle(selected)
    return [(r, f"E{i:03}", int(r[0] in random_paths), int(r[0] in top_paths))
            for i, r in enumerate(selected, 1)]


def build(args, root):
    import torch
    from emotion_suitability import load_classifier

    torch.set_num_threads(4)
    classifier = load_classifier(args.classifier)
    fitting_rows, rows = inventory(root, args.snapshot, classifier)
    if args.session.exists() or args.session.is_relative_to(root):
        raise ValueError("Choose a new evaluation database outside the source dataset.")
    scored = list(score_pool(root, rows, fitting_rows, args.weights, classifier))
    selected = lock_samples(scored)
    # The gallery reads the same schema as the pilot, but this database has its own inventory.
    with args.session.open("xb"):
        pass
    with closing(sqlite3.connect(args.session)) as db, db:
        db.executescript("""
            CREATE TABLE evaluation(root, classifier_sha256, snapshot_sha256, seed, pool_size);
            CREATE TABLE scores(path PRIMARY KEY, audit_id, file_sha256, pixel_sha256, exclude_score);
            CREATE TABLE membership(path PRIMARY KEY, random_sample, top_sample);
            CREATE TABLE samples(
                path PRIMARY KEY, audit_id UNIQUE, pilot_id UNIQUE, sample_group,
                file_sha256, pixel_sha256, local_check);
            CREATE TABLE events(
                id INTEGER PRIMARY KEY, path REFERENCES samples(path), action, reason, reviewer,
                undo_of INTEGER UNIQUE REFERENCES events(id),
                time_utc DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')));
            CREATE VIEW current_review AS
                SELECT s.*, coalesce(e.action, 'Pending') AS decision,
                       coalesce(e.reason, '') AS reason, e.reviewer, e.time_utc
                FROM samples s LEFT JOIN events e ON e.id = (
                    SELECT a.id FROM events a WHERE a.path = s.path AND a.undo_of IS NULL
                    AND NOT EXISTS (SELECT 1 FROM events u WHERE u.undo_of = a.id)
                    ORDER BY a.id DESC LIMIT 1);
        """)
        db.execute("INSERT INTO evaluation VALUES (?,?,?,?,?)",
                   (str(root), sha(args.classifier.read_bytes()), sha(args.snapshot.read_bytes()), SEED, len(scored)))
        db.executemany("INSERT INTO scores VALUES (?,?,?,?,?)", scored)
        db.executemany("INSERT INTO samples VALUES (?,?,?,'blind',?,?,'decoded')",
                       [(r[0], r[1], image_id, r[2], r[3]) for r, image_id, _, _ in selected])
        db.executemany("INSERT INTO membership VALUES (?,?,?)",
                       [(r[0], random_member, top_member) for r, _, random_member, top_member in selected])
    print(json.dumps({"training_inventory": len(rows), "eligible_scored": len(scored),
                      "pilot_or_exact_copy_omitted": len(rows) - len(scored),
                      "random": 100, "top": 50, "unique_review_images": len(selected),
                      "overlap": 150 - len(selected)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "review"))
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--classifier", type=Path)
    parser.add_argument("--reviewer", default="local")
    args = parser.parse_args()
    args.session = args.session.resolve()
    if args.command == "build":
        if not all((args.source, args.snapshot, args.weights, args.classifier)):
            parser.error("build requires --source, --snapshot, --weights and --classifier")
        build(args, args.source.resolve())
    else:
        if not args.session.is_file():
            parser.error("Evaluation database is missing.")
        with closing(sqlite3.connect(args.session, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            root = Path(db.execute("SELECT root FROM evaluation").fetchone()[0])
            review(root, db, args.reviewer)


if __name__ == "__main__":
    main()
