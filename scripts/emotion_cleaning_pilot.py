"""Run a local, blind audit of a reproducible training-image sample."""
import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import random
import sqlite3

from PIL import Image

LABELS = {"sad": 0, "happy": 1, "neutral": 2}
PILOT_VERSION = 1
PER_GROUP = 50
REASONS = ("Non-human face", "Cartoon or stylized", "Text, icon or blank",
           "Severe crop", "Extreme side profile", "Severe blur",
           "Substantial occlusion", "Multiple faces", "Unreadable", "Other")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_file(root, relative):
    path = root / relative
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError(f"Unsafe source path: {relative}")
    return path


def inventory(root, manifest, seed):
    reader = csv.DictReader(StringIO(manifest.decode("utf-8-sig"), newline=""))
    groups = {"previously_flagged": [], "random_unflagged": []}
    seen_paths = set()
    seen_ids = set()
    for row in reader:
        if row["status"] != "retained" or row["output_split"] != "train":
            continue
        relative = row["output_path"]
        parts = relative.split("/")
        audit_id = row["audit_id"]
        if (len(parts) != 3 or parts[0] != "train" or parts[1] not in LABELS
                or any(p in ("", ".", "..") or chr(92) in p or ":" in p for p in parts)
                or parts[1] != row["original_label"] or int(row["model_id"]) != LABELS[parts[1]]
                or relative.casefold() in seen_paths or not audit_id or audit_id in seen_ids):
            raise ValueError(f"Invalid manifest entry: {relative}")
        seen_paths.add(relative.casefold())
        seen_ids.add(audit_id)
        group = ("previously_flagged" if row["retained_outside_scope_flag"].lower() == "true"
                 else "random_unflagged")
        groups[group].append(row)

    rng = random.Random(seed)
    selected = []
    for group, rows in groups.items():
        rows.sort(key=lambda row: row["audit_id"])
        selected.extend((group, row) for row in rng.sample(rows, min(PER_GROUP, len(rows))))
    rng.shuffle(selected)
    for position, (group, row) in enumerate(selected, 1):
        relative = row["output_path"]
        data = source_file(root, relative).read_bytes()
        digest = sha(data)
        if digest != row["file_sha256"]:
            raise ValueError(f"Source hash mismatch: {relative}")
        try:
            with Image.open(BytesIO(data)) as image:
                gray = image.convert("L")
            pixels = sha(f"{gray.width}x{gray.height}:".encode() + gray.tobytes())
            darkest, brightest = gray.getextrema()
            local_check = "constant_image" if darkest == brightest else "decoded"
        except (OSError, ValueError, Image.DecompressionBombError):
            pixels, local_check = "", "unreadable"
        yield (relative, row["audit_id"], f"P{position:03}", group, digest, pixels, local_check)


def open_review(root, db_path, seed):
    if db_path.is_relative_to(root) or root.is_relative_to(db_path):
        raise ValueError("Put the review database outside the source dataset.")
    manifest = source_file(root, "manifest.csv").read_bytes()
    metadata = (str(root), sha(manifest), json.dumps({'version': PILOT_VERSION, 'per_group': PER_GROUP, 'seed': seed}))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS session(root, manifest_sha256, settings);
        CREATE TABLE IF NOT EXISTS samples(
            path PRIMARY KEY, audit_id UNIQUE, pilot_id UNIQUE, sample_group,
            file_sha256, pixel_sha256, local_check);
        CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY, path REFERENCES samples(path), action, reason, reviewer,
            undo_of INTEGER UNIQUE REFERENCES events(id),
            time_utc DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')));
        CREATE INDEX IF NOT EXISTS event_path ON events(path, id);
        CREATE VIEW IF NOT EXISTS current_review AS
            SELECT s.*, coalesce(e.action, 'Pending') AS decision,
                   coalesce(e.reason, '') AS reason, e.reviewer, e.time_utc
            FROM samples s LEFT JOIN events e ON e.id = (
                SELECT a.id FROM events a WHERE a.path = s.path AND a.undo_of IS NULL
                AND NOT EXISTS (SELECT 1 FROM events u WHERE u.undo_of = a.id)
                ORDER BY a.id DESC LIMIT 1);
    """)
    db.execute("BEGIN IMMEDIATE")
    try:
        saved = db.execute("SELECT * FROM session").fetchone()
        if saved is None:
            db.executemany("INSERT INTO samples VALUES (?,?,?,?,?,?,?)", inventory(root, manifest, seed))
            if not db.execute("SELECT 1 FROM samples LIMIT 1").fetchone():
                raise ValueError("No retained images in the parent manifest.")
            db.execute("INSERT INTO session VALUES (?,?,?)", metadata)
        elif tuple(saved) != metadata:
            raise ValueError("Source or sampling settings changed. Use the original settings or a new review database.")
        db.commit()
    except BaseException:
        db.close()
        raise
    return db


def decide(db, path, action, reason, reviewer):
    if action not in ("Keep", "Exclude", "Unsure") or not reviewer.strip():
        raise ValueError("Select a decision and provide a reviewer name.")
    if action == "Exclude" and reason not in REASONS:
        raise ValueError("Choose an exclusion reason.")
    db.execute("INSERT INTO events(path, action, reason, reviewer) VALUES (?,?,?,?)",
               (path, action, reason if action == "Exclude" else "", reviewer))


def undo(db, reviewer, after_event=0):
    row = db.execute("""
        INSERT INTO events(path, action, reason, reviewer, undo_of)
        SELECT e.path, 'Undo', '', ?, e.id FROM events e WHERE e.undo_of IS NULL AND e.id > ?
        AND NOT EXISTS (SELECT 1 FROM events u WHERE u.undo_of = e.id)
        ORDER BY e.id DESC LIMIT 1 RETURNING path
    """, (reviewer, after_event)).fetchone()
    return row["path"] if row else None


def summary(db):
    groups = {}
    for row in db.execute("""
        SELECT sample_group, decision, count(*) AS total
        FROM current_review GROUP BY sample_group, decision ORDER BY sample_group, decision
    """):
        groups.setdefault(row["sample_group"], {})[row["decision"]] = row["total"]
    checks = dict(db.execute("SELECT local_check, count(*) FROM samples GROUP BY local_check"))
    duplicates = db.execute("""
        SELECT count(*) FROM (
            SELECT pixel_sha256 FROM samples WHERE pixel_sha256 != ''
            GROUP BY pixel_sha256 HAVING count(*) > 1)
    """).fetchone()[0]
    return {"settings": json.loads(db.execute("SELECT settings FROM session").fetchone()[0]),
            "decisions_by_sampling_group": groups, "local_checks": checks,
            "exact_grayscale_pixel_duplicate_groups_in_sample": duplicates}


def review(root, db, reviewer, *, ranked=False, after_event=0):
    import tkinter as tk
    from tkinter import messagebox, ttk
    from PIL import ImageTk

    window = tk.Tk()
    heading = "Ranked training review" if ranked else "Training image audit"
    window.title(heading)
    window.geometry("830x680")
    window.configure(padx=24, pady=20)
    previews = ttk.Frame(window)
    small_panel = ttk.Frame(previews)
    small_panel.pack(side="left", padx=(12, 20))
    ttk.Label(small_panel, text="Small preview").pack(pady=(0, 6))
    small_label = ttk.Label(small_panel, anchor="center")
    small_label.pack()
    image_label = ttk.Label(previews, anchor="center")
    image_label.pack(side="left", expand=True, fill="both")
    status = tk.StringVar()
    details = tk.StringVar()
    group = tk.StringVar(value="Pending")
    show = tk.BooleanVar()
    reason = tk.StringVar()
    current = None
    photo = None
    small_photo = None

    def refresh(path=None):
        nonlocal current, photo, small_photo
        counts = Counter(dict(db.execute("SELECT decision, count(*) FROM current_review GROUP BY decision")))
        status.set("   •   ".join(f"{key} {counts[key]:,}" for key in ("Pending", "Keep", "Exclude", "Unsure")))
        if path is None:
            current = db.execute("""
                SELECT current_review.* FROM current_review
                WHERE decision = ? ORDER BY pilot_id LIMIT 1
            """ if not ranked else """
                SELECT current_review.* FROM current_review
                JOIN scores USING(path) WHERE decision = ?
                ORDER BY exclude_score DESC, current_review.audit_id LIMIT 1
            """, (group.get(),)).fetchone()
        else:
            current = db.execute("SELECT * FROM current_review WHERE path = ?", (path,)).fetchone()
        reason.set("")
        photo = None
        small_photo = None
        small_label.configure(image="")
        if current is None:
            image_label.configure(image="", text="No images in this queue.")
            details.set("")
            return
        try:
            data = source_file(root, current["path"]).read_bytes()
            if sha(data) != current["file_sha256"]:
                raise ValueError("Source image changed")
            with Image.open(BytesIO(data)) as image:
                preview = image.convert("RGB")
            small = preview.copy()
            scale = 96 / max(small.size)
            small = small.resize(tuple(max(1, round(side * scale)) for side in small.size),
                                 Image.Resampling.NEAREST)
            small_photo = ImageTk.PhotoImage(small)
            small_label.configure(image=small_photo)
            preview_limit = min(400, int(window.winfo_screenheight() * 0.45))
            preview.thumbnail((preview_limit, preview_limit))
            if max(preview.size) < preview_limit:
                ratio = preview_limit / max(preview.size)
                preview = preview.resize(tuple(max(1, round(v * ratio)) for v in preview.size), Image.Resampling.NEAREST)
            photo = ImageTk.PhotoImage(preview)
            image_label.configure(image=photo, text="")
        except ValueError:
            image_label.configure(image="", text="Source integrity check failed. Check the source dataset.")
            details.set("")
            current = None
            return
        except (OSError, Image.DecompressionBombError):
            image_label.configure(image="", text="Image unavailable or unreadable.")
        describe()

    def describe():
        if current is None:
            return
        path = current["path"] if show.get() else "…/" + current["path"].split("/")[-1]
        details.set(f"{current['pilot_id']}  •  {path}")

    def save(action):
        if current is None:
            return
        try:
            decide(db, current["path"], action, reason.get(), reviewer)
        except ValueError as exc:
            messagebox.showwarning("Review decision", str(exc))
            return
        refresh()

    def undo_and_refresh():
        path = undo(db, reviewer, after_event)
        if path is None:
            messagebox.showinfo("Undo", "There are no new decisions to undo.")
        else:
            refresh(path)

    ttk.Label(window, text=heading, font=("Segoe UI", 22, "bold")).pack(anchor="w")
    ttk.Label(window, textvariable=status).pack(anchor="w", pady=(6, 12))
    bar = ttk.Frame(window)
    bar.pack(fill="x")
    ttk.Label(bar, text="Queue").pack(side="left", padx=(0, 8))
    chooser = ttk.Combobox(bar, state="readonly", textvariable=group, values=(
        "Pending", "Unsure"))
    chooser.pack(side="left")
    chooser.bind("<<ComboboxSelected>>", lambda event: refresh())
    ttk.Checkbutton(bar, text="Reveal full path", variable=show, command=describe).pack(side="right")
    controls = ttk.Frame(window)
    ttk.Label(window, text="Review saves automatically. Select a reason before excluding an image.").pack(
        side="bottom", anchor="w")
    controls.pack(side="bottom", fill="x", pady=8)
    ttk.Label(controls, text="Exclusion reason").pack(side="left", padx=(0, 6))
    ttk.Combobox(controls, state="readonly", textvariable=reason,
                 values=REASONS, width=24).pack(side="left", padx=(0, 8))
    for action in ("Keep", "Exclude", "Unsure"):
        ttk.Button(controls, text=action, command=lambda value=action: save(value)).pack(side="left", padx=3)
    ttk.Button(controls, text="Undo last decision", command=undo_and_refresh).pack(side="right")
    ttk.Label(window, textvariable=details, wraplength=770).pack(side="bottom", anchor="w")
    previews.pack(expand=True, fill="both", pady=8)
    refresh()
    window.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "review", "summary"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--reviewer", default="local")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.reviewer.strip():
        parser.error("reviewer cannot be blank")
    root = args.source.resolve()
    try:
        with closing(open_review(root, args.session.resolve(), args.seed)) as db:
            if args.command == "review":
                review(root, db, args.reviewer)
            else:
                print(json.dumps(summary(db), indent=2))
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
