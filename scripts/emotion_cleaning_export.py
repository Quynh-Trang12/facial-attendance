"""Export a verified dataset version from local human review decisions."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from PIL import Image

from emotion_cleaning_pilot import LABELS, sha, source_file

SPLITS = ("train", "val", "test")


def csv_write(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_session(path, ranked=False):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        metadata = dict(db.execute(
            "SELECT * FROM evaluation" if ranked else "SELECT * FROM session").fetchone())
        decisions = {row["path"]: dict(row) for row in db.execute("SELECT * FROM current_review")}
        history = [dict(row) for row in db.execute("SELECT * FROM events ORDER BY id")]
        if ranked:
            metadata.update(db.execute("SELECT * FROM ranked_review").fetchone())
            scores = {row[0]: row[1] for row in db.execute("SELECT path,exclude_score FROM scores")}
        else:
            scores = {}
    return metadata, decisions, history, scores


def duplicate_report(stage, records):
    groups = defaultdict(list)
    for row in records:
        for kind in ("file_sha256", "decoded_pixel_sha256"):
            groups[kind, row[kind]].append(row)
    findings = []
    counts = {"before": 0, "after": 0}
    for (kind, digest), group in groups.items():
        retained = [r for r in group if r["status"] == "retained"]
        for phase, members in (("before", group), ("after", retained)):
            if len({r["output_split"] for r in members}) > 1:
                counts[phase] += 1
                findings.extend({"phase": phase, "hash_type": kind, "hash": digest,
                                 "split": r["output_split"], "path": r["source_path"]}
                                for r in members)
    csv_write(stage / "cross-split-duplicates.csv", ("phase", "hash_type", "hash", "split", "path"), findings)
    return counts


def export(root, pilot, ranked, classifier_path, output):
    if output.exists() or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Choose a new output folder outside the source dataset.")
    pilot_meta, pilot_decisions, pilot_events, _ = read_session(pilot)
    ranked_meta, ranked_decisions, ranked_events, scores = read_session(ranked, ranked=True)
    all_decisions = pilot_decisions | ranked_decisions
    if len(all_decisions) != len(pilot_decisions) + len(ranked_decisions):
        raise ValueError("Pilot and ranked review contain overlapping images.")
    if any(Path(meta["root"]).resolve() != root for meta in (pilot_meta, ranked_meta)):
        raise ValueError("Review databases belong to a different source dataset.")
    raw_model = classifier_path.read_bytes()
    if sha(raw_model) != ranked_meta["classifier_sha256"]:
        raise ValueError("The classifier does not match the ranked review.")
    classifier = json.loads(raw_model)
    manifest = source_file(root, "manifest.csv").read_bytes()
    if sha(manifest) != pilot_meta["manifest_sha256"] or sha(manifest) != classifier["source_manifest_sha256"]:
        raise ValueError("Source manifest checksum mismatch.")
    label_map = source_file(root, "label-mapping.json").read_bytes()
    if json.loads(label_map)["model_ids"] != LABELS:
        raise ValueError("Source label mapping differs.")
    rows = [row for row in csv.DictReader(manifest.decode("utf-8-sig").splitlines())
            if row["status"] == "retained"]
    if len({row["output_path"].casefold() for row in rows}) != len(rows):
        raise ValueError("Duplicate source paths.")
    if not set(all_decisions) <= {row["output_path"] for row in rows}:
        raise ValueError("Review records include paths outside the inventory.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "dataset"
        for split in SPLITS:
            for label in LABELS:
                (stage / split / label).mkdir(parents=True)
        records = []
        for index, row in enumerate(rows, 1):
            relative = row["output_path"]
            split, label, _ = relative.split("/")
            if (split not in SPLITS or split != row["output_split"]
                    or label != row["original_label"] or LABELS[label] != int(row["model_id"])):
                raise ValueError(f"Invalid split or label: {relative}")
            source = source_file(root, relative)
            raw = source.read_bytes()
            digest = sha(raw)
            match = all_decisions.get(relative, {})
            if digest != row["file_sha256"] or (match and digest != match["file_sha256"]):
                raise ValueError(f"Source image checksum mismatch: {relative}")
            decision = match.get("decision", "Pending")
            if decision not in ("Pending", "Keep", "Exclude", "Unsure"):
                raise ValueError(f"Invalid saved decision for {relative}")
            if decision == "Exclude" and (split != "train" or not match["reason"]):
                raise ValueError(f"Invalid exclusion for {relative}")
            with Image.open(BytesIO(raw)) as image:
                gray = image.convert("L")
            pixels = sha(f"{gray.width}x{gray.height}:".encode() + gray.tobytes())
            kept = decision != "Exclude"
            if kept:
                (stage / relative).write_bytes(raw)
            records.append(dict(
                audit_id=row["audit_id"], source_path=relative, upstream_source_path=row["source_path"],
                original_label=label, model_id=row["model_id"], original_split=row["original_split"],
                output_split=split, output_path=relative if kept else "",
                status="retained" if kept else "excluded",
                decision="Unreviewed" if decision == "Pending" else decision,
                reason=match.get("reason", ""), reviewer=match.get("reviewer", ""),
                time_utc=match.get("time_utc", ""), file_sha256=digest, pixel_sha256=row["pixel_sha256"],
                decoded_pixel_sha256=pixels, previously_flagged=row["retained_outside_scope_flag"],
                exclude_score=scores.get(relative, ""), review_id=match.get("pilot_id", ""),
                review_session="pilot" if relative in pilot_decisions else
                "ranked" if relative in ranked_decisions else "",
            ))
            if index % 4096 == 0:
                print(f"Processed {index:,} of {len(rows):,} source images.", flush=True)

        retained = [r for r in records if r["status"] == "retained"]
        for row in records:
            relative = row["source_path"]
            digest = row["file_sha256"]
            if sha(source_file(root, relative).read_bytes()) != digest:
                raise ValueError(f"Source changed during export: {relative}")
            if row["output_path"] and sha((stage / relative).read_bytes()) != digest:
                raise ValueError(f"Copied file checksum mismatch: {relative}")
            if not row["output_path"] and (stage / relative).exists():
                raise ValueError(f"Excluded image present: {relative}")
        if sha(source_file(root, "manifest.csv").read_bytes()) != sha(manifest):
            raise ValueError("Source manifest changed during export.")
        if source_file(root, "label-mapping.json").read_bytes() != label_map:
            raise ValueError("Source label mapping changed during export.")
        expected = {r["output_path"] for r in retained}
        actual = {p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()}
        if actual != expected:
            raise ValueError("Output inventory does not match the manifest.")

        csv_write(stage / "manifest.csv", list(records[0]), records)
        events = [{"session": session, **event} for session, items in
                  (("pilot", pilot_events), ("ranked", ranked_events)) for event in items]
        csv_write(stage / "decision-history.csv", list(events[0]), events)
        before = Counter((r["output_split"], r["original_label"]) for r in records)
        after = Counter((r["output_split"], r["original_label"]) for r in retained)
        counts = [dict(split=s, label=l, model_id=LABELS[l], before=before[s, l],
                       after=after[s, l], excluded=before[s, l]-after[s, l])
                  for s in SPLITS for l in LABELS]
        csv_write(stage / "class-counts.csv", list(counts[0]), counts)
        decisions = Counter(r["decision"] for r in records)
        summary = dict(
            parent_root=str(root), parent_manifest_sha256=sha(manifest),
            partial_review=True, decisions=decisions,
            exclusion_reasons=Counter(r["reason"] for r in records if r["decision"] == "Exclude"),
            images_before=len(records), images_after=len(retained), class_counts=counts,
            exact_cross_split_hash_groups=duplicate_report(stage, records),
            screening=dict(role="Review order only", classifier_sha256=sha(raw_model),
                           weights_sha256=classifier["weights_sha256"], preprocessing=classifier["preprocessing"],
                           estimator=classifier["estimator"], training_snapshot_sha256=classifier["snapshot_sha256"],
                           evaluation_seed=ranked_meta["seed"]),
            verification=dict(source_images_rehashed=len(records), copied_images_rehashed=len(retained),
                              validation_and_test_unchanged=True,
                              benchmark_note="The test split was examined during earlier dataset work. No accuracy comparison was run."),
        )
        (stage / "label-mapping.json").write_bytes(label_map)
        (stage / "cleaning-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        stage.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pilot", "ranked", "classifier", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    summary = export(args.source.resolve(), args.pilot, args.ranked, args.classifier, args.output.resolve())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
