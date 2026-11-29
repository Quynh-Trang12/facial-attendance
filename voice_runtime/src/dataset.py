"""LibriSpeech download, extraction, and manifest construction."""

import logging
import re
import shutil
import tarfile
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import soundfile as sf

from .common import DATA, OUTPUTS, digest_file, read_json, write_json

LOGGER = logging.getLogger(__name__)
NAME = "dev-clean.tar.gz"
MD5 = "42e2234ba48799c1f50f24a7926300a1"
BYTES = 337_926_286
SOURCES = (
    "https://www.openslr.org/resources/12",
    "https://openslr.magicdatatech.com/resources/12",
    "https://openslr.trmal.net/resources/12",
    "https://openslr.elda.org/resources/12",
)
CORPUS = DATA / "LibriSpeech"
MANIFEST = DATA / "manifest.json"
SPEECH_ROOT = CORPUS / "dev-clean"
AUDIO_ID = re.compile(r"(\d+)-(\d+)-\d+")
SOURCE = {
    "name": "LibriSpeech dev-clean",
    "resource": "https://www.openslr.org/12/",
    "archive": f"{SOURCES[0]}/{NAME}",
    "checksum_source": f"{SOURCES[0]}/md5sum.txt",
    "official_mirror_checksum": f"{SOURCES[1]}/md5sum.txt",
    "license": "CC BY 4.0",
    "official_md5": MD5,
    "archive_bytes": BYTES,
}


def valid_archive(path):
    return path.is_file() and path.stat().st_size == BYTES and digest_file(path, "md5") == MD5


def download_archive():
    DATA.mkdir(parents=True, exist_ok=True)
    archive = DATA / NAME
    if valid_archive(archive):
        LOGGER.info("Reusing archive verified against the OpenSLR MD5.")
        return archive
    partial = archive.with_suffix(".gz.part")
    for base in SOURCES:
        LOGGER.info("Downloading %s/%s", base, NAME)
        try:
            request = urllib.request.Request(f"{base}/{NAME}", headers={"User-Agent": "voice-verification/1"})
            with urllib.request.urlopen(request, timeout=30) as response, partial.open("wb") as file:
                remaining = BYTES
                while chunk := response.read(min(1024 * 1024, remaining + 1)):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError("Archive exceeded the published size.")
                    file.write(chunk)
            if valid_archive(partial):
                partial.replace(archive)
                return archive
            LOGGER.warning("Archive size or MD5 mismatch for %s.", base)
        except (OSError, ValueError) as exc:
            LOGGER.warning("Download from %s failed: %s", base, exc)
        finally:
            partial.unlink(missing_ok=True)
    raise RuntimeError(f"OpenSLR download failed. Place a verified {NAME} in {DATA} and retry.")


def verified_inventory():
    marker = CORPUS / ".inventory.json"
    if not marker.is_file():
        return False
    try:
        inventory = read_json(marker)
        return inventory["md5"] == MD5 and all(
            (DATA / name).stat().st_size == size for name, size in inventory["files"].items()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def unpack_archive(archive):
    if verified_inventory():
        LOGGER.info("Reusing verified extraction inventory.")
        return
    LOGGER.info("Safely extracting dataset.")
    inventory = {}
    with TemporaryDirectory(dir=DATA) as temporary, tarfile.open(archive, "r:gz") as tar:
        destination = Path(temporary)
        for member in tar:
            path = PurePosixPath(member.name)
            if (
                not path.parts or path.parts[0] != "LibriSpeech"
                or any(part in {".", ".."} or ":" in part or "\\" in part for part in path.parts)
                or not (member.isfile() or member.isdir())
            ):
                raise ValueError(f"Unsafe archive entry: {member.name}")
            if member.isfile():
                inventory[path.as_posix()] = member.size
            tar.extract(member, destination, filter="data")
        extracted = destination / CORPUS.name
        write_json(extracted / ".inventory.json", {"md5": MD5, "files": inventory})
        if CORPUS.exists():
            # Place the prior extraction beside the replacement until the move succeeds.
            previous = destination / "previous"
            CORPUS.replace(previous)
            try:
                extracted.replace(CORPUS)
            except OSError:
                previous.replace(CORPUS)
                raise
        else:
            extracted.replace(CORPUS)


def inspect_corpus():
    records, excluded = [], []
    for file in sorted(SPEECH_ROOT.glob("*/*/*.flac")):
        path = file.relative_to(DATA).as_posix()
        name = AUDIO_ID.fullmatch(file.stem)
        try:
            if name is None or name.groups() != (file.parent.parent.name, file.parent.name):
                raise ValueError("Speaker or chapter does not match the directory.")
            info = sf.info(file)
            if info.samplerate <= 0 or info.frames <= 0:
                raise ValueError("Empty or invalid audio header.")
            records.append({
                "id": file.stem, "speaker": name[1], "chapter": name[2], "path": path,
                "seconds": info.duration, "sample_rate": info.samplerate,
                "channels": info.channels,
            })
        except (ValueError, OSError, RuntimeError) as exc:
            excluded.append({"path": path, "reason": str(exc)})
    if not records:
        raise RuntimeError("No readable LibriSpeech recordings found.")
    return records, excluded


def stats(records):
    durations = [record["seconds"] for record in records]
    return {
        "speakers": len({record["speaker"] for record in records}),
        "chapters": len({(record["speaker"], record["chapter"]) for record in records}),
        "recordings": len(records),
        "total_hours": sum(durations) / 3600,
        "min_seconds": min(durations),
        "max_seconds": max(durations),
        "mean_seconds": sum(durations) / len(durations),
        "sample_rates": dict(sorted(Counter(str(record["sample_rate"]) for record in records).items())),
        "channels": dict(sorted(Counter(str(record["channels"]) for record in records).items())),
    }


def prepare_dataset():
    archive = download_archive()
    unpack_archive(archive)
    records, excluded = inspect_corpus()
    summary = {
        "source": {**SOURCE, "archive_sha256": digest_file(archive)},
        "summary": stats(records),
        "header_exclusions": excluded,
    }
    write_json(MANIFEST, {**summary, "records": records})
    write_json(OUTPUTS / "dataset_summary.json", summary)
    LOGGER.info("Dataset inspection: %s", summary["summary"])
    return records
