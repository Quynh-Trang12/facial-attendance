"""Screen the authorized 100-image pilot and compare voting rules."""
import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from threading import Event
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from emotion_cleaning_pilot import sha, source_file

MODELS = {"openai": "gpt-4.1-mini-2025-04-14", "gemini": "gemini-3.1-flash-lite"}
KEYS = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}
PROMPT = """Judge this low-resolution training image for facial-expression recognition.
Flag a non-human face, cartoon/stylized image, text/icon/blank, severe crop,
extreme side profile, substantial occlusion, multiple faces, or facial details
so indistinct that the expression cannot be assessed. Keep ordinary tight crops,
slight turns, and blurry photos with readable facial details. Low resolution
and ambiguous expression alone are acceptable. If borderline, return unsure.
Return only JSON with verdict (usable, flagged, or unsure) and a short reason.
Judge visible image quality only."""


def screen(provider, data):
    model = MODELS[provider]
    image = base64.b64encode(data).decode()
    key = os.environ[KEYS[provider]]
    if provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {key}"}
        body = {"model": model, "temperature": 0, "response_format": {"type": "json_object"},
                "max_completion_tokens": 150, "messages": [{"role": "user", "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}}
                ]}]}
    else:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": key}
        body = {"contents": [{"parts": [{"text": PROMPT},
                                         {"inlineData": {"mimeType": "image/jpeg", "data": image}}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0,
                                     "maxOutputTokens": 512}}
    request = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    with urlopen(request, timeout=30) as response:
        raw = json.load(response)
    if provider == "openai":
        answer = raw["choices"][0]["message"]["content"]
    else:
        answer = raw["candidates"][0]["content"]["parts"][0]["text"]
    result = json.loads(answer)
    if result["verdict"] not in ("usable", "flagged", "unsure") or not isinstance(result["reason"], str):
        raise ValueError("Invalid verdict")
    return {"model": model, "prompt_sha256": sha(PROMPT.encode()),
            "verdict": result["verdict"], "reason": result["reason"], "response": raw}


def compare(rows, results):
    groups = defaultdict(lambda: dict(paired=0, unresolved=0, either_catches=0, either_loses=0,
                                      both_catches=0, both_loses=0))
    for row in rows:
        group = groups[row["sample_group"]]
        vendors = results.get(row["pilot_id"], {})
        if set(vendors) != set(MODELS) or any(v["verdict"] == "unsure" for v in vendors.values()):
            group["unresolved"] += 1
            continue
        group["paired"] += 1
        flags = sum(v["verdict"] == "flagged" for v in vendors.values())
        outcome = "catches" if row["decision"] == "Exclude" else "loses"
        if flags:
            group[f"either_{outcome}"] += 1
        if flags == 2:
            group[f"both_{outcome}"] += 1
    return groups


def report(rows, results):
    by_provider = {}
    for provider in MODELS:
        counts = defaultdict(lambda: defaultdict(int))
        for row in rows:
            entry = results.get(row["pilot_id"], {}).get(provider)
            verdict = entry["verdict"] if entry else "pending"
            counts[row["sample_group"]][f"{row['decision']} / {verdict}"] += 1
        by_provider[provider] = counts
    return {"provider_verdicts": by_provider, "voting_rules": compare(rows, results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--provider", choices=MODELS)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--limit", type=int, choices=range(1, 101), default=1)
    args = parser.parse_args()
    session = args.session.resolve()
    with closing(sqlite3.connect(session.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        root = Path(db.execute("SELECT root FROM session").fetchone()[0])
        rows = db.execute("SELECT * FROM current_review ORDER BY pilot_id").fetchall()
    if len(rows) != 100 or any(r["decision"] not in ("Keep", "Exclude") for r in rows):
        parser.error("Expected the completed 100-image pilot.")
    out = session.with_name("api-screening.jsonl")
    results = defaultdict(dict)
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            results[entry["pilot_id"]][entry["provider"]] = entry
    if args.report_only:
        print(json.dumps(report(rows, results), indent=2))
        return
    providers = (args.provider,) if args.provider else tuple(MODELS)
    missing = [KEYS[provider] for provider in providers if not os.environ.get(KEYS[provider])]
    if missing:
        parser.error(f"Missing environment variable(s): {', '.join(missing)}")
    paused = {provider: Event() for provider in providers}

    def pending_requests():
        for row in rows[:args.limit]:
            for provider in providers:
                if provider not in results[row["pilot_id"]]:
                    yield row, provider

    def run(item):
        row, provider = item
        if paused[provider].is_set():
            return row, provider, None
        data = source_file(root, row["path"]).read_bytes()
        if sha(data) != row["file_sha256"]:
            raise ValueError(f"Hash mismatch for {row['pilot_id']}")
        for attempt in range(2):
            try:
                return row, provider, screen(provider, data)
            except HTTPError as exc:
                try:
                    error = json.load(exc)["error"]
                    code = error.get("code") or error.get("status")
                except (ValueError, KeyError, TypeError):
                    code = None
                print(f"{row['pilot_id']} {provider}: HTTP {exc.code}, {code}", flush=True)
                if exc.code in (401, 403, 429):
                    paused[provider].set()
                if attempt == 0 and exc.code in (500, 502, 503, 504):
                    sleep(2)
                    continue
                break
            except (URLError, KeyError, TypeError, ValueError, IndexError, TimeoutError) as exc:
                print(f"{row['pilot_id']} {provider}: {type(exc).__name__}", flush=True)
                if not isinstance(exc, (TimeoutError, URLError)):
                    break
        return row, provider, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        for row, provider, result in pool.map(run, list(pending_requests())):
            if result is None:
                continue
            entry = {"pilot_id": row["pilot_id"], "file_sha256": row["file_sha256"],
                     "provider": provider, **result}
            with out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")
            results[row["pilot_id"]][provider] = entry
            print(f"{row['pilot_id']} {provider}: {result['verdict']}", flush=True)
    print(json.dumps(report(rows, results), indent=2))


if __name__ == "__main__":
    main()
