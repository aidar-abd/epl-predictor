"""Download football-data.co.uk season CSVs into data/raw/football-data/.

Completed seasons are downloaded once and never overwritten (raw data is never
edited). The current season is still being played, so it is re-downloaded on
each run. Every download is recorded in manifest.csv with its date and hash.

Usage:  python src/download_data.py [--league E0]
"""
import argparse
import csv
import hashlib
import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    CURRENT_SEASON_START,
    FOOTBALL_DATA_DIR,
    FOOTBALL_DATA_NOTES_URL,
    FOOTBALL_DATA_URL,
    LEAGUE,
    all_seasons,
    season_code,
)

MANIFEST_FIELDS = ["file", "url", "downloaded_at_utc", "sha256", "data_rows"]


def fetch(url: str) -> bytes:
    response = requests.get(url, timeout=30, headers={"User-Agent": "epl-predictor (course project)"})
    response.raise_for_status()
    if not response.content.strip():
        raise ValueError(f"Empty response from {url}")
    return response.content


def count_data_rows(content: bytes) -> int:
    text = content.decode("utf-8-sig", errors="replace")
    rows = [r for r in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in r)]
    return max(len(rows) - 1, 0)


def append_manifest(manifest: Path, row: dict) -> None:
    new = not manifest.exists()
    with manifest.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def download(league: str = LEAGUE, out_dir: Path = FOOTBALL_DATA_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.csv"
    jobs = [(FOOTBALL_DATA_NOTES_URL, out_dir / "notes.txt", False)]
    for start in all_seasons():
        code = season_code(start)
        url = FOOTBALL_DATA_URL.format(code=code, league=league)
        jobs.append((url, out_dir / f"{league}_{code}.csv", start == CURRENT_SEASON_START))

    for url, path, refresh in jobs:
        if path.exists() and not refresh:
            print(f"skip   {path.name} (already downloaded)")
            continue
        content = fetch(url)
        path.write_bytes(content)
        rows = count_data_rows(content) if path.suffix == ".csv" else ""
        append_manifest(manifest, {
            "file": path.name,
            "url": url,
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(content).hexdigest(),
            "data_rows": rows,
        })
        print(f"saved  {path.name} ({rows} rows)" if rows != "" else f"saved  {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--league", default=LEAGUE)
    args = parser.parse_args()
    download(args.league)
