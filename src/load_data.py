"""Load football-data.co.uk season CSVs into one table.

Layer 0 version: reading and light cleaning only. Layer 1 adds the full
validation checks (row counts, duplicates, results vs goals).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FOOTBALL_DATA_DIR, LEAGUE, season_code, season_label  # noqa: E402


def load_season(start_year: int, league: str = LEAGUE, data_dir: Path = FOOTBALL_DATA_DIR) -> pd.DataFrame:
    path = data_dir / f"{league}_{season_code(start_year)}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python src/download_data.py")
    df = pd.read_csv(path, encoding="utf-8-sig")
    if df.empty:
        raise ValueError(f"{path} has no rows")
    # Some files end with blank rows (e.g. 2014-15).
    df = df.dropna(how="all")
    df = df[df["HomeTeam"].notna()].copy()
    # Dates are day-first, with 2-digit years in some seasons and 4-digit in others.
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df.insert(0, "Season", start_year)
    df.insert(1, "SeasonLabel", season_label(start_year))
    return df


def load_seasons(start_years, league: str = LEAGUE, data_dir: Path = FOOTBALL_DATA_DIR) -> pd.DataFrame:
    frames = [load_season(y, league, data_dir) for y in start_years]
    df = pd.concat(frames, ignore_index=True, sort=False)
    return df.sort_values(["Date", "HomeTeam"], kind="stable").reset_index(drop=True)
