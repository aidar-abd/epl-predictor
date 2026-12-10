from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
FOOTBALL_DATA_DIR = DATA_RAW / "football-data"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"

# The league is a setting, not built into the code (football-data division code).
LEAGUE = "E0"

FIRST_SEASON_START = 2010  # 2010-11
CURRENT_SEASON_START = 2026  # 2026-27

WARMUP_SEASONS = list(range(2010, 2015))  # 2010-11 .. 2014-15, Elo history only
TRAIN_SEASONS = list(range(2015, 2023))  # 2015-16 .. 2022-23
VALIDATION_SEASONS = [2021, 2022, 2023]  # walk-forward scored seasons
TEST_SEASONS = [2024, 2025]  # opened once, at the end
LIVE_SEASON = 2026

FOOTBALL_DATA_URL = "https://www.football-data.co.uk/mmz4281/{code}/{league}.csv"
FOOTBALL_DATA_NOTES_URL = "https://www.football-data.co.uk/notes.txt"


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def all_seasons() -> list[int]:
    return list(range(FIRST_SEASON_START, CURRENT_SEASON_START + 1))
