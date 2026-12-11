"""Project settings: paths, league, season splits and season naming.

Seasons are identified by their start year (2015 means 2015-16).
"""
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

ELO_K = 50  # chosen on walk-forward validation (LOG #13)
ELO_H = 75
WINDOW_CANDIDATES = [5, 10]  # rolling window, chosen by the LOG #8 rule

RANDOM_SEED = 2026  # fixed seed for every random step (bootstrap, models)
N_BOOTSTRAP = 2000  # resamples for bootstrap confidence intervals

FOOTBALL_DATA_URL = "https://www.football-data.co.uk/mmz4281/{code}/{league}.csv"
FOOTBALL_DATA_NOTES_URL = "https://www.football-data.co.uk/notes.txt"


def season_code(start_year: int) -> str:
    """Return the four-digit football-data code for a season.

    Args:
        start_year (int): Season start year, e.g. 2015 for 2015-16.

    Returns:
        str: Last two digits of both years, e.g. ``"1516"``.
    """
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year: int) -> str:
    """Return the readable label for a season.

    Args:
        start_year (int): Season start year, e.g. 2015 for 2015-16.

    Returns:
        str: Label such as ``"2015-16"``.
    """
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def all_seasons() -> list[int]:
    """Return every season the project downloads, oldest first.

    Args:
        None.

    Returns:
        list[int]: Start years from ``FIRST_SEASON_START`` to
        ``CURRENT_SEASON_START``, inclusive; includes the test seasons.
    """
    return list(range(FIRST_SEASON_START, CURRENT_SEASON_START + 1))
