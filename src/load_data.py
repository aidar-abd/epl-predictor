"""Load football-data.co.uk season CSVs into one validated match table.

Test seasons are refused unless explicitly allowed (Layer 4 only).
"""
import difflib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    CURRENT_SEASON_START,
    FOOTBALL_DATA_DIR,
    LEAGUE,
    TEST_SEASONS,
    season_code,
    season_label,
)

# Columns every match row must have, with no missing values.
REQUIRED_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
# Match statistics used (as averages over earlier matches) by the form features.
STATS_COLUMNS = ["HS", "AS", "HST", "AST"]


class DataValidationError(ValueError):
    """Raised when a season's matches fail a validation check."""


def _check_not_test(start_years, allow_test: bool) -> None:
    """Refuse test seasons unless they are explicitly allowed.

    Args:
        start_years (Iterable[int]): Season start years requested.
        allow_test (bool): True to permit seasons in ``TEST_SEASONS``.

    Returns:
        None.

    Raises:
        ValueError: A test season is requested and ``allow_test`` is
            False.
    """
    blocked = sorted(set(start_years) & set(TEST_SEASONS))
    if blocked and not allow_test:
        labels = ", ".join(season_label(y) for y in blocked)
        raise ValueError(
            f"Test season(s) {labels} requested. They are opened once, in Layer 4; "
            "pass allow_test=True only then."
        )


def load_season(start_year: int, league: str = LEAGUE, data_dir: Path = FOOTBALL_DATA_DIR,
                allow_test: bool = False) -> pd.DataFrame:
    """Read one season's CSV and lightly clean it.

    Drops blank rows and rows without a home team, and parses
    day-first dates with 2- or 4-digit years. Does not validate.

    Args:
        start_year (int): Season start year, e.g. 2015 for 2015-16.
        league (str): football-data division code, e.g. ``"E0"``.
        data_dir (pathlib.Path): Folder holding ``{league}_{code}.csv``.
        allow_test (bool): True to permit a test season.

    Returns:
        pandas.DataFrame: Matches in file order, all file columns kept,
        with ``Season`` (start year) and ``SeasonLabel`` added first.

    Raises:
        ValueError: Test season not allowed, or the file has no rows.
        FileNotFoundError: The season file is missing.
    """
    _check_not_test([start_year], allow_test)
    path = data_dir / f"{league}_{season_code(start_year)}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python src/download_data.py")
    df = pd.read_csv(path, encoding="utf-8-sig")
    if df.empty:
        raise ValueError(f"{path} has no rows")
    # Some files end with blank rows (e.g. 2014-15).
    df = df.dropna(how="all")
    df = df[df["HomeTeam"].notna()].copy()
    if df.empty:
        raise ValueError(f"{path} has no rows")
    # Dates are day-first, with 2-digit years in some seasons and 4-digit in others.
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df.insert(0, "Season", start_year)
    df.insert(1, "SeasonLabel", season_label(start_year))
    return df


def load_seasons(start_years, league: str = LEAGUE, data_dir: Path = FOOTBALL_DATA_DIR,
                 allow_test: bool = False) -> pd.DataFrame:
    """Read several seasons into one table, without validation.

    Args:
        start_years (Iterable[int]): Season start years to load.
        league (str): football-data division code, e.g. ``"E0"``.
        data_dir (pathlib.Path): Folder holding the season CSVs.
        allow_test (bool): True to permit test seasons.

    Returns:
        pandas.DataFrame: All matches, sorted by date then home team,
        with a fresh 0..n-1 index.

    Raises:
        ValueError: Test season not allowed, or a file has no rows.
        FileNotFoundError: A season file is missing.
    """
    start_years = list(start_years)
    _check_not_test(start_years, allow_test)
    frames = [load_season(y, league, data_dir, allow_test) for y in start_years]
    df = pd.concat(frames, ignore_index=True, sort=False)
    return df.sort_values(["Date", "HomeTeam"], kind="stable").reset_index(drop=True)


def validate_season(df: pd.DataFrame, finished: bool) -> dict:
    """Check one season's matches, stopping at the first failure.

    Checks columns, that there are matches, missing values, results
    vs goals, numeric whole non-negative counts, duplicate fixtures,
    self-play, one match per team per day, dates from 1 July to 31
    July of the next year, and match counts. The number of teams comes
    from the data. The date check is skipped when there is no
    ``Season`` column.

    Args:
        df (pandas.DataFrame): One season's matches, as from
            ``load_season``.
        finished (bool): True if the season is complete, so each team
            must host every other team exactly once.

    Returns:
        dict: ``season`` (int or None), ``matches`` (int), ``teams``
        (int), ``first_date`` and ``last_date`` (datetime.date).

    Raises:
        DataValidationError: A check fails; the message names the
            season and the problem.
    """
    season = int(df["Season"].iloc[0]) if "Season" in df and len(df) else None
    where = f"season {season_label(season)}" if season is not None else "season ?"

    def fail(msg):
        raise DataValidationError(f"{where}: {msg}")

    missing_cols = [c for c in REQUIRED_COLUMNS + STATS_COLUMNS if c not in df.columns]
    if missing_cols:
        fail(f"missing columns {missing_cols}")
    if df.empty:
        fail("no matches")
    nulls = df[REQUIRED_COLUMNS + STATS_COLUMNS].isna().sum()
    if nulls.any():
        fail(f"missing values: {nulls[nulls > 0].to_dict()}")

    if not df["FTR"].isin(["H", "D", "A"]).all():
        fail(f"unknown FTR values {sorted(set(df['FTR']) - {'H', 'D', 'A'})}")
    for col in ["FTHG", "FTAG"] + STATS_COLUMNS:
        vals = df[col]
        if not pd.api.types.is_numeric_dtype(vals):
            fail(f"{col} is not numeric")
        if (vals < 0).any() or (vals != vals.round()).any():
            fail(f"{col} has negative or non-whole values")
    expected_ftr = pd.Series("D", index=df.index)
    expected_ftr[df["FTHG"] > df["FTAG"]] = "H"
    expected_ftr[df["FTHG"] < df["FTAG"]] = "A"
    bad = df[df["FTR"] != expected_ftr]
    if len(bad):
        fail(f"{len(bad)} rows where FTR disagrees with the goals, e.g. "
             f"{bad.iloc[0][['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']].to_dict()}")

    if (df["HomeTeam"] == df["AwayTeam"]).any():
        fail("a team plays itself")
    dups = df.duplicated(["HomeTeam", "AwayTeam"], keep=False)
    if dups.any():
        fail(f"duplicate fixtures: {df.loc[dups, ['HomeTeam', 'AwayTeam']].drop_duplicates().values.tolist()}")
    # A team plays at most one match per day.
    appearances = pd.concat([df[["Date", "HomeTeam"]].set_axis(["Date", "Team"], axis=1),
                             df[["Date", "AwayTeam"]].set_axis(["Date", "Team"], axis=1)])
    if appearances.duplicated().any():
        fail(f"team playing twice on one day: {appearances[appearances.duplicated()].values.tolist()[:3]}")

    if season is not None:
        lo, hi = pd.Timestamp(season, 7, 1), pd.Timestamp(season + 1, 7, 31)
        if (df["Date"] < lo).any() or (df["Date"] > hi).any():
            fail(f"dates outside {lo.date()} .. {hi.date()}")

    teams = sorted(set(df["HomeTeam"]) | set(df["AwayTeam"]))
    n = len(teams)
    home_counts = df["HomeTeam"].value_counts()
    away_counts = df["AwayTeam"].value_counts()
    if finished:
        if len(df) != n * (n - 1):
            fail(f"{len(df)} matches, expected {n * (n - 1)} for {n} teams")
        if not ((home_counts == n - 1).all() and (away_counts == n - 1).all()):
            fail("not every team has the same number of home and away matches")
    else:
        if len(df) > n * (n - 1):
            fail(f"{len(df)} matches, more than the {n * (n - 1)} possible for {n} teams")
        if (home_counts > n - 1).any() or (away_counts > n - 1).any():
            fail("a team has more home or away matches than possible")

    return {"season": season, "matches": len(df), "teams": n,
            "first_date": df["Date"].min().date(), "last_date": df["Date"].max().date()}


def similar_team_names(names, threshold: float = 0.8) -> list[tuple[str, str, float]]:
    """Find pairs of team names that may be spellings of one club.

    A pair is flagged if its similarity reaches ``threshold`` or one
    name contains the other, ignoring case.

    Args:
        names (Iterable[str]): Team names; duplicates are ignored.
        threshold (float): Minimum ``difflib`` similarity, 0 to 1.

    Returns:
        list[tuple[str, str, float]]: Name pairs in alphabetical order,
        each with its similarity rounded to 2 decimals.
    """
    names = sorted(set(names))
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ratio = difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()
            if ratio >= threshold or a.lower() in b.lower() or b.lower() in a.lower():
                pairs.append((a, b, round(ratio, 2)))
    return pairs


def load_matches(start_years, league: str = LEAGUE, data_dir: Path = FOOTBALL_DATA_DIR,
                 allow_test: bool = False, current_season: int = CURRENT_SEASON_START) -> pd.DataFrame:
    """Load several seasons and validate each one and the team names.

    Args:
        start_years (Iterable[int]): Season start years to load.
        league (str): football-data division code, e.g. ``"E0"``.
        data_dir (pathlib.Path): Folder holding the season CSVs.
        allow_test (bool): True to permit test seasons.
        current_season (int): Start year of the season in progress;
            this season and later ones are checked as unfinished.

    Returns:
        pandas.DataFrame: All matches, as from ``load_seasons``.

    Raises:
        DataValidationError: A season fails a check, or two team names
            look like spellings of one club.
        ValueError: Test season not allowed, or a file has no rows.
        FileNotFoundError: A season file is missing.
    """
    df = load_seasons(start_years, league, data_dir, allow_test)
    for year, season_df in df.groupby("Season"):
        validate_season(season_df, finished=year < current_season)
    look_alikes = similar_team_names(set(df["HomeTeam"]) | set(df["AwayTeam"]))
    if look_alikes:
        raise DataValidationError(f"team names that may be the same club: {look_alikes}")
    return df


def season_summary(df: pd.DataFrame, current_season: int = CURRENT_SEASON_START) -> pd.DataFrame:
    """Summarize each season by validating it.

    Args:
        df (pandas.DataFrame): Matches from one or more seasons.
        current_season (int): Start year of the season in progress;
            this season and later ones are checked as unfinished.

    Returns:
        pandas.DataFrame: One row per season with ``season``,
        ``matches``, ``teams``, ``first_date`` and ``last_date``.

    Raises:
        DataValidationError: A season fails a check.
    """
    return pd.DataFrame([validate_season(g, finished=y < current_season) for y, g in df.groupby("Season")])
