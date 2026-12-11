import csv
import itertools
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import (  # noqa: E402
    CURRENT_SEASON_START, FOOTBALL_DATA_DIR, LEAGUE, TEST_SEASONS, season_code, season_label,
)
from load_data import (  # noqa: E402
    DataValidationError, load_matches, load_season, load_seasons, similar_team_names, validate_season,
)

HEADER = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n"
RAW_AVAILABLE = (FOOTBALL_DATA_DIR / f"{LEAGUE}_1516.csv").exists()
# Every non-test season available for checks (test seasons stay closed until Layer 4).
OPEN_SEASONS = [y for y in range(2010, CURRENT_SEASON_START + 1) if y not in TEST_SEASONS]


def toy_season(teams=("A", "B", "C"), season=2015):
    """A complete double round robin: every team hosts every other team once, one match per day."""
    rows = []
    for day, (home, away) in enumerate(itertools.permutations(teams, 2)):
        rows.append({"Season": season, "Date": pd.Timestamp(season, 8, 10) + pd.Timedelta(days=day),
                     "HomeTeam": home, "AwayTeam": away, "FTHG": 1, "FTAG": 0, "FTR": "H",
                     "HS": 10, "AS": 8, "HST": 4, "AST": 3})
    return pd.DataFrame(rows)


# ---------- loading ----------

def test_season_code_and_label():
    assert season_code(2015) == "1516"
    assert season_code(2009) == "0910"
    assert season_code(1999) == "9900"
    assert season_label(2026) == "2026-27"


def test_mixed_date_formats_and_blank_rows(tmp_path):
    (tmp_path / "E0_1415.csv").write_text(
        HEADER + "E0,16/08/14,Arsenal,Crystal Palace,2,1,H\n,,,,,,\n", encoding="utf-8")
    (tmp_path / "E0_1516.csv").write_text(
        HEADER + "E0,08/08/2015,Bournemouth,Aston Villa,0,1,A\n", encoding="utf-8")
    df = load_seasons([2014, 2015], data_dir=tmp_path)
    assert len(df) == 2  # blank row dropped
    assert df.Date.tolist() == [pd.Timestamp("2014-08-16"), pd.Timestamp("2015-08-08")]  # day-first
    assert df.Season.tolist() == [2014, 2015]


def test_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        load_season(2015, data_dir=tmp_path)


def test_empty_file_gives_clear_error(tmp_path):
    (tmp_path / "E0_1516.csv").write_text(HEADER, encoding="utf-8")
    with pytest.raises(ValueError, match="no rows"):
        load_season(2015, data_dir=tmp_path)


def test_only_blank_rows_gives_clear_error(tmp_path):
    (tmp_path / "E0_1516.csv").write_text(HEADER + ",,,,,,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no rows"):
        load_season(2015, data_dir=tmp_path)


@pytest.mark.parametrize("year", TEST_SEASONS)
def test_test_seasons_are_refused(year, tmp_path):
    # Refused before any file is read: tmp_path is empty, yet the error is about the test set.
    with pytest.raises(ValueError, match="Layer 4"):
        load_season(year, data_dir=tmp_path)
    with pytest.raises(ValueError, match="Layer 4"):
        load_seasons([2023, year], data_dir=tmp_path)


# ---------- validation: known answers and planted errors ----------

def test_clean_toy_season_passes():
    summary = validate_season(toy_season(), finished=True)
    assert summary["matches"] == 6 and summary["teams"] == 3  # 3 * 2


def test_team_count_comes_from_data():
    summary = validate_season(toy_season(teams=("A", "B", "C", "D")), finished=True)
    assert summary["matches"] == 12 and summary["teams"] == 4


def test_unfinished_season_may_have_fewer_matches():
    df = toy_season().iloc[:4]
    assert validate_season(df, finished=False)["matches"] == 4
    with pytest.raises(DataValidationError, match="expected 6"):
        validate_season(df, finished=True)


@pytest.mark.parametrize("break_it, message", [
    (lambda d: d.assign(FTR=["D"] + ["H"] * 5), "FTR disagrees"),
    (lambda d: d.assign(FTR=["X"] + ["H"] * 5), "unknown FTR"),
    (lambda d: d.assign(FTHG=[-1] + [1] * 5), "negative or non-whole"),
    (lambda d: d.assign(HS=["x"] + [10] * 5), "HS is not numeric"),
    (lambda d: d.iloc[0:0], "no matches"),
    (lambda d: d.assign(HS=[None] + [10] * 5), "missing values"),
    (lambda d: d.drop(columns="HST"), "missing columns"),
    (lambda d: pd.concat([d, d.iloc[[0]].assign(Date=pd.Timestamp(2016, 1, 1))]), "duplicate fixtures"),
    (lambda d: d.assign(AwayTeam=["A"] + d.AwayTeam.tolist()[1:]), "plays itself"),
    (lambda d: d.assign(Date=pd.Timestamp(2015, 8, 10)), "twice on one day"),
    (lambda d: d.assign(Date=[pd.Timestamp(2017, 1, 1)] + d.Date.tolist()[1:]), "dates outside"),
])
def test_planted_errors_are_caught(break_it, message):
    with pytest.raises(DataValidationError, match=message):
        validate_season(break_it(toy_season()), finished=True)


def test_similar_team_names():
    found = {(a, b) for a, b, _ in similar_team_names(["Man United", "Man Utd", "Man City", "Arsenal"])}
    assert ("Man United", "Man Utd") in found
    assert ("Man City", "Man United") not in found  # different clubs, not flagged
    assert similar_team_names(["Nott'm Forest", "Nottingham Forest"])  # spelled out vs short


def test_load_matches_rejects_name_variants(tmp_path):
    for year, (home, away) in {2015: ("Man United", "Arsenal"), 2016: ("Man Utd", "Arsenal")}.items():
        (tmp_path / f"E0_{season_code(year)}.csv").write_text(
            "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HST,AST\n"
            f"E0,10/08/{year},{home},{away},1,0,H,10,8,4,3\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="same club"):
        load_matches([2015, 2016], data_dir=tmp_path, current_season=2015)  # both treated as unfinished


# ---------- real data ----------

@pytest.mark.skipif(not RAW_AVAILABLE, reason="raw data not downloaded")
def test_all_open_seasons_pass_validation():
    df = load_matches(OPEN_SEASONS)
    assert set(df.Season) == set(OPEN_SEASONS)
    assert not set(df.Season) & set(TEST_SEASONS)


@pytest.mark.skipif(not RAW_AVAILABLE, reason="raw data not downloaded")
def test_loader_matches_raw_csv_independently():
    """Recount rows, teams, home wins and FTR-vs-goals straight from the raw CSV with the csv module."""
    df = load_seasons(OPEN_SEASONS)
    for year in OPEN_SEASONS:
        path = FOOTBALL_DATA_DIR / f"{LEAGUE}_{season_code(year)}.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["HomeTeam"]]
        season = df[df.Season == year]
        teams = {r["HomeTeam"] for r in rows} | {r["AwayTeam"] for r in rows}
        assert len(season) == len(rows)
        assert set(season.HomeTeam) | set(season.AwayTeam) == teams
        assert (season.FTR == "H").sum() == sum(r["FTR"] == "H" for r in rows)
        for r in rows:
            h, a = int(r["FTHG"]), int(r["FTAG"])
            assert r["FTR"] == ("H" if h > a else "A" if h < a else "D")
        if year < CURRENT_SEASON_START:
            assert len(rows) == len(teams) * (len(teams) - 1)
