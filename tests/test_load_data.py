import csv
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import FOOTBALL_DATA_DIR, LEAGUE, season_code, season_label  # noqa: E402
from load_data import load_season, load_seasons  # noqa: E402

HEADER = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n"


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


@pytest.mark.skipif(not (FOOTBALL_DATA_DIR / f"{LEAGUE}_1516.csv").exists(), reason="raw data not downloaded")
def test_loader_matches_raw_csv_independently():
    """Recompute row counts and home-win counts straight from the raw CSV with the csv module."""
    for year in range(2015, 2023):
        path = FOOTBALL_DATA_DIR / f"{LEAGUE}_{season_code(year)}.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["HomeTeam"]]
        df = load_season(year)
        assert len(df) == len(rows)
        assert (df.FTR == "H").sum() == sum(r["FTR"] == "H" for r in rows)
