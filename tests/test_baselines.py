import csv
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baselines import (  # noqa: E402
    bookmaker_probs, historical_shares, odds_to_probs, predict_always_home, predict_historical_shares,
)
from config import FOOTBALL_DATA_DIR, LEAGUE, season_code  # noqa: E402
from evaluate import log_loss, walk_forward  # noqa: E402
from load_data import load_matches  # noqa: E402

RAW_AVAILABLE = (FOOTBALL_DATA_DIR / f"{LEAGUE}_1516.csv").exists()


def test_historical_shares_known_answer():
    train = pd.DataFrame({"FTR": list("HHHHDDAAAA")})
    assert historical_shares(train).tolist() == pytest.approx([0.4, 0.2, 0.4])
    probs = predict_historical_shares(train, pd.DataFrame({"FTR": ["H"] * 3}))
    assert probs.shape == (3, 3) and probs.sum(axis=1) == pytest.approx([1, 1, 1])


def test_historical_shares_needs_training_matches():
    with pytest.raises(ValueError, match="no training matches"):
        historical_shares(pd.DataFrame({"FTR": []}))


def test_always_home():
    assert predict_always_home(None, pd.DataFrame({"x": [1, 2]})).tolist() == [[1, 0, 0], [1, 0, 0]]


def test_odds_to_probs_removes_margin():
    # Fair odds 2 / 4 / 4 are exactly 50 / 25 / 25. Shortening all three by 5% adds a margin
    # but the proportional method gives the same probabilities back.
    assert odds_to_probs([[2.0, 4.0, 4.0]])[0] == pytest.approx([0.5, 0.25, 0.25])
    assert odds_to_probs([[1.9, 3.8, 3.8]])[0] == pytest.approx([0.5, 0.25, 0.25])
    rng = np.random.default_rng(0)
    probs = odds_to_probs(rng.uniform(1.05, 15, (100, 3)))
    assert probs.sum(axis=1) == pytest.approx(np.ones(100))
    assert ((probs > 0) & (probs < 1)).all()


def test_odds_errors_and_missing_values():
    with pytest.raises(ValueError, match="greater than 1"):
        odds_to_probs([[1.0, 3.0, 4.0]])
    with pytest.raises(ValueError, match="shape"):
        odds_to_probs([[2.0, 3.0]])
    df = pd.DataFrame({"PSCH": [2.0, np.nan], "PSCD": [4.0, 3.0], "PSCA": [4.0, 3.0]})
    with pytest.warns(UserWarning, match="1 of 2 matches have no PSC odds"):
        probs = bookmaker_probs(df)
    assert probs[0] == pytest.approx([0.5, 0.25, 0.25]) and np.isnan(probs[1]).all()


def test_missing_odds_columns_are_skipped_with_warning():
    with pytest.warns(UserWarning, match="benchmark skipped"):
        assert bookmaker_probs(pd.DataFrame({"B365H": [2.0]})) is None


@pytest.mark.skipif(not RAW_AVAILABLE, reason="raw data not downloaded")
def test_baselines_match_raw_csv_independently():
    """Recompute the historical shares and the Pinnacle log loss for 2021-22 straight from the CSVs."""
    counts = {"H": 0, "D": 0, "A": 0}
    for year in range(2015, 2021):
        with (FOOTBALL_DATA_DIR / f"{LEAGUE}_{season_code(year)}.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["HomeTeam"]:
                    counts[r["FTR"]] += 1
    total = sum(counts.values())
    with (FOOTBALL_DATA_DIR / f"{LEAGUE}_{season_code(2021)}.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["HomeTeam"]]
    ll_shares, ll_book = 0.0, 0.0
    for r in rows:
        ll_shares -= math.log(counts[r["FTR"]] / total)
        inv = {k: 1 / float(r[f"PSC{k}"]) for k in "HDA"}
        ll_book -= math.log(inv[r["FTR"]] / sum(inv.values()))
    ll_shares, ll_book = ll_shares / len(rows), ll_book / len(rows)

    df = load_matches(range(2015, 2024))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no odds should be missing in these seasons
        shares, _ = walk_forward(df, predict_historical_shares)
        book, _ = walk_forward(df, lambda tr, sc: bookmaker_probs(sc))
    assert shares.loc[0, "log_loss"] == pytest.approx(ll_shares, rel=1e-12)
    assert book.loc[0, "log_loss"] == pytest.approx(ll_book, rel=1e-12)
    assert log_loss(bookmaker_probs(df[df.Season == 2021]), df[df.Season == 2021].FTR) == pytest.approx(ll_book)
