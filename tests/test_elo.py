import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import FOOTBALL_DATA_DIR, LEAGUE, season_code  # noqa: E402
from elo import (  # noqa: E402
    compute_elo, elo_rule_probs, elo_update, expected_home_score, predict_elo_rule, start_new_season,
)
from evaluate import check_probs  # noqa: E402
from load_data import load_matches  # noqa: E402

RAW_AVAILABLE = (FOOTBALL_DATA_DIR / f"{LEAGUE}_1516.csv").exists()
K, H = 50, 75  # chosen settings (LOG #13)
E75 = 1 / (1 + 10 ** (-75 / 400))  # equal ratings, H = 75: 0.6063
WIN = K * (1 - E75)  # points moved by a home win between equal teams: 19.69


# ---------- known answers ----------

def test_expected_score_known_answers():
    assert expected_home_score(1500, 1500, 0) == pytest.approx(0.5)
    assert expected_home_score(1900, 1500, 0) == pytest.approx(10 / 11)  # 400 points = 10:1
    assert expected_home_score(1500, 1500, 75) == pytest.approx(0.6063, abs=1e-4)


def test_elo_update_worked_example():
    # Equal teams, H = 75: home expected 0.6063. Home win -> +50 * (1 - 0.6063) = +19.69.
    home, away = elo_update(1500, 1500, "H", K, H)
    assert home == pytest.approx(1519.69, abs=0.01) and away == pytest.approx(1480.31, abs=0.01)
    home, away = elo_update(1500, 1500, "D", K, H)  # draw: 50 * (0.5 - 0.6063) = -5.31
    assert home == pytest.approx(1494.69, abs=0.01)
    home, away = elo_update(1600, 1400, "A", 20, 0)  # upset moves more points
    assert 1600 - home == pytest.approx(20 * 1 / (1 + 10 ** (-0.5)), abs=1e-9)  # 15.19
    assert home + away == pytest.approx(3000)  # zero-sum


def test_new_season_promoted_inherit_relegated_average_then_pull_back():
    ratings = {"A": 1600.0, "B": 1500.0, "C": 1400.0}
    new = start_new_season(ratings, {"A", "B", "C"}, {"A", "B", "D"})
    assert new == pytest.approx({"A": 1566.667, "B": 1500.0, "D": 1433.333}, abs=1e-3)
    assert np.mean(list(new.values())) == pytest.approx(1500)


# ---------- toy seasons ----------

def toy(seasons):
    """seasons: {start_year: [(home, away, result), ...]} with one match per day."""
    rows = []
    for year, matches in seasons.items():
        for day, (h, a, r) in enumerate(matches):
            rows.append({"Season": year, "Date": pd.Timestamp(year, 8, 10) + pd.Timedelta(days=day),
                         "HomeTeam": h, "AwayTeam": a, "FTR": r})
    return pd.DataFrame(rows)


def test_compute_elo_uses_ratings_before_kickoff():
    df = toy({2015: [("A", "B", "H"), ("B", "A", "H")]})
    e = compute_elo(df, K, H, first_season=None)
    assert e.loc[0, ["EloHome", "EloAway"]].tolist() == [1500, 1500]  # first match: no history
    assert e.loc[1, "EloHome"] == pytest.approx(1500 - WIN)    # B after losing match 1: 1480.31
    assert e.loc[1, "EloDiff"] == pytest.approx((1500 - WIN) + 75 - (1500 + WIN))


def test_compute_elo_keeps_input_order_and_index():
    df = toy({2015: [("A", "B", "H"), ("B", "A", "D")]}).iloc[::-1]
    df.index = [10, 20]
    e = compute_elo(df, K, H, first_season=None)
    assert e.index.tolist() == [10, 20]
    assert e.loc[20, "EloHome"] == 1500  # match 1 by date, though listed second


def test_promotion_across_seasons():
    df = toy({2015: [("A", "B", "H"), ("C", "D", "H")], 2016: [("A", "E", "D"), ("B", "C", "D")]})
    e = compute_elo(df, K, H, first_season=None)
    # 2015: A and C win at home (1519.69); B and D lose away (1480.31).
    # 2016: D is relegated, E promoted. E inherits D's 1480.31, then everyone moves 1/3 to 1500.
    assert e.loc[2, "EloAway"] == pytest.approx(1500 - WIN * 2 / 3)  # E: 1486.88
    assert e.loc[2, "EloHome"] == pytest.approx(1500 + WIN * 2 / 3)  # A: 1513.12


# ---------- invariants on real data ----------

@pytest.mark.skipif(not RAW_AVAILABLE, reason="raw data not downloaded")
def test_season_start_ratings_average_1500():
    """A team's rating only changes when it plays, so its first pre-match rating of a season is
    its season-start rating. Zero-sum updates + inherited ratings keep the 20 teams at 1500."""
    df = load_matches(range(2010, 2024))
    e = df.join(compute_elo(df, K, H))
    long = pd.concat([e[["Season", "Date", "HomeTeam", "EloHome"]].set_axis(["Season", "Date", "Team", "Elo"], axis=1),
                      e[["Season", "Date", "AwayTeam", "EloAway"]].set_axis(["Season", "Date", "Team", "Elo"], axis=1)])
    first = long.sort_values("Date", kind="stable").groupby(["Season", "Team"]).head(1)
    means = first.groupby("Season").Elo.mean()
    assert means.to_numpy() == pytest.approx(np.full(len(means), 1500.0), abs=1e-9)
    assert (first.groupby("Season").size() == 20).all()


@pytest.mark.skipif(not RAW_AVAILABLE, reason="raw data not downloaded")
def test_elo_matches_independent_recomputation_from_raw_csv():
    """A separate, plain-Python Elo over the raw CSVs (csv module) gives the same ratings."""
    years = range(2010, 2016)
    ratings, last_teams, expected = {}, None, []
    for year in years:
        with (FOOTBALL_DATA_DIR / f"{LEAGUE}_{season_code(year)}.csv").open(encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["HomeTeam"]]
        for r in rows:
            d, m, y = r["Date"].split("/")
            r["_date"] = (int(y) + (2000 if len(y) == 2 else 0), int(m), int(d))
        rows.sort(key=lambda r: (r["_date"], r["HomeTeam"]))
        teams = {r["HomeTeam"] for r in rows}
        if last_teams is None:
            ratings = {t: 1500.0 for t in teams}
        else:
            down, up = last_teams - teams, teams - last_teams
            avg = sum(ratings[t] for t in down) / len(down)
            ratings = {t: (avg if t in up else ratings[t]) for t in teams}
            ratings = {t: r + (1500 - r) / 3 for t, r in ratings.items()}
        for r in rows:
            h, a = r["HomeTeam"], r["AwayTeam"]
            expected.append((year, h, a, ratings[h], ratings[a]))
            e_home = 1 / (1 + 10 ** ((ratings[a] - ratings[h] - H) / 400))
            s = {"H": 1, "D": 0.5, "A": 0}[r["FTR"]]
            ratings[h] += K * (s - e_home)
            ratings[a] -= K * (s - e_home)
        last_teams = teams
    df = load_matches(years)
    e = df.join(compute_elo(df, K, H))
    got = {(s, h, a): (x, y) for s, h, a, x, y in e[["Season", "HomeTeam", "AwayTeam", "EloHome", "EloAway"]].itertuples(index=False)}
    assert len(got) == len(expected)
    for s, h, a, x, y in expected:
        assert got[(s, h, a)] == pytest.approx((x, y), abs=1e-9)


@pytest.mark.skipif(not RAW_AVAILABLE, reason="raw data not downloaded")
def test_student_hand_check_man_city_v_leicester_2016():
    """Hand-checked by the student in Excel on 2026-12-10 (K = 50, H = 75).

    Man City 1-3 Leicester, 6 Feb 2016: E = 0.584394, change = -29.2197,
    new ratings Man City 1607.9405, Leicester 1682.1702 (= their pre-match
    ratings on 14 Feb 2016).
    """
    df = load_matches(range(2010, 2016))
    e = df.join(compute_elo(df, K, H))
    m = e[(e.Date == "2016-02-06") & (e.HomeTeam == "Man City") & (e.AwayTeam == "Leicester")].iloc[0]
    assert (m.EloHome, m.EloAway) == pytest.approx((1637.1602, 1652.9505), abs=1e-4)
    assert m.EloExpHome == pytest.approx(0.584394, abs=1e-6)
    assert elo_update(m.EloHome, m.EloAway, m.FTR, K, H) == pytest.approx((1607.9405, 1682.1702), abs=1e-4)
    nxt = e[e.Date == "2016-02-14"].set_index("HomeTeam")
    assert nxt.loc["Man City", "EloHome"] == pytest.approx(1607.9405, abs=1e-4)
    assert nxt.loc["Arsenal", "EloAway"] == pytest.approx(1682.1702, abs=1e-4)  # Leicester away


# ---------- no look-ahead ----------

def no_lookahead_violations(rate, df, cut):
    """Change every result from match `cut` on; ratings of earlier matches must not move."""
    changed = df.copy()
    changed.loc[changed.index[cut:], "FTR"] = changed.loc[changed.index[cut:], "FTR"].map({"H": "A", "D": "H", "A": "D"})
    a, b = rate(df).iloc[: cut + 1], rate(changed).iloc[: cut + 1]  # match `cut` itself must not move either
    return int((a[["EloHome", "EloAway"]] != b[["EloHome", "EloAway"]]).any(axis=1).sum())


@pytest.mark.skipif(not RAW_AVAILABLE, reason="raw data not downloaded")
def test_changing_future_results_does_not_change_earlier_ratings():
    df = load_matches(range(2014, 2017))
    cut = int(df.index[df.Season == 2015][100])
    assert no_lookahead_violations(lambda d: compute_elo(d, K, H, first_season=None), df, cut) == 0
    # Recomputing on the matches up to the cut alone gives the same ratings.
    full = compute_elo(df, K, H, first_season=None).iloc[:cut]
    alone = compute_elo(df.iloc[:cut], K, H, first_season=None)
    pd.testing.assert_frame_equal(full, alone)


@pytest.mark.skipif(not RAW_AVAILABLE, reason="raw data not downloaded")
def test_planted_leak_is_caught():
    """A leaky Elo that reports ratings *after* the match must fail the no-look-ahead check."""
    df = load_matches(range(2014, 2017))

    def leaky(d):
        e = compute_elo(d, K, H, first_season=None)
        post = e.copy()
        for i, m in zip(e.index, d.itertuples()):
            post.loc[i, "EloHome"], post.loc[i, "EloAway"] = elo_update(e.loc[i, "EloHome"], e.loc[i, "EloAway"], m.FTR, K, H)
        return post

    cut = int(df.index[df.Season == 2015][100])
    assert no_lookahead_violations(leaky, df, cut) > 0


# ---------- Elo rule ----------

def test_elo_rule_probabilities():
    p = elo_rule_probs([0.5, 0.9, 0.1], 0.25)
    check_probs(p)  # between 0 and 1, sum to 1
    assert p[0].tolist() == pytest.approx([0.375, 0.25, 0.375])
    assert p[1].tolist() == pytest.approx([0.675, 0.25, 0.075])
    train = pd.DataFrame({"FTR": list("HHDA")})
    assert predict_elo_rule(train, pd.DataFrame({"EloExpHome": [0.5]}))[0, 1] == pytest.approx(0.25)


# ---------- error handling ----------

def test_errors():
    df = toy({2015: [("A", "B", "H")]})
    with pytest.raises(ValueError, match="unknown result"):
        elo_update(1500, 1500, "W", K, H)
    with pytest.raises(ValueError, match="K must be positive"):
        compute_elo(df, 0, H, first_season=None)
    with pytest.raises(ValueError, match="no matches"):
        compute_elo(df.iloc[0:0], K, H, first_season=None)
    with pytest.raises(ValueError, match="consecutive"):
        compute_elo(toy({2015: [("A", "B", "H")], 2017: [("A", "B", "H")]}), K, H, first_season=None)
    with pytest.raises(ValueError, match="league size changed"):
        compute_elo(toy({2015: [("A", "B", "H")], 2016: [("A", "C", "H"), ("D", "E", "H")]}), K, H, first_season=None)
    with pytest.raises(ValueError, match="draw_rate"):
        elo_rule_probs([0.5], 1.0)
