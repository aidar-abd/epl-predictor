import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import FOOTBALL_DATA_DIR, LEAGUE, season_code  # noqa: E402
from features import (  # noqa: E402
    EARLY_COLUMNS, FORM_COLUMNS, build_features, early_season_features, padded_form,
    promoted_fallback, team_match_table,
)
from load_data import load_matches  # noqa: E402

RAW_AVAILABLE = (FOOTBALL_DATA_DIR / f"{LEAGUE}_1516.csv").exists()


def toy(seasons, start_day=None):
    """seasons: {year: [(home, away, home_goals, away_goals, day_offset), ...]}; shots = goals * 5 + 3."""
    rows = []
    for year, matches in seasons.items():
        for i, (h, a, hg, ag, day) in enumerate(matches):
            rows.append({"Season": year, "Date": pd.Timestamp(year, 8, 10) + pd.Timedelta(days=day),
                         "HomeTeam": h, "AwayTeam": a, "FTHG": hg, "FTAG": ag,
                         "FTR": "H" if hg > ag else "A" if hg < ag else "D",
                         "HS": hg * 5 + 3, "AS": ag * 5 + 3, "HST": hg + 1, "AST": ag + 1})
    return pd.DataFrame(rows)


# ---------- known answers ----------

def test_padded_form_worked_example():
    # Plan example (LOG #10): N = 5, fallback 1.0, two wins -> (3 + 3 + 3 * 1.0) / 5 = 1.8.
    assert padded_form([3, 3], 5, 1.0) == pytest.approx(1.8)
    assert padded_form([], 5, 1.0) == pytest.approx(1.0)
    assert padded_form([0, 1, 3, 3, 1, 0], 5, 9.9) == pytest.approx((1 + 3 + 3 + 1 + 0) / 5)  # last 5 only


def test_form_uses_only_earlier_matches_across_seasons():
    # A and B play each other repeatedly; 2016 keeps both teams, so form carries over.
    s15 = [("A", "B", 2, 0, 0), ("B", "A", 1, 1, 7), ("A", "B", 0, 1, 14)]
    s16 = [("A", "B", 3, 0, 0), ("B", "A", 0, 0, 7)]
    df = toy({2015: s15, 2016: s16})
    f = build_features(df, n=3, first_season=None)
    # Before match 4 (2016, A home): A's last 3 = W(3, +2), D(1, 0), L(0, -1).
    assert f.loc[3, "HomePts"] == pytest.approx(4 / 3)
    assert f.loc[3, "HomeGD"] == pytest.approx(1 / 3)
    assert f.loc[3, "HomeSF"] == pytest.approx((13 + 8 + 3) / 3)  # shots = goals * 5 + 3
    assert f.loc[3, "HomeSTA"] == pytest.approx((1 + 2 + 2) / 3)
    assert f.loc[3, "AwayPts"] == pytest.approx((0 + 1 + 3) / 3)  # B: L, D, W
    # Before match 5: A's last 3 now drop the first match.
    assert f.loc[4, "AwayPts"] == pytest.approx((1 + 0 + 3) / 3)


def test_rest_days_and_season_progress():
    df = toy({2015: [("A", "B", 1, 0, 0), ("B", "A", 1, 0, 3), ("A", "B", 1, 0, 40)],
              2016: [("A", "B", 1, 0, 0)]})
    f = build_features(df, n=1, first_season=None)
    assert f.HomeRest.tolist() == [14, 3, 14, 14]  # opener, 3 days, 37 days capped, new-season opener
    # 2 teams -> 2 matches per team per season (computed from the data): progress 1/2, 2/2, 3/2.
    assert f.SeasonProgress.tolist() == pytest.approx([0.5, 1.0, 1.5, 0.5])


def test_promoted_team_padding_uses_earlier_seasons_only():
    # 2015: A, B. 2016: B relegated... (A stays, C promoted). 2017: C stays, A relegated, D promoted.
    df = toy({
        2015: [("A", "B", 1, 0, 0)],
        2016: [("A", "C", 0, 2, 0), ("C", "A", 1, 1, 7)],   # C (promoted): W 3 pts, then D 1 pt
        2017: [("D", "C", 0, 0, 0), ("C", "D", 2, 0, 7)],
    })
    long = team_match_table(df)
    assert long[long.Promoted].groupby("Season").Team.agg(set).to_dict() == {2016: {"C"}, 2017: {"D"}}
    fb = promoted_fallback(long, n=2)
    assert np.isnan(fb.loc[2016, "Pts"])            # no promoted team before 2016
    assert fb.loc[2017, "Pts"] == pytest.approx(2.0)  # C's first 2 matches: 3 and 1 points
    f = build_features(df, n=2, first_season=None)
    assert f.loc[3, "HomePts"] == pytest.approx(2.0)                   # D, 0 own matches: all fallback
    assert f.loc[4, "AwayPts"] == pytest.approx((1 + 2.0) / 2)         # D after a 0-0: (1 + 1 * 2.0) / 2
    assert f.loc[3, "AwayPts"] == pytest.approx((3 + 1) / 2)           # C is established in 2017: own form
    assert f.loc[3, "HomePromoted"] == 1 and f.loc[3, "AwayPromoted"] == 0


def test_returning_team_ignores_old_spell():
    # B plays 2015, is absent 2016, returns 2017: its 2015 matches must not be used.
    df = toy({2015: [("A", "B", 0, 5, 0)], 2016: [("A", "C", 1, 0, 0)], 2017: [("A", "B", 1, 0, 0)]})
    long = team_match_table(df)
    assert bool(long[(long.Team == "B") & (long.Season == 2017)].Promoted.iloc[0])
    f = build_features(df, n=1, first_season=None)
    fallback_2017 = promoted_fallback(long, 1).loc[2017, "Pts"]  # C's first match in 2016: 0 points
    assert f.loc[2, "AwayPts"] == pytest.approx(fallback_2017) == 0


# ---------- error handling ----------

def test_errors():
    df = toy({2015: [("A", "B", 1, 0, 0)]})
    with pytest.raises(ValueError, match="at least 1"):
        build_features(df, 0, first_season=None)
    with pytest.raises(ValueError, match="missing columns"):
        build_features(df.drop(columns="HST"), 5, first_season=None)
    with pytest.raises(ValueError, match="unique"):
        build_features(pd.concat([df, df]), 5, first_season=None)


# ---------- real data ----------

@pytest.fixture(scope="module")
def real():
    if not RAW_AVAILABLE:
        pytest.skip("raw data not downloaded")
    return load_matches(range(2010, 2024))


@pytest.mark.parametrize("n", [5, 10])
def test_no_missing_values_from_training_seasons_on(real, n):
    f = build_features(real, n)
    assert not f[real.Season >= 2015].isna().any().any()
    assert set(f[real.Season >= 2015].HomePromoted.groupby(real.Season).sum()) <= {57, 3 * 19}  # 3 teams x 19 home games


def read_raw(years):
    """Raw rows from the CSVs with the csv module, sorted by date then home team."""
    rows = []
    for year in years:
        with (FOOTBALL_DATA_DIR / f"{LEAGUE}_{season_code(year)}.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["HomeTeam"]:
                    d, m, y = r["Date"].split("/")
                    r["_date"] = (int(y) + (2000 if len(y) == 2 else 0), int(m), int(d))
                    r["_season"] = year
                    rows.append(r)
    return sorted(rows, key=lambda r: (r["_date"], r["HomeTeam"]))


def team_rows(rows, team):
    """(season, points, goal diff, shots for, shots against, sot for, sot against) per match of `team`."""
    out = []
    for r in rows:
        if team not in (r["HomeTeam"], r["AwayTeam"]):
            continue
        home = r["HomeTeam"] == team
        hg, ag = int(r["FTHG"]), int(r["FTAG"])
        gf, ga = (hg, ag) if home else (ag, hg)
        s = (int(r["HS"]), int(r["AS"]), int(r["HST"]), int(r["AST"]))
        sf, sa, stf, sta = (s[0], s[1], s[2], s[3]) if home else (s[1], s[0], s[3], s[2])
        out.append((r["_season"], 3 if gf > ga else 1 if gf == ga else 0, gf - ga, sf, sa, stf, sta))
    return out


def test_established_team_form_matches_raw_csv(real):
    """Arsenal before their 10th match of 2016-17, N = 5, recomputed from the CSV."""
    rows = read_raw(range(2015, 2017))
    arsenal = [m for m in team_rows(rows, "Arsenal")]
    idx = [i for i, m in enumerate(arsenal) if m[0] == 2016][9]
    expected = np.mean([m[1:] for m in arsenal[idx - 5:idx]], axis=0)
    match = [r for r in rows if r["_season"] == 2016 and "Arsenal" in (r["HomeTeam"], r["AwayTeam"])][9]
    side = "Home" if match["HomeTeam"] == "Arsenal" else "Away"
    f = build_features(real, 5)
    i = real.index[(real.Season == 2016) & (real.HomeTeam == match["HomeTeam"]) & (real.AwayTeam == match["AwayTeam"])][0]
    got = [f.loc[i, f"{side}{s}"] for s in ["Pts", "GD", "SF", "SA", "STF", "STA"]]
    assert got == pytest.approx(expected.tolist())


def test_promoted_team_padding_matches_raw_csv(real):
    """Burnley (promoted 2016-17) before its 3rd match, N = 5: fallback recomputed from the CSVs of
    2011-12 .. 2015-16 promoted teams' first 5 matches, then padded with Burnley's 2 own matches."""
    rows = read_raw(range(2010, 2017))
    teams = {}
    for r in rows:
        teams.setdefault(r["_season"], set()).update([r["HomeTeam"], r["AwayTeam"]])
    pooled = []
    for s in range(2011, 2016):
        for t in teams[s] - teams[s - 1]:
            pooled += [m[1:] for m in team_rows(rows, t) if m[0] == s][:5]
    assert len(pooled) == 5 * 3 * 5  # 5 seasons x 3 promoted teams x 5 matches
    fallback = np.mean(pooled, axis=0)
    burnley = [m[1:] for m in team_rows(rows, "Burnley") if m[0] == 2016]
    expected = (np.sum(burnley[:2], axis=0) + 3 * fallback) / 5
    match = [r for r in rows if r["_season"] == 2016 and "Burnley" in (r["HomeTeam"], r["AwayTeam"])][2]
    side = "Home" if match["HomeTeam"] == "Burnley" else "Away"
    f = build_features(real, 5)
    i = real.index[(real.Season == 2016) & (real.HomeTeam == match["HomeTeam"]) & (real.AwayTeam == match["AwayTeam"])][0]
    got = [f.loc[i, f"{side}{s}"] for s in ["Pts", "GD", "SF", "SA", "STF", "STA"]]
    assert got == pytest.approx(expected.tolist())
    assert f.loc[i, f"{side}Promoted"] == 1


def test_student_hand_check_burnley_form_2016(real):
    """Hand-checked by the student on 2026-12-10 (light check, LOG #17).

    Chelsea 3-0 Burnley, 27 Aug 2016, N = 5. Burnley promoted for 2016-17
    (with Hull, Middlesbrough; Burnley's 2014-15 matches ignored). Own
    matches before kickoff: k = 2, points 0 and 3. Fallback = 77 points /
    75 matches (first 5 matches of the 15 promoted team-seasons
    2011-12 .. 2015-16; taken from the agent's table, covered by
    test_promoted_team_padding_matches_raw_csv). Form = (0 + 3 + 3 * 77/75) / 5 = 1.216.
    """
    long = team_match_table(real)
    promoted_2016 = set(long[(long.Season == 2016) & long.Promoted].Team)
    assert promoted_2016 == {"Burnley", "Hull", "Middlesbrough"}
    assert promoted_fallback(long, 5).loc[2016, "Pts"] == pytest.approx(77 / 75)
    i = real.index[(real.Date == "2016-08-27") & (real.HomeTeam == "Chelsea") & (real.AwayTeam == "Burnley")][0]
    assert build_features(real, 5).loc[i, "AwayPts"] == pytest.approx(1.216)


def test_early_season_share_and_interactions():
    """LOG #32: share = min(match number - 1, n) / n; interactions = form x share."""
    df = toy({2015: [("A", "B", 2, 0, 0), ("C", "A", 1, 1, 7), ("A", "C", 0, 3, 14), ("B", "A", 2, 2, 21)]})
    f = build_features(df, 2, first_season=None)
    e = early_season_features(df, f, 2)
    assert list(e.columns) == EARLY_COLUMNS
    assert e["HomeShare"].tolist() == [0.0, 0.0, 1.0, 0.5]   # A, C, A (3rd match), B (2nd match)
    assert e["AwayShare"].tolist() == [0.0, 0.5, 0.5, 1.0]   # B, A (2nd), C (2nd), A (4th)
    assert e["HomePtsXShare"].to_numpy() == pytest.approx((f["HomePts"] * e["HomeShare"]).to_numpy(), nan_ok=True)
    assert e["AwayGDXShare"].to_numpy() == pytest.approx((f["AwayGD"] * e["AwayShare"]).to_numpy(), nan_ok=True)
    assert e.loc[2, "HomePtsXShare"] == pytest.approx(f.loc[2, "HomePts"])  # share 1: form unchanged


# ---------- no look-ahead and the planted bug ----------

STAT_COLS = ["FTHG", "FTAG", "HS", "AS", "HST", "AST"]


def scramble_from(df, cut):
    """Change every result and statistic from match `cut` on (inclusive)."""
    out = df.copy()
    later = out.index[cut:]
    out.loc[later, STAT_COLS] = out.loc[later, STAT_COLS].to_numpy()[::-1]
    out.loc[later, "FTR"] = np.where(out.loc[later, "FTHG"] > out.loc[later, "FTAG"], "H",
                                     np.where(out.loc[later, "FTHG"] < out.loc[later, "FTAG"], "A", "D"))
    return out


def lookahead_violations(make, df, cut):
    a, b = make(df).iloc[: cut + 1], make(scramble_from(df, cut)).iloc[: cut + 1]
    return int((~np.isclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)).any(axis=1).sum())


@pytest.mark.parametrize("n", [5, 10])
def test_changing_current_and_future_matches_does_not_change_features(real, n):
    sub = real[real.Season.between(2013, 2016)]
    cut = int(np.flatnonzero(sub.Season.to_numpy() == 2015)[150])
    assert lookahead_violations(lambda d: build_features(d, n, first_season=None), sub, cut) == 0
    early = lambda d: early_season_features(d, build_features(d, n, first_season=None), n)  # noqa: E731
    assert lookahead_violations(early, sub, cut) == 0
    # Building from only the matches up to the cut gives identical features.
    full = build_features(sub, n, first_season=None).iloc[:cut]
    alone = build_features(sub.iloc[:cut], n, first_season=None)
    pd.testing.assert_frame_equal(full, alone)


def test_planted_leak_is_caught(real):
    """PLAN §9 planted bug: adding the match's own shots as a feature must fail the check."""
    sub = real[real.Season.between(2013, 2016)]
    cut = int(np.flatnonzero(sub.Season.to_numpy() == 2015)[150])

    def leaky(d):
        f = build_features(d, 5, first_season=None)
        f["HomeSF"] = d["HS"]  # same-match shots: known only after the final whistle
        return f

    assert lookahead_violations(leaky, sub, cut) > 0


# ---------- history guard (LOG #18) ----------

def test_history_guard(real):
    """Data must start in the first warm-up season (2010-11); starting later is refused."""
    from elo import compute_elo
    late = real[real.Season >= 2015]
    with pytest.raises(ValueError, match="history from season 2010"):
        build_features(late, 5)
    with pytest.raises(ValueError, match="history from season 2010"):
        compute_elo(late, 50, 75)
    # Why it matters: started in 2015, the 2015-16 promoted teams are not recognised.
    f_late = build_features(late, 5, first_season=None)
    f_full = build_features(real, 5)
    in_2015 = late.index[late.Season == 2015]
    assert f_late.loc[in_2015, "HomePromoted"].sum() == 0
    assert f_full.loc[in_2015, "HomePromoted"].sum() == 57
