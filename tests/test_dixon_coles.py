import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baselines import predict_historical_shares  # noqa: E402
from config import DC_XI, FOOTBALL_DATA_DIR, LEAGUE  # noqa: E402
from dixon_coles import (  # noqa: E402
    DixonColesHistory, _neg_log_lik, dixon_coles_predictor, fit_dixon_coles, outcome_probs,
    penalty_strength, scoreline_probs, tau, week_starts,
)
from evaluate import check_probs, walk_forward  # noqa: E402
from load_data import load_matches  # noqa: E402

RAW_AVAILABLE = (FOOTBALL_DATA_DIR / f"{LEAGUE}_1516.csv").exists()


# ---------- scoreline probabilities: known answers ----------

def test_tau_known_values():
    lam, nu, rho = 1.2, 0.8, -0.1
    assert tau(0, 0, lam, nu, rho) == pytest.approx(1 - lam * nu * rho)
    assert tau(0, 1, lam, nu, rho) == pytest.approx(1 + lam * rho)
    assert tau(1, 0, lam, nu, rho) == pytest.approx(1 + nu * rho)
    assert tau(1, 1, lam, nu, rho) == pytest.approx(1 - rho)
    assert tau(2, 0, lam, nu, rho) == 1 and tau(3, 3, lam, nu, rho) == 1


def test_low_score_correction_keeps_total_probability():
    plain = scoreline_probs(1.4, 1.1, 0.0)
    corrected = scoreline_probs(1.4, 1.1, -0.12)
    assert corrected.sum() == pytest.approx(plain.sum(), abs=1e-12)
    assert corrected[0, 0] > plain[0, 0] and corrected[1, 1] > plain[1, 1]  # rho < 0: more 0-0, 1-1


def test_outcome_probs_independent_recomputation():
    """Home/draw/away by a plain double loop over scorelines, from the formulas."""
    lam, nu, rho = 1.6, 1.1, -0.08

    def pois(k, m):
        return math.exp(-m) * m ** k / math.factorial(k)

    corr = {(0, 0): 1 - lam * nu * rho, (0, 1): 1 + lam * rho, (1, 0): 1 + nu * rho, (1, 1): 1 - rho}
    h = d = a = 0.0
    for x in range(30):
        for y in range(30):
            p = pois(x, lam) * pois(y, nu) * corr.get((x, y), 1)
            h, d, a = h + p * (x > y), d + p * (x == y), a + p * (x < y)
    assert outcome_probs(lam, nu, rho)[0] == pytest.approx([h, d, a], abs=1e-9)


def test_outcome_probs_rows_are_valid_and_truncation_is_caught():
    p = outcome_probs(np.array([0.5, 1.5, 3.0]), np.array([2.0, 1.0, 0.4]), -0.05)
    check_probs(p)
    assert p[0, 2] > p[0, 0] and p[2, 0] > p[2, 2]
    with pytest.raises(ValueError, match="beyond"):
        outcome_probs(12.0, 1.0, 0.0)


# ---------- fitting ----------

def simulate(n=4000, teams=8, seed=0):
    rng = np.random.default_rng(seed)
    att, dfn = rng.normal(0, 0.3, teams), rng.normal(0, 0.3, teams)
    att, dfn = att - att.mean(), dfn - dfn.mean()
    h = rng.integers(0, teams, n)
    a = (h + rng.integers(1, teams, n)) % teams
    mu, home = 0.15, 0.25
    lam, nu = np.exp(mu + home + att[h] - dfn[a]), np.exp(mu + att[a] - dfn[h])
    return h, a, rng.poisson(lam).astype(float), rng.poisson(nu).astype(float), att, dfn, mu, home


def test_gradient_matches_numerical_derivative():
    h, a, hg, ag, *_ = simulate(300, 6)
    rng = np.random.default_rng(1)
    w, pa, pd_ = rng.random(300), rng.normal(0, .2, 6), rng.normal(0, .2, 6)
    theta = np.concatenate([[0.2, 0.25, -0.07], rng.normal(0, .3, 6), rng.normal(0, .3, 6)])
    grad = _neg_log_lik(theta, h, a, hg, ag, w, pa, pd_, 4.0)[1]
    num = approx_fprime(theta, lambda t: _neg_log_lik(t, h, a, hg, ag, w, pa, pd_, 4.0)[0], 1e-6)
    assert grad == pytest.approx(num, abs=1e-3)


def test_fit_recovers_known_parameters():
    h, a, hg, ag, att, dfn, mu, home = simulate()
    p = fit_dixon_coles(h, a, hg, ag, np.ones(len(h)), np.zeros(8), np.zeros(8), kappa=0.01)
    assert p["home"] == pytest.approx(home, abs=0.05)
    assert p["mu"] == pytest.approx(mu, abs=0.05)
    assert p["att"] - p["att"].mean() == pytest.approx(att, abs=0.08)
    assert p["dfn"] - p["dfn"].mean() == pytest.approx(dfn, abs=0.08)
    assert abs(p["rho"]) < 0.06  # simulated without the correction


def test_team_without_matches_gets_its_starting_value():
    h, a, hg, ag, *_ = simulate(2000, 6)
    prior_att, prior_dfn = np.zeros(7), np.zeros(7)
    prior_att[6], prior_dfn[6] = -0.3, -0.2  # team 6 never plays
    p = fit_dixon_coles(h, a, hg, ag, np.ones(len(h)), prior_att, prior_dfn, kappa=4.0)
    assert (p["att"][6], p["dfn"][6]) == pytest.approx((-0.3, -0.2), abs=1e-5)


def test_week_starts_on_monday():
    dates = pd.Series(pd.to_datetime(["2023-08-11 20:00", "2023-08-13 00:00", "2023-08-14 00:00"]))
    assert week_starts(dates).dt.strftime("%Y-%m-%d").tolist() == ["2023-08-07", "2023-08-07", "2023-08-14"]


# ---------- real data: spells, promoted teams, no look-ahead ----------

@pytest.fixture(scope="module")
def matches():
    if not RAW_AVAILABLE:
        pytest.skip("raw data not downloaded")
    return load_matches(range(2010, 2024))


def test_returning_team_gets_a_new_spell(matches):
    m = matches[matches.Season.between(2015, 2023)]
    history = DixonColesHistory(m, DC_XI, penalty_strength(m))
    assert "Burnley|2016" in history.spells and "Burnley|2023" in history.spells
    assert "Burnley|2015" not in history.spells  # Burnley was not in the 2015-16 league


def test_promoted_teams_start_at_the_relegated_average(matches):
    m = matches[matches.Season.between(2015, 2023)]
    history = DixonColesHistory(m, DC_XI, penalty_strength(m))
    assert history.relegated_by_season[2023] == ["Leeds|2020", "Leicester|2015", "Southampton|2015"]
    params = history.fit_before(m.loc[m.Season == 2023, "Date"].min())
    rel = [history.index[r] for r in history.relegated_by_season[2023]]
    for team in ["Burnley|2023", "Luton|2023", "Sheffield United|2023"]:
        i = history.index[team]
        assert history.prior_att[i] == pytest.approx(params["att"][rel].mean())
        assert history.prior_dfn[i] == pytest.approx(params["dfn"][rel].mean())
        assert params["att"][i] == pytest.approx(history.prior_att[i], abs=1e-5)  # no matches yet
    assert history.prior_att[history.index["Man City|2015"]] == 0


def test_no_look_ahead(matches):
    """Changing a result in a week must not change that week's or earlier predictions,
    but must change later ones (so the data is really used)."""
    m = matches[matches.Season.between(2015, 2021)]
    train, score = m[m.Season < 2021], m[m.Season == 2021].sort_values("Date")
    weeks = week_starts(score["Date"])
    target = sorted(weeks.unique())[5]
    predict = dixon_coles_predictor(DC_XI)
    base = predict(train, score)
    changed = score.copy()
    row = changed.index[weeks == target][0]
    changed.loc[row, ["FTHG", "FTAG"]] = changed.loc[row, ["FTHG", "FTAG"]].to_numpy() + [5, 0]
    new = predict(train, changed)
    upto = (weeks <= target).to_numpy()
    assert new[upto] == pytest.approx(base[upto], abs=1e-12)
    assert np.abs(new[~upto] - base[~upto]).max() > 1e-3


def test_planted_leak_is_caught(matches):
    """Planted bug: fitting on matches up to the end of the week (including the week's own
    results) must be detected by the same check as in test_no_look_ahead."""
    m = matches[matches.Season.between(2015, 2021)]
    train, score = m[m.Season < 2021], m[m.Season == 2021].sort_values("Date")
    weeks = week_starts(score["Date"])
    target = sorted(weeks.unique())[5]
    rows = score.index[weeks == target]

    def leaky(scored):
        history = DixonColesHistory(pd.concat([train, scored]), DC_XI, penalty_strength(train))
        params = history.fit_before(target + pd.Timedelta(days=7))  # the leak
        return history.predict_rows(params, rows)

    changed = score.copy()
    changed.loc[rows[0], ["FTHG", "FTAG"]] = changed.loc[rows[0], ["FTHG", "FTAG"]].to_numpy() + [5, 0]
    assert np.abs(leaky(changed) - leaky(score)).max() > 1e-3  # the check would fail: leak caught


def test_shuffled_scores_fall_to_baseline(matches):
    """PLAN §8 label shuffle: Dixon-Coles learns only from scorelines, so shuffle those
    (all seasons, scored season too); the results being scored (FTR) stay real."""
    m = matches[matches.Season.between(2015, 2023)]
    rng = np.random.default_rng(0)
    shuffled = m.copy()
    order = rng.permutation(len(m))
    shuffled[["FTHG", "FTAG"]] = m[["FTHG", "FTAG"]].to_numpy()[order]
    real, _ = walk_forward(m, dixon_coles_predictor(DC_XI), score_seasons=[2023])
    fake, _ = walk_forward(shuffled, dixon_coles_predictor(DC_XI), score_seasons=[2023])
    base, _ = walk_forward(m, predict_historical_shares, score_seasons=[2023])
    ll_real, ll_fake, ll_base = (s.log_loss.iloc[0] for s in (real, fake, base))
    assert ll_real < ll_base - 0.05
    assert ll_fake > ll_base - 0.005
