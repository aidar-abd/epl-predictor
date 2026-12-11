import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import TEST_SEASONS  # noqa: E402
from evaluate import (  # noqa: E402
    accuracy, check_probs, choose_simplest, log_loss, match_log_loss, paired_bootstrap,
    skill_score, validation_curve, walk_forward, walk_forward_splits,
)


# ---------- log loss: known answers ----------

def test_log_loss_known_answers():
    # Probability given to what happened: 0.60, 0.25, 0.10 -> -ln of each.
    probs = [[0.60, 0.25, 0.15], [0.50, 0.25, 0.25], [0.70, 0.20, 0.10]]
    losses = match_log_loss(probs, ["H", "D", "A"])
    assert losses == pytest.approx([0.5108, 1.3863, 2.3026], abs=1e-4)
    assert log_loss(probs, ["H", "D", "A"]) == pytest.approx((0.5108 + 1.3863 + 2.3026) / 3, abs=1e-4)


def test_uniform_prediction_scores_ln3():
    probs = np.full((4, 3), 1 / 3)
    assert log_loss(probs, ["H", "D", "A", "H"]) == pytest.approx(math.log(3))


def test_log_loss_independent_recomputation():
    rng = np.random.default_rng(0)
    raw = rng.random((200, 3))
    probs = raw / raw.sum(axis=1, keepdims=True)
    ftr = rng.choice(["H", "D", "A"], 200)
    by_hand = sum(-math.log(p[{"H": 0, "D": 1, "A": 2}[r]]) for p, r in zip(probs.tolist(), ftr)) / 200
    assert log_loss(probs, ftr) == pytest.approx(by_hand, rel=1e-12)


def test_zero_probability_on_result_gives_infinite_loss():
    assert math.isinf(log_loss([[1.0, 0.0, 0.0]], ["D"]))
    assert log_loss([[1.0, 0.0, 0.0]], ["H"]) == 0


# ---------- other metrics ----------

def test_accuracy_known_answer():
    probs = [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5], [0.4, 0.35, 0.25], [0.1, 0.6, 0.3]]
    assert accuracy(probs, ["H", "A", "D", "D"]) == 0.75  # third match: picked H, was D


def test_skill_score():
    assert skill_score(0.9548, 1.0640) == pytest.approx(0.1026, abs=1e-4)  # Layer 0 bookmaker number
    assert skill_score(1.0, 1.0) == 0


# ---------- input checks (error handling) ----------

@pytest.mark.parametrize("probs, message", [
    ([[0.5, 0.5]], "shape"),
    ([[0.5, 0.3, 0.3]], "add up to 1"),
    ([[1.2, -0.1, -0.1]], "between 0 and 1"),
    ([[np.nan, 0.5, 0.5]], "missing"),
])
def test_bad_probabilities_are_rejected(probs, message):
    with pytest.raises(ValueError, match=message):
        check_probs(probs)


def test_row_count_and_unknown_result_are_rejected():
    with pytest.raises(ValueError, match="2 probability rows for 1 matches"):
        log_loss([[0.4, 0.3, 0.3]] * 2, ["H"])
    with pytest.raises(ValueError, match="unknown results"):
        log_loss([[0.4, 0.3, 0.3]], ["W"])


# ---------- walk-forward ----------

def test_walk_forward_splits():
    assert walk_forward_splits([2021, 2022, 2023], 2015) == [
        ([2015, 2016, 2017, 2018, 2019, 2020], 2021),
        ([2015, 2016, 2017, 2018, 2019, 2020, 2021], 2022),
        ([2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022], 2023),
    ]
    for train, season in walk_forward_splits():
        assert max(train) < season
        assert not set(train + [season]) & set(TEST_SEASONS)


def toy_matches(seasons=range(2015, 2024), per_season=4):
    rows = []
    for s in seasons:
        for i in range(per_season):
            rows.append({"Season": s, "Date": pd.Timestamp(s, 9, 1) + pd.Timedelta(days=i),
                         "HomeTeam": f"T{i}", "AwayTeam": f"U{i}", "FTR": "HDAH"[i]})
    return pd.DataFrame(rows)


def test_walk_forward_never_shows_the_future():
    seen = []

    def spy(train, score):
        seen.append((set(train.Season), set(score.Season)))
        assert train.Date.max() < score.Date.min()  # all training matches are earlier
        return np.full((len(score), 3), 1 / 3)

    summary, per_match = walk_forward(toy_matches(), spy)
    assert seen == [(set(range(2015, s)), {s}) for s in (2021, 2022, 2023)]
    assert summary.log_loss.tolist() == pytest.approx([math.log(3)] * 4)  # 3 seasons + mean
    assert len(per_match) == 12 and set(per_match.Season) == {2021, 2022, 2023}


def test_walk_forward_rejects_bad_predictions():
    with pytest.raises(ValueError, match="add up to 1"):
        walk_forward(toy_matches(), lambda tr, sc: np.full((len(sc), 3), 0.5))
    with pytest.raises(ValueError, match="no matches to score"):
        walk_forward(toy_matches(range(2015, 2022)), lambda tr, sc: np.full((len(sc), 3), 1 / 3))


# ---------- paired bootstrap ----------

def test_bootstrap_known_answers():
    a = np.linspace(0.5, 1.5, 100)
    same = paired_bootstrap(a, a)
    assert same["mean_diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    shifted = paired_bootstrap(a - 0.01, a)  # every match exactly 0.01 better
    assert shifted["mean_diff"] == pytest.approx(-0.01)
    assert shifted["ci_low"] == pytest.approx(-0.01) and shifted["ci_high"] == pytest.approx(-0.01)
    assert not shifted["includes_zero"]


def test_bootstrap_is_reproducible_and_brackets_the_mean():
    rng = np.random.default_rng(1)
    a, b = rng.random(500), rng.random(500)
    r1, r2 = paired_bootstrap(a, b), paired_bootstrap(a, b)
    assert r1 == r2  # fixed seed
    assert r1["ci_low"] < r1["mean_diff"] < r1["ci_high"]
    assert r1["includes_zero"]  # two random draws from the same distribution


def test_bootstrap_rejects_bad_input():
    with pytest.raises(ValueError, match="same"):
        paired_bootstrap([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap([np.inf, 1.0], [1.0, 1.0])


# ---------- validation curve and the LOG #26 selection rule ----------

def test_validation_curve_known_answer():
    """Constant predictions: each season has results H, D, A, H, so its log loss is
    (2 * -ln pH - ln pD - ln pA) / 4, computed here by hand."""
    def make(ph):
        rest = (1 - ph) / 2
        return lambda tr, sc: np.tile([ph, rest, rest], (len(sc), 1))

    curve = validation_curve(toy_matches(), make, [{"ph": 0.5}, {"ph": 0.4}])
    for ph, row in zip([0.5, 0.4], curve.itertuples()):
        rest = (1 - ph) / 2
        expected = (-2 * math.log(ph) - 2 * math.log(rest)) / 4
        assert row.ph == ph
        assert [row.ll_2021, row.ll_2022, row.ll_2023, row.log_loss] == pytest.approx([expected] * 4)


def test_choose_simplest_applies_the_tie_break():
    curve = pd.DataFrame({"depth": [1, 2, 3], "log_loss": [0.9608, 0.9600, 0.9590]})
    key = lambda r: r["depth"]  # noqa: E731
    # Best is depth 3 (0.9590); depth 2 is within 0.001, depth 1 is not.
    assert choose_simplest(curve, key)["chosen"]["depth"] == 2
    assert choose_simplest(curve, key)["lowest"]["depth"] == 3
    assert choose_simplest(curve, key, margin=0.0)["chosen"]["depth"] == 3
    assert choose_simplest(curve, key, margin=0.002)["chosen"]["depth"] == 1
    with pytest.raises(ValueError, match="no settings"):
        choose_simplest(curve.iloc[0:0], key)
