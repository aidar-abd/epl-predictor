import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis import group_permutation_importance, last_seasons_predictor, learning_curve  # noqa: E402
from evaluate import walk_forward  # noqa: E402


def toy_matches(seasons=range(2015, 2024), per_season=60, seed=0):
    """Synthetic seasons where feature ``a`` drives the result and ``b`` is noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        a = rng.normal(size=per_season)
        p_home = 1 / (1 + np.exp(-2 * a))
        u = rng.random(per_season)
        ftr = np.where(u < p_home * 0.8, "H", np.where(u < p_home * 0.8 + 0.2, "D", "A"))
        ftr[:3] = ["H", "D", "A"]  # every result in every season
        rows.append(pd.DataFrame({"Season": s, "Date": pd.Timestamp(f"{s}-09-01"), "HomeTeam": "X",
                                  "AwayTeam": "Y", "FTR": ftr, "a": a, "b": rng.normal(size=per_season)}))
    return pd.concat(rows, ignore_index=True)


def recorder():
    """Return a uniform predictor and the list of training seasons it records."""
    seen = []

    def predict(train, score):
        """Record the training seasons; predict 1/3 each."""
        seen.append(sorted(train["Season"].unique()))
        return np.full((len(score), 3), 1 / 3)
    return predict, seen


# ---------- last_seasons_predictor ----------

def test_last_k_keeps_only_the_latest_seasons():
    predict, seen = recorder()
    df = toy_matches()
    last_seasons_predictor(predict, 2)(df[df["Season"] < 2021], df[df["Season"] == 2021])
    last_seasons_predictor(predict, None)(df[df["Season"] < 2021], df[df["Season"] == 2021])
    assert seen[0] == [2019, 2020]
    assert seen[1] == list(range(2015, 2021))


def test_last_k_larger_than_history_keeps_all():
    predict, seen = recorder()
    df = toy_matches()
    last_seasons_predictor(predict, 50)(df[df["Season"] < 2018], df[df["Season"] == 2018])
    assert seen[0] == [2015, 2016, 2017]


def test_last_k_rejects_zero():
    predict, _ = recorder()
    df = toy_matches()
    with pytest.raises(ValueError, match="at least 1"):
        last_seasons_predictor(predict, 0)(df, df)


# ---------- learning_curve ----------

def lr_predict(train, score):
    """Fit plain LR on ``a`` and ``b``; return H/D/A probabilities."""
    m = LogisticRegression().fit(train[["a", "b"]], train["FTR"])
    p = m.predict_proba(score[["a", "b"]])
    return p[:, [list(m.classes_).index(c) for c in "HDA"]]


def test_learning_curve_all_matches_walk_forward():
    df = toy_matches()
    curve = learning_curve(df, lr_predict, [None])
    summary, _ = walk_forward(df, lr_predict)
    assert curve.loc[0, "train_seasons"] == "all"
    assert curve.loc[0, "log_loss"] == pytest.approx(summary["log_loss"].iloc[-1], rel=1e-12)


def test_learning_curve_one_season_independent_recomputation():
    df = toy_matches()
    curve = learning_curve(df, lr_predict, [1]).iloc[0]
    by_hand = []
    for s in [2021, 2022, 2023]:
        tr, sc = df[df["Season"] == s - 1], df[df["Season"] == s]
        m = LogisticRegression().fit(tr[["a", "b"]], tr["FTR"])
        p = dict(zip(m.classes_, m.predict_proba(sc[["a", "b"]]).T))
        by_hand.append(np.mean([-math.log(p[r][i]) for i, r in enumerate(sc["FTR"])]))
        assert curve[f"ll_{s}"] == pytest.approx(by_hand[-1], rel=1e-10)
    assert curve["log_loss"] == pytest.approx(np.mean(by_hand), rel=1e-10)


# ---------- group_permutation_importance ----------

def fitted_on_a():
    """Return toy matches and a predictor that uses column ``a`` only."""
    df = toy_matches()
    m = LogisticRegression().fit(df[["a"]], df["FTR"])
    order = [list(m.classes_).index(c) for c in "HDA"]
    return df, (lambda d: m.predict_proba(d[["a"]])[:, order])


def test_unused_group_has_zero_importance():
    df, predict = fitted_on_a()
    imp = group_permutation_importance(predict, df, {"used": ["a"], "unused": ["b"]}, n_repeats=5)
    imp = imp.set_index("group")
    assert imp.loc["unused", "rise_mean"] == 0
    assert imp.loc["used", "rise_mean"] > 0.05


def test_group_columns_are_shuffled_together():
    # The prediction depends on a - c, and c == a: shuffling them as one block changes nothing.
    df, _ = fitted_on_a()
    df["c"] = df["a"]
    predict = lambda d: np.tile(np.where((d["a"] - d["c"]).abs().to_numpy()[:, None] < 1e-12,
                                         [0.5, 0.25, 0.25], [0.05, 0.05, 0.9]), 1)
    imp = group_permutation_importance(predict, df, {"pair": ["a", "c"]}, n_repeats=3)
    assert imp.loc[0, "rise_mean"] == 0


def test_permutation_is_reproducible_and_leaves_input_unchanged():
    df, predict = fitted_on_a()
    before = df.copy()
    one = group_permutation_importance(predict, df, {"used": ["a"]}, n_repeats=4, seed=7)
    two = group_permutation_importance(predict, df, {"used": ["a"]}, n_repeats=4, seed=7)
    pd.testing.assert_frame_equal(one, two)
    pd.testing.assert_frame_equal(df, before)


# ---------- error analysis helpers ----------

from analysis import (  # noqa: E402
    add_match_groups, calibration_table, confusion_table, group_errors, most_confident_wrong,
    season_start_big_clubs,
)


def elo_matches():
    """Two seasons, four teams; pre-match Elo of each team's first match is known."""
    rows = [  # Season, Date, Home, Away, EloHome, EloAway, HomePromoted, AwayPromoted
        (2024, "2024-08-10", "A", "B", 1600, 1500, 0, 1),
        (2024, "2024-08-10", "C", "D", 1450, 1550, 0, 0),
        (2024, "2024-08-17", "B", "C", 1700, 1300, 1, 0),  # later ratings must be ignored
        (2025, "2025-08-09", "D", "A", 1520, 1480, 0, 0),
        (2025, "2025-08-09", "B", "C", 1490, 1510, 0, 0),
    ]
    df = pd.DataFrame(rows, columns=["Season", "Date", "HomeTeam", "AwayTeam", "EloHome", "EloAway",
                                     "HomePromoted", "AwayPromoted"])
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def test_big_clubs_use_first_match_rating_known_answer():
    big = season_start_big_clubs(elo_matches(), n_big=2)
    top = {s: list(g.loc[g["big"], "Team"]) for s, g in big.groupby("Season")}
    assert top[2024] == ["A", "D"]  # 1600, 1550; B's later 1700 is not its start rating
    assert top[2025] == ["D", "C"]  # 1520, 1510
    assert big.loc[(big["Season"] == 2024) & (big["Team"] == "B"), "Elo"].item() == 1500


def test_match_groups_known_answer_and_missing_match():
    data = elo_matches()
    big = season_start_big_clubs(data, n_big=2)
    pm = data[["Season", "Date", "HomeTeam", "AwayTeam"]].assign(FTR="H", loss=1.0)
    out = add_match_groups(pm, data, big)
    # 2024 big: A, D; 2025 big: D, C
    assert list(out["big_group"]) == ["big vs small", "big vs small", "small vs small", "big vs small", "big vs small"]
    out3 = add_match_groups(pm, data, season_start_big_clubs(data, n_big=3))  # 2024 big: A, D, B
    assert out3.loc[0, "big_group"] == "big vs big"
    assert list(out["promoted_group"]) == ["promoted team involved", "established only", "promoted team involved",
                                           "established only", "established only"]
    bad = pm.copy()
    bad.loc[0, "HomeTeam"] = "Z"
    with pytest.raises(ValueError, match="promoted flags"):
        add_match_groups(bad, data, big)


def test_group_errors_independent_recomputation():
    rng = np.random.default_rng(1)
    pm = pd.DataFrame({"g": rng.choice(["x", "y"], 50), "loss": rng.random(50)})
    out = group_errors({"M": pm}, ["g"]).set_index("group")
    for value in ["x", "y"]:
        losses = [l for gv, l in zip(pm["g"], pm["loss"]) if gv == value]
        assert out.loc[value, "log_loss"] == pytest.approx(sum(losses) / len(losses))
        assert out.loc[value, "matches"] == len(losses)


def per_match(probs, ftr):
    """Build per-match results with the log loss of each match."""
    probs = np.asarray(probs, float)
    loss = -np.log(probs[np.arange(len(ftr)), [{"H": 0, "D": 1, "A": 2}[r] for r in ftr]])
    return pd.DataFrame({"pH": probs[:, 0], "pD": probs[:, 1], "pA": probs[:, 2], "FTR": ftr, "loss": loss})


def test_most_confident_wrong_known_answer():
    pm = per_match([[0.8, 0.1, 0.1], [0.6, 0.2, 0.2], [0.3, 0.3, 0.4], [0.9, 0.05, 0.05]], ["A", "D", "A", "H"])
    worst = most_confident_wrong(pm, k=5)
    assert len(worst) == 2  # correct picks are excluded
    assert list(worst["pick"]) == ["H", "H"]
    assert worst.loc[0, "p_actual"] == pytest.approx(0.1)
    assert worst.loc[1, "p_actual"] == pytest.approx(0.2)


def test_calibration_known_answer():
    pm = per_match([[0.55, 0.25, 0.2], [0.58, 0.22, 0.2], [0.05, 0.25, 0.7], [0.15, 0.2, 0.65]], ["H", "D", "A", "H"])
    c = calibration_table(pm).assign(bin_low=lambda d: d["bin_low"].round(1)).set_index(["outcome", "bin_low"])
    assert c.loc[("H", 0.5), "matches"] == 2
    assert c.loc[("H", 0.5), "observed"] == 0.5
    assert c.loc[("H", 0.5), "mean_predicted"] == pytest.approx(0.565)
    assert c.loc[("A", 0.6), "observed"] == 0.5
    assert c.groupby("outcome")["matches"].sum().tolist() == [4, 4, 4]


def test_calibration_probability_one_goes_in_top_bin():
    pm = per_match([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], ["H", "A"])
    c = calibration_table(pm)
    assert c[(c["outcome"] == "H") & (c["bin_high"] == 1.0)]["matches"].item() == 1


def test_confusion_and_draw_recall_known_answer():
    pm = per_match([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]], ["H", "D", "D", "H"])
    table, recall = confusion_table(pm)
    assert table.loc["H", "H"] == 1 and table.loc["H", "A"] == 1
    assert table.loc["D", "D"] == 1 and table.loc["D", "H"] == 1
    assert table.to_numpy().sum() == 4
    assert recall == 0.5
    _, no_draws = confusion_table(per_match([[0.5, 0.3, 0.2]], ["H"]))
    assert math.isnan(no_draws)
