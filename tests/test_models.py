import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baselines import predict_historical_shares  # noqa: E402
from config import (  # noqa: E402
    BOOST_DEPTH, BOOST_MIN_LEAF, ELO_H, ELO_K, FOOTBALL_DATA_DIR, LEAGUE, MLP_ALPHA, MLP_LAYERS,
)
from elo import compute_elo  # noqa: E402
from evaluate import check_probs, walk_forward  # noqa: E402
from features import CONTEXT_COLUMNS, ELO_COLUMNS, FORM_COLUMNS, build_features  # noqa: E402
from load_data import load_matches  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from models import (  # noqa: E402
    MLP_HOLDOUT, MLP_PATIENCE, boosting_predictor, fit_boosting, fit_logreg, fit_mlp, fit_one_mlp,
    logreg_predictor, mlp_predictor, predict_mlp, predict_proba_hda,
)

RAW_AVAILABLE = (FOOTBALL_DATA_DIR / f"{LEAGUE}_1516.csv").exists()
FULL_SET = ELO_COLUMNS + FORM_COLUMNS + CONTEXT_COLUMNS


def toy(n=600, seed=0):
    """x > 0 favours a home win, x < 0 an away win; draws in between."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    noise = x + rng.normal(scale=0.7, size=n)
    ftr = np.where(noise > 0.4, "H", np.where(noise < -0.4, "A", "D"))
    return pd.DataFrame({"x": x, "z": rng.normal(size=n), "FTR": ftr})


def test_columns_come_back_in_home_draw_away_order():
    df = toy()
    model = fit_logreg(df, ["x", "z"])
    p = predict_proba_hda(model, pd.DataFrame({"x": [3.0, 0.0, -3.0], "z": [0.0] * 3}), ["x", "z"])
    check_probs(p)
    assert p[0].argmax() == 0  # strongly positive x -> home win most likely
    assert p[2].argmax() == 2  # strongly negative x -> away win most likely
    assert p[1, 1] > p[0, 1] and p[1, 1] > p[2, 1]  # draw most likely near x = 0


def test_probabilities_match_manual_softmax():
    """Independent recomputation: standardise, weights, softmax by hand."""
    df = toy()
    model = fit_logreg(df, ["x", "z"])
    scaler, lr = model[0], model[-1]
    new = pd.DataFrame({"x": [1.2, -0.3], "z": [0.5, -2.0]})
    z = (new.to_numpy() - scaler.mean_) / scaler.scale_
    scores = z @ lr.coef_.T + lr.intercept_
    manual = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    manual = manual[:, [list(lr.classes_).index(o) for o in ["H", "D", "A"]]]
    assert predict_proba_hda(model, new, ["x", "z"]) == pytest.approx(manual)


def test_scaling_uses_training_data_only():
    df = toy()
    model = fit_logreg(df.iloc[:300], ["x", "z"])
    assert model[0].mean_ == pytest.approx(df.iloc[:300][["x", "z"]].mean().to_numpy())


def test_predictions_do_not_depend_on_results_being_predicted():
    df = toy()
    predict = logreg_predictor(["x", "z"])
    score = df.iloc[500:].copy()
    p1 = predict(df.iloc[:500], score)
    score["FTR"] = "D"  # change every result in the scored rows
    assert predict(df.iloc[:500], score) == pytest.approx(p1)


def test_errors():
    df = toy()
    with pytest.raises(ValueError, match="missing feature columns"):
        fit_logreg(df, ["x", "nope"])
    with pytest.raises(ValueError, match="missing values"):
        fit_logreg(df.assign(x=[np.nan] + df.x.tolist()[1:]), ["x"])
    with pytest.raises(ValueError, match="home wins, draws and away wins"):
        fit_logreg(df[df.FTR != "D"], ["x"])
    model = fit_logreg(df, ["x"])
    with pytest.raises(ValueError, match="data to predict: missing values"):
        predict_proba_hda(model, pd.DataFrame({"x": [np.nan]}), ["x"])


# ---------- gradient boosting (LOG #23, #26) ----------

def test_boosting_columns_come_back_in_home_draw_away_order():
    df = toy(2000)
    model = fit_boosting(df, ["x", "z"], depth=2, min_leaf=20)
    p = predict_proba_hda(model, pd.DataFrame({"x": [3.0, 0.0, -3.0], "z": [0.0] * 3}), ["x", "z"])
    check_probs(p)
    assert p[0].argmax() == 0 and p[2].argmax() == 2 and p[1, 1] > max(p[0, 1], p[2, 1])


def test_boosting_is_reproducible_and_ignores_scored_results():
    df = toy(1000)
    predict = boosting_predictor(["x", "z"], depth=2, min_leaf=20)
    score = df.iloc[800:].copy()
    p1 = predict(df.iloc[:800], score)
    score["FTR"] = "D"
    assert predict(df.iloc[:800], score) == pytest.approx(p1)  # same seed, results unseen


def test_boosting_errors():
    df = toy()
    with pytest.raises(ValueError, match="missing feature columns"):
        fit_boosting(df, ["x", "nope"], depth=1, min_leaf=20)
    with pytest.raises(ValueError, match="home wins, draws and away wins"):
        fit_boosting(df[df.FTR != "A"], ["x"], depth=1, min_leaf=20)


# ---------- small neural network (LOG #24, #26, #28) ----------

def test_mlp_columns_come_back_in_home_draw_away_order():
    df = toy(2000)
    p = predict_mlp(fit_mlp(df, ["x", "z"], (4,), 0.1, n_seeds=2),
                    pd.DataFrame({"x": [3.0, 0.0, -3.0], "z": [0.0] * 3}), ["x", "z"])
    check_probs(p)
    assert p[0].argmax() == 0 and p[2].argmax() == 2 and p[1, 1] > max(p[0, 1], p[2, 1])


def test_mlp_early_stopping_keeps_the_best_holdout_epoch():
    """LOG #28: stop after PATIENCE epochs without a lower holdout log loss and keep the
    best epoch's weights. Recomputed by hand on the same holdout split."""
    df = toy(1500)
    model = fit_one_mlp(df, ["x", "z"], (8,), 0.001, seed=7)
    scaler, mlp = model[0], model[-1]
    losses = mlp.holdout_losses_
    assert mlp.best_epoch_ == int(np.argmin(losses)) + 1
    assert len(losses) == mlp.best_epoch_ + MLP_PATIENCE  # stopped exactly PATIENCE epochs later
    assert min(losses[mlp.best_epoch_:]) >= losses[mlp.best_epoch_ - 1]
    x = StandardScaler().fit_transform(df[["x", "z"]].to_numpy(float))
    _, x_hold, _, y_hold = train_test_split(x, df.FTR.to_numpy(), test_size=MLP_HOLDOUT,
                                            random_state=7, stratify=df.FTR.to_numpy())
    p = model[-1].predict_proba(x_hold)
    by_hand = -np.mean(np.log([row[list(mlp.classes_).index(r)] for row, r in zip(p, y_hold)]))
    assert by_hand == pytest.approx(min(losses))
    assert scaler.mean_ == pytest.approx(df[["x", "z"]].mean().to_numpy())


def test_mlp_averages_its_seeds():
    df = toy(1000)
    models = fit_mlp(df, ["x", "z"], (4,), 0.1, seed=11, n_seeds=3)
    new = df.iloc[:5]
    by_hand = sum(predict_proba_hda(fit_one_mlp(df, ["x", "z"], (4,), 0.1, s), new, ["x", "z"])
                  for s in (11, 12, 13)) / 3
    assert predict_mlp(models, new, ["x", "z"]) == pytest.approx(by_hand)


def test_mlp_is_reproducible_and_ignores_scored_results():
    df = toy(1000)
    predict = mlp_predictor(["x", "z"], (4,), 0.1, n_seeds=2)
    score = df.iloc[800:].copy()
    p1 = predict(df.iloc[:800], score)
    score["FTR"] = "H"
    assert predict(df.iloc[:800], score) == pytest.approx(p1)


def test_mlp_errors():
    df = toy()
    with pytest.raises(ValueError, match="missing feature columns"):
        fit_one_mlp(df, ["x", "nope"], (2,), 0.1)
    with pytest.raises(ValueError, match="home wins, draws and away wins"):
        fit_one_mlp(df[df.FTR != "H"], ["x"], (2,), 0.1)


# ---------- label shuffle, one run per model type (PLAN §8) ----------

PREDICTORS = {
    "logreg": lambda: logreg_predictor(FULL_SET),
    "boosting": lambda: boosting_predictor(FULL_SET, BOOST_DEPTH, BOOST_MIN_LEAF),
    "mlp": lambda: mlp_predictor(FULL_SET, MLP_LAYERS, MLP_ALPHA),
}


@pytest.mark.skipif(not RAW_AVAILABLE, reason="raw data not downloaded")
@pytest.mark.parametrize("model", PREDICTORS)
def test_label_shuffle_falls_to_baseline(model):
    """PLAN §8: trained on shuffled results, the model must do no better than historical shares.
    If it did, a feature would be leaking the answer."""
    df = load_matches(range(2010, 2024))
    data = df.join(compute_elo(df, ELO_K, ELO_H)).join(build_features(df, 10))
    rng = np.random.default_rng(0)
    shuffled = data.copy()
    is_train = shuffled.Season < 2023
    shuffled.loc[is_train, "FTR"] = rng.permutation(shuffled.loc[is_train, "FTR"].to_numpy())
    real, _ = walk_forward(data, PREDICTORS[model](), score_seasons=[2023])
    fake, _ = walk_forward(shuffled, PREDICTORS[model](), score_seasons=[2023])
    base, _ = walk_forward(data, predict_historical_shares, score_seasons=[2023])
    ll_real, ll_fake, ll_base = (s.log_loss.iloc[0] for s in (real, fake, base))
    assert ll_real < ll_base - 0.05           # the real model has skill
    assert ll_fake > ll_base - 0.005          # the shuffled one has none
