import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import TEST_SEASONS  # noqa: E402
from layer4 import FULL_SET, check_same_history, frozen_settings, results_table, too_good  # noqa: E402


def test_too_good_flags_a_model_that_beats_the_benchmark():
    table = pd.DataFrame({"model": ["LR", "MLP", "Average closing", "Pinnacle closing"],
                          "log_loss": [0.99, 0.97, 0.98, 0.975]})
    assert too_good(table, "Average closing") == ["MLP"]
    assert too_good(table, "Pinnacle closing") == ["MLP"]  # the other bookmaker is never flagged
    assert too_good(table.assign(log_loss=[0.99, 0.99, 0.98, 0.975]), "Average closing") == []


def test_frozen_settings_cover_every_choice():
    s = frozen_settings(10).set_index("setting")["value"]
    for key in ["headline_model", "elo_k", "elo_h", "form_window", "logreg_c", "boost_depth", "mlp_layers",
                "dc_xi", "random_seed", "features", "test_seasons", "benchmark"]:
        assert key in s.index
    assert s["form_window"] == 10
    assert s["features"].split() == FULL_SET


def history(n_pre=6):
    """Random features: ``n_pre`` pre-test rows, then 3 test-season rows."""
    rng = np.random.default_rng(0)
    seasons = [min(TEST_SEASONS) - 1] * n_pre + [min(TEST_SEASONS)] * 3
    df = pd.DataFrame(rng.random((len(seasons), len(FULL_SET))), columns=FULL_SET)
    return df.assign(Season=seasons, FTR="H")


def test_same_history_passes_and_catches_a_planted_leak():
    data_all = history()
    data = data_all[data_all["Season"] < min(TEST_SEASONS)].copy()
    check_same_history(data, data_all)
    leaked = data_all.copy()
    leaked.loc[2, "EloDiff"] += 1.0  # a pre-test feature changed once the test seasons were added
    with pytest.raises(AssertionError):
        check_same_history(data, leaked)


def test_results_table_independent_recomputation():
    rng = np.random.default_rng(3)
    def pm(n=20):
        """Random per-match results over two seasons."""
        p = rng.dirichlet([1, 1, 1], n)
        ftr = rng.choice(["H", "D", "A"], n)
        loss = -np.log(p[np.arange(n), [{"H": 0, "D": 1, "A": 2}[r] for r in ftr]])
        return pd.DataFrame({"Season": [2024] * 10 + [2025] * 10, "FTR": ftr,
                             "pH": p[:, 0], "pD": p[:, 1], "pA": p[:, 2], "loss": loss})
    pms = {"Historical shares": pm(), "LR": pm()}
    t = results_table(pms, [2024, 2025]).set_index("model")
    lr = pms["LR"]
    by_hand = (lr["loss"][:10].mean() + lr["loss"][10:].mean()) / 2
    ref = (pms["Historical shares"]["loss"][:10].mean() + pms["Historical shares"]["loss"][10:].mean()) / 2
    assert t.loc["LR", "log_loss"] == pytest.approx(by_hand)
    assert t.loc["LR", "skill_vs_shares"] == pytest.approx(1 - by_hand / ref)
    assert t.loc["LR", "matches"] == 20
