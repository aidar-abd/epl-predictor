import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baselines import bookmaker_probs, predict_historical_shares  # noqa: E402
from config import ELO_H, ELO_K, FIGURES, TABLES  # noqa: E402
from elo import compute_elo, predict_elo_rule  # noqa: E402
from evaluate import walk_forward  # noqa: E402
from features import build_features  # noqa: E402
from figures import results_figure  # noqa: E402
from layer4 import FULL_SET, bootstrap_rows, results_table, too_good  # noqa: E402
from load_data import load_matches  # noqa: E402
from models import logreg_predictor  # noqa: E402

WARM, TRAIN, SCORE = 2016, 2018, 2019  # small sample: two warm-up seasons (promoted-team form needs
# earlier promoted teams, LOG #6), one training and one scored season


def _snapshot(folder):
    """Return each file name in ``folder`` with its mtime (ns)."""
    return {p.name: p.stat().st_mtime_ns for p in Path(folder).glob("*")}


def test_pipeline_end_to_end_on_a_small_sample(tmp_path):
    """Run load, Elo, features, walk-forward and results on a sample.

    Models: historical shares, Elo rule, LR, average odds; then the
    results table, too-good check, bootstrap and results figure.
    """
    before = (_snapshot(TABLES), _snapshot(FIGURES))
    df = load_matches(list(range(WARM, SCORE + 1)))
    data = (df.join(compute_elo(df, ELO_K, ELO_H, first_season=WARM))
              .join(build_features(df, 10, first_season=WARM)))
    assert data.loc[data["Season"] >= TRAIN, FULL_SET].notna().all().all()  # the first warm-up season lacks form

    runs = {"Historical shares": predict_historical_shares, "Elo rule": predict_elo_rule,
            "LR": logreg_predictor(FULL_SET), "Average closing": lambda tr, sc: bookmaker_probs(sc, "AvgC")}
    per_match = {name: walk_forward(data, fn, score_seasons=[SCORE], first_train_season=TRAIN)[1]
                 for name, fn in runs.items()}

    n_scored = int((df["Season"] == SCORE).sum())
    for name, pm in per_match.items():
        assert len(pm) == n_scored, name
        p = pm[["pH", "pD", "pA"]].to_numpy()
        assert ((p > 0) & (p < 1)).all() and np.allclose(p.sum(axis=1), 1), name
        assert np.isfinite(pm["loss"]).all(), name

    table = results_table(per_match, [SCORE])
    ll = table.set_index("model")["log_loss"]
    assert ll["LR"] < math.log(3) and ll["Elo rule"] < ll["Historical shares"]  # sanity, not a result
    assert too_good(table, "Average closing") == []

    comps = pd.DataFrame(bootstrap_rows(per_match, [("LR", "Elo rule"), ("LR", "Average closing")]))
    assert (comps["ci_low"] <= comps["mean_diff"]).all() and (comps["mean_diff"] <= comps["ci_high"]).all()
    results_figure(table, comps, tmp_path / "results.png")
    assert (tmp_path / "results.png").stat().st_size > 0

    assert (_snapshot(TABLES), _snapshot(FIGURES)) == before  # the sample run writes nothing to outputs/
