"""Rebuild every number, table and figure: python src/run_all.py.

Writes CSVs to outputs/tables/, PNGs to outputs/figures/ and the report
page to docs/. Layers 1-2 and the Layer 4 validation checks use 2010-11
to 2023-24 only; the frozen Layer 4 test
(LOG #40-#44) then loads the test seasons and scores them, with no tuning.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import bookmaker_probs, predict_always_home, predict_historical_shares  # noqa: E402
from config import (  # noqa: E402
    BOOST_DEPTH, BOOST_MIN_LEAF, DC_XI, ELO_H, ELO_K, FIGURES, MLP_ALPHA, MLP_LAYERS, N_JOBS, RANDOM_SEED,
    TABLES, TRAIN_SEASONS, VALIDATION_SEASONS, WARMUP_SEASONS, WINDOW_CANDIDATES,
)
from dixon_coles import (  # noqa: E402
    PRIOR_MATCHES, XI_GRID, DixonColesHistory, dixon_coles_predictor, expected_goals,
    penalty_strength, scoreline_probs,
)
from elo import H_GRID, K_GRID, compute_elo, predict_elo_rule  # noqa: E402
from evaluate import (  # noqa: E402
    choose_simplest, log_loss, paired_bootstrap, skill_score, validation_curve, walk_forward,
    walk_forward_splits,
)
from features import (  # noqa: E402
    CONTEXT_COLUMNS, EARLY_COLUMNS, ELO_COLUMNS, FORM_COLUMNS, build_features, early_season_features,
)
from layer4 import (  # noqa: E402
    N_WINDOW, all_data, check_same_history, run_error_analysis, run_test, run_validation_checks,
)
from load_data import load_matches  # noqa: E402
import build_site  # noqa: E402
from models import (  # noqa: E402
    BOOST_DEPTH_GRID, BOOST_MIN_LEAF_GRID, MLP_ALPHA_GRID, MLP_LAYERS_GRID, boosting_predictor,
    fit_boosting, fit_logreg, fit_mlp, logreg_predictor, mlp_predictor, predict_mlp,
    predict_proba_hda,
)

ELO_SET = ELO_COLUMNS
FULL_SET = ELO_COLUMNS + FORM_COLUMNS + CONTEXT_COLUMNS
ELO_K_INPUT_GRID = [10, 20, 30, 40, 50]  # Elo K re-checked as a model input (LOG #34)


def section(title):
    """Print a section heading.

    Args:
        title (str): Heading text.

    Returns:
        None.
    """
    print(f"\n=== {title} ===")


def tune_elo(df):
    """Score the Elo rule for every K and H in the grid (LOG #9, #13).

    Args:
        df (pandas.DataFrame): Validated matches from 2010-11 on.

    Returns:
        pandas.DataFrame: Mean walk-forward log loss, K as rows and H
        as columns.

    Raises:
        RuntimeError: The best K, H differ from ``ELO_K``, ``ELO_H``.
    """
    grid = pd.DataFrame(index=K_GRID, columns=H_GRID, dtype=float)
    for k in K_GRID:
        for h in H_GRID:
            s, _ = walk_forward(df.join(compute_elo(df, k, h)), predict_elo_rule)
            grid.loc[k, h] = s["log_loss"].iloc[-1]
    grid.index.name = "K"
    best_k, best_h = grid.stack().idxmin()
    if (best_k, best_h) != (ELO_K, ELO_H):
        raise RuntimeError(f"Elo grid best is K={best_k}, H={best_h}, but config says K={ELO_K}, H={ELO_H}")
    return grid


def choose_window(per_match):
    """Choose the rolling window by the LOG #8 rule.

    Keep the better window if the paired bootstrap interval excludes
    0; otherwise the first candidate (5).

    Args:
        per_match (dict[str, pandas.DataFrame]): Per-match walk-forward
            results by model name, including ``"LR full N=5"`` and
            ``"LR full N=10"``.

    Returns:
        tuple[int, dict]: The chosen window and the bootstrap result
        for first-candidate minus second-candidate log loss.
    """
    a, b = WINDOW_CANDIDATES
    boot = paired_bootstrap(per_match[f"LR full N={a}"]["loss"], per_match[f"LR full N={b}"]["loss"])
    if boot["includes_zero"]:
        chosen = a
    else:
        chosen = a if boot["mean_diff"] < 0 else b
    return chosen, boot


def seasons_better(pm_a, pm_b):
    """Count seasons where model A has lower mean log loss than B.

    Args:
        pm_a (pandas.DataFrame): Per-match results of model A, with
            ``Season`` and ``loss``.
        pm_b (pandas.DataFrame): Per-match results of model B, same
            matches.

    Returns:
        int: Number of seasons in which A is strictly better.
    """
    la = pm_a.groupby("Season")["loss"].mean()
    lb = pm_b.groupby("Season")["loss"].mean()
    return int((la < lb).sum())


def main():
    """Run Layers 1 and 2 end to end, print results, write tables.

    Args:
        None.

    Returns:
        None. Writes ``elo_grid``, ``window_choice``,
        ``layer1_results``, ``layer1_comparisons``,
        ``logreg_c_sensitivity``, ``logreg_train_vs_validation``,
        ``feature_correlations`` and ``logreg_weights`` CSVs, and the
        Layer 2 tables (see ``run_early_season``, ``run_elo_k_check``,
        ``run_boosting``, ``run_mlp``, ``run_dixon_coles``,
        ``layer2_results``) to ``outputs/tables/``.
    """
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    years = WARMUP_SEASONS + sorted(set(TRAIN_SEASONS) | set(VALIDATION_SEASONS))
    df = load_matches(years)
    section("Data")
    print(f"{len(df)} matches, seasons {years[0]}..{years[-1]} (test seasons not loaded)")

    section("Elo tuning (LOG #9, #13)")
    grid = tune_elo(df)
    grid.round(4).to_csv(TABLES / "elo_grid.csv")
    print(grid.round(4).to_string())
    data = df.join(compute_elo(df, ELO_K, ELO_H))

    features = {n: data.join(build_features(df, n)) for n in WINDOW_CANDIDATES}

    section("Walk-forward validation")
    summaries, per_match = {}, {}
    runs = [("Historical shares", data, predict_historical_shares),
            ("Always home", data, predict_always_home),
            ("Elo rule", data, predict_elo_rule),
            ("LR Elo", data, logreg_predictor(ELO_SET))]
    runs += [(f"LR full N={n}", features[n], logreg_predictor(FULL_SET)) for n in WINDOW_CANDIDATES]
    runs += [("Pinnacle closing", data, lambda tr, sc: bookmaker_probs(sc))]
    for name, d, fn in runs:
        summaries[name], per_match[name] = walk_forward(d, fn)

    section("Rolling window (LOG #8)")
    n, boot = choose_window(per_match)
    a, b = WINDOW_CANDIDATES
    print(f"N={a}: {summaries[f'LR full N={a}']['log_loss'].iloc[-1]:.4f}   "
          f"N={b}: {summaries[f'LR full N={b}']['log_loss'].iloc[-1]:.4f}")
    print(f"paired bootstrap N={a} minus N={b}: {boot['mean_diff']:+.4f}, "
          f"95% CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}] -> chosen N = {n}")
    pd.DataFrame([{"comparison": f"N={a} minus N={b}", **boot, "chosen_window": n}]).round(4).to_csv(
        TABLES / "window_choice.csv", index=False)
    full = f"LR full N={n}"

    section("Results table")
    ref = summaries["Historical shares"]["log_loss"].iloc[-1]
    rows = []
    for name in ["Historical shares", "Always home", "Elo rule", "LR Elo", full, "Pinnacle closing"]:
        s = summaries[name].set_index("season")
        ll = s.loc["mean", "log_loss"]
        rows.append({"model": name.replace(full, f"LR Elo + form + context (N={n})"),
                     **{f"ll_{y}": s.loc[y, "log_loss"] for y in VALIDATION_SEASONS},
                     "log_loss": ll, "skill_vs_shares": skill_score(ll, ref) if np.isfinite(ll) else np.nan,
                     "accuracy": s.loc["mean", "accuracy"]})
    results = pd.DataFrame(rows)
    results.round(4).to_csv(TABLES / "layer1_results.csv", index=False)
    print(results.round(4).to_string(index=False))

    section("Key comparisons (paired bootstrap, 95% CI; negative = first is better)")
    comps = [(full, "LR Elo", "ablation: + form and context"),
             ("LR Elo", "Elo rule", "LR on Elo vs the Elo rule"),
             (full, "Elo rule", "best LR vs Elo rule"),
             (full, "Pinnacle closing", "best LR vs bookmakers")]
    crows = []
    for x, y, label in comps:
        bt = paired_bootstrap(per_match[x]["loss"], per_match[y]["loss"])
        crows.append({"comparison": label, "a": x, "b": y, **bt,
                      "seasons_a_better": seasons_better(per_match[x], per_match[y])})
    comparisons = pd.DataFrame(crows)
    comparisons.round(4).to_csv(TABLES / "layer1_comparisons.csv", index=False)
    print(comparisons.drop(columns=["a", "b"]).round(4).to_string(index=False))
    abl = comparisons.iloc[0]
    keep = abl["mean_diff"] < 0 and abl["seasons_a_better"] >= 2 and not abl["includes_zero"]
    print(f"Keep rule (PLAN §6: lower mean, better in >= 2 of 3 seasons, CI excludes 0): "
          f"form and context group -> {'KEEP' if keep else 'DROP'}")

    section("Sensitivity check: C (reported only, LOG #19)")
    srows = []
    for c in [0.1, 1.0, 10.0]:
        for label, cols, d in [("LR Elo", ELO_SET, data), (full, FULL_SET, features[n])]:
            s, _ = walk_forward(d, logreg_predictor(cols, c))
            srows.append({"model": label, "C": c, "log_loss": s["log_loss"].iloc[-1]})
    sens = pd.DataFrame(srows).pivot(index="model", columns="C", values="log_loss")
    sens.round(4).to_csv(TABLES / "logreg_c_sensitivity.csv")
    print(sens.round(4).to_string())

    section("Train vs validation log loss (overfitting check, PLAN §8)")
    grows = []
    for train_years, season in walk_forward_splits():
        d = features[n]
        tr, sc = d[d["Season"].isin(train_years)], d[d["Season"] == season]
        model = fit_logreg(tr, FULL_SET)
        grows.append({"season": season, "train": log_loss(predict_proba_hda(model, tr, FULL_SET), tr["FTR"]),
                      "validation": log_loss(predict_proba_hda(model, sc, FULL_SET), sc["FTR"])})
    gap = pd.DataFrame(grows)
    gap["gap"] = gap["validation"] - gap["train"]
    gap.round(4).to_csv(TABLES / "logreg_train_vs_validation.csv", index=False)
    print(gap.round(4).to_string(index=False))

    section("Feature correlations, training seasons (pairs with |r| >= 0.7)")
    tr = features[n][features[n]["Season"].isin(TRAIN_SEASONS)][FULL_SET]
    corr = tr.corr()
    corr.round(3).to_csv(TABLES / "feature_correlations.csv")
    pairs = [(a_, b_, corr.loc[a_, b_]) for i, a_ in enumerate(FULL_SET) for b_ in FULL_SET[i + 1:]
             if abs(corr.loc[a_, b_]) >= 0.7]
    for a_, b_, r in sorted(pairs, key=lambda p: -abs(p[2])):
        print(f"  {a_:15s} {b_:15s} r = {r:+.3f}")

    section("Weights sense check: LR full fitted on 2015-16..2022-23 (standardised)")
    model = fit_logreg(features[n][features[n]["Season"].isin(TRAIN_SEASONS)], FULL_SET)
    lr = model[-1]
    coef = pd.DataFrame(lr.coef_.T, index=FULL_SET, columns=lr.classes_)[["H", "D", "A"]]
    coef["H_minus_A"] = coef["H"] - coef["A"]
    coef = coef.sort_values("H_minus_A", key=abs, ascending=False)
    coef.round(3).to_csv(TABLES / "logreg_weights.csv")
    print(coef.round(3).to_string())
    print("intercepts:", dict(zip(lr.classes_, lr.intercept_.round(3))))

    run_early_season(df, features[n], n, per_match, full)
    run_elo_k_check(df, n, per_match, full)
    run_boosting(features[n], per_match, full)
    run_mlp(features[n], per_match, full)
    run_dixon_coles(df, per_match, full)
    layer2_results(per_match, full, n)
    if n != N_WINDOW:
        raise RuntimeError(f"window rule picked N={n}, but layer4.N_WINDOW is {N_WINDOW}")
    run_validation_checks(features[n])
    df_all, data_all = all_data(n)  # writes test_settings.csv first, then opens the test seasons
    check_same_history(features[n], data_all)
    test_per_match, _ = run_test(df_all, data_all)
    run_error_analysis(test_per_match, data_all)
    section("Report page (LOG #45, #46)")
    print(f"wrote {build_site.build()}")


def run_early_season(df, data, n, per_match, lr_name):
    """Test the early-season columns in LR by the keep rule (LOG #32).

    Args:
        df (pandas.DataFrame): Validated matches from 2010-11 on.
        data (pandas.DataFrame): ``df`` with Elo, form and context
            features for window ``n``.
        n (int): Form window (matches).
        per_match (dict[str, pandas.DataFrame]): Per-match walk-forward
            results by model name; must include ``lr_name``.
        lr_name (str): Key of the chosen logistic regression in
            ``per_match``.

    Returns:
        None. Prints the result and writes ``early_season_test.csv``
        to ``outputs/tables/``.

    Raises:
        RuntimeError: The columns pass the keep rule (LOG #33 dropped
            them).
    """
    section("Early-season test: form x share in LR (LOG #22, #32)")
    data = data.join(early_season_features(df, data, n))
    s, pm = walk_forward(data, logreg_predictor(FULL_SET + EARLY_COLUMNS))
    base = per_match[lr_name]
    bt = paired_bootstrap(pm["loss"], base["loss"])
    better = seasons_better(pm, base)
    vs = data[data["Season"].isin(VALIDATION_SEASONS)]
    early = (vs[["HomeShare", "AwayShare"]].min(axis=1) < 1).to_numpy()
    bt_early = paired_bootstrap(pm["loss"][early], base["loss"][early])
    keep = bt["mean_diff"] < 0 and better >= 2 and not bt["includes_zero"]
    table = pd.DataFrame([{"comparison": "+ early-season columns minus LR full", "matches": len(pm), **bt,
                           "seasons_better": better},
                          {"comparison": "same, matches with share < 1", "matches": int(early.sum()), **bt_early,
                           "seasons_better": np.nan}])
    table.round(4).to_csv(TABLES / "early_season_test.csv", index=False)
    print(f"LR + early-season columns: {s['log_loss'].iloc[-1]:.4f} (per season "
          f"{', '.join(f'{v:.4f}' for v in s['log_loss'].iloc[:-1])})")
    print(table.round(4).to_string(index=False))
    print(f"Keep rule (PLAN §6): early-season columns -> {'KEEP' if keep else 'DROP'}")
    if keep:
        raise RuntimeError("early-season columns now pass the keep rule: LOG #32 says DROP; stop and report")


def run_elo_k_check(df, n, per_match, lr_name):
    """Score LR with Elo inputs built at each K in the grid (LOG #34).

    Args:
        df (pandas.DataFrame): Validated matches from 2010-11 on.
        n (int): Form window (matches).
        per_match (dict[str, pandas.DataFrame]): Per-match walk-forward
            results by model name; ``lr_name`` is reused as K = ELO_K.
        lr_name (str): Key of the chosen logistic regression in
            ``per_match``.

    Returns:
        None. Prints the result and writes ``elo_k_in_model.csv`` to
        ``outputs/tables/``.

    Raises:
        RuntimeError: Another K beats ``ELO_K`` with a bootstrap
            interval excluding 0 (LOG #35 kept 50).
    """
    section("Elo K as a model input (LOG #34)")
    form = build_features(df, n)
    rows, pms = [], {}
    for k in ELO_K_INPUT_GRID:
        d = df.join(compute_elo(df, k, ELO_H)).join(form)
        s, pms[k] = (None, per_match[lr_name]) if k == ELO_K else walk_forward(d, logreg_predictor(FULL_SET))
        lr = fit_logreg(d[d["Season"].isin(TRAIN_SEASONS)], FULL_SET)[-1]
        coef = pd.DataFrame(lr.coef_.T, index=FULL_SET, columns=lr.classes_)
        losses = pms[k].groupby("Season")["loss"].mean()
        rows.append({"K": k, **{f"ll_{y}": losses.loc[y] for y in VALIDATION_SEASONS}, "log_loss": losses.mean(),
                     "w_HomePts_H_minus_A": coef.loc["HomePts", "H"] - coef.loc["HomePts", "A"]})
    table = pd.DataFrame(rows)
    best = int(table.loc[table["log_loss"].idxmin(), "K"])
    bt = paired_bootstrap(pms[best]["loss"], pms[ELO_K]["loss"])
    switch = best != ELO_K and not bt["includes_zero"] and bt["mean_diff"] < 0
    table["best_minus_K50"] = [bt["mean_diff"] if k == best else np.nan for k in table["K"]]
    table.round(4).to_csv(TABLES / "elo_k_in_model.csv", index=False)
    print(table.round(4).to_string(index=False))
    print(f"best K {best} minus K {ELO_K}: {bt['mean_diff']:+.4f} [{bt['ci_low']:+.4f}, {bt['ci_high']:+.4f}] -> "
          f"{'SWITCH' if switch else f'keep K = {ELO_K}'}")
    if switch:
        raise RuntimeError(f"Elo K {best} now beats K {ELO_K} as a model input (LOG #34 kept 50): stop and report")


def run_boosting(data, per_match, lr_name):
    """Tune, check and compare gradient boosting (LOG #26, #27).

    Args:
        data (pandas.DataFrame): Matches with Elo, form and context
            features for the chosen window.
        per_match (dict[str, pandas.DataFrame]): Per-match walk-forward
            results by model name; must include ``lr_name``,
            ``"Elo rule"`` and ``"Pinnacle closing"``. Gains a
            ``"Boosting"`` entry.
        lr_name (str): Key of the chosen logistic regression in
            ``per_match``.

    Returns:
        None. Prints the results and writes ``boosting_grid``,
        ``boosting_train_vs_validation``, ``boosting_seeds`` and
        ``boosting_comparisons`` CSVs to ``outputs/tables/``.

    Raises:
        RuntimeError: The selection rule picks a setting other than
            ``BOOST_DEPTH``, ``BOOST_MIN_LEAF`` in ``config``.
    """
    section("Gradient boosting: validation curve (LOG #23, #26)")
    settings = [{"depth": d, "min_leaf": m} for d in BOOST_DEPTH_GRID for m in BOOST_MIN_LEAF_GRID]
    curve = validation_curve(data, lambda depth, min_leaf: boosting_predictor(FULL_SET, depth, min_leaf),
                             settings)
    curve.round(4).to_csv(TABLES / "boosting_grid.csv", index=False)
    print(curve.pivot(index="depth", columns="min_leaf", values="log_loss").round(4).to_string())
    pick = choose_simplest(curve, lambda r: (r["depth"], -r["min_leaf"]))
    depth, min_leaf = int(pick["chosen"]["depth"]), int(pick["chosen"]["min_leaf"])
    print(f"lowest: depth {int(pick['lowest']['depth'])}, min leaf {int(pick['lowest']['min_leaf'])} "
          f"({pick['lowest']['log_loss']:.4f}); chosen by the rule: depth {depth}, min leaf {min_leaf}")
    if (depth, min_leaf) != (BOOST_DEPTH, BOOST_MIN_LEAF):
        raise RuntimeError(f"boosting rule picks depth={depth}, min_leaf={min_leaf}, "
                           f"but config says {BOOST_DEPTH}, {BOOST_MIN_LEAF}")

    section("Gradient boosting: train vs validation, trees kept (PLAN §8)")
    rows = []
    for train_years, season in walk_forward_splits():
        tr, sc = data[data["Season"].isin(train_years)], data[data["Season"] == season]
        model = fit_boosting(tr, FULL_SET, depth, min_leaf)
        rows.append({"season": season, "iterations": model.n_iter_,
                     "train": log_loss(predict_proba_hda(model, tr, FULL_SET), tr["FTR"]),
                     "validation": log_loss(predict_proba_hda(model, sc, FULL_SET), sc["FTR"])})
    checks = pd.DataFrame(rows)
    checks["gap"] = checks["validation"] - checks["train"]
    checks.round(4).to_csv(TABLES / "boosting_train_vs_validation.csv", index=False)
    print(checks.round(4).to_string(index=False))

    section("Gradient boosting: other seeds (check only, LOG #26)")
    srows = []
    for seed in [RANDOM_SEED, 1, 2, 3]:
        s, pm = walk_forward(data, boosting_predictor(FULL_SET, depth, min_leaf, seed))
        if seed == RANDOM_SEED:
            per_match["Boosting"] = pm
        srows.append({"seed": seed, **{f"ll_{y}": v for y, v in zip(s["season"], s["log_loss"])}})
    seeds = pd.DataFrame(srows)
    seeds.round(4).to_csv(TABLES / "boosting_seeds.csv", index=False)
    print(seeds.round(4).to_string(index=False))

    section("Gradient boosting vs other models (paired bootstrap, 95% CI)")
    compare("Boosting", [lr_name, "Elo rule", "Pinnacle closing"], per_match, "boosting_comparisons")


def compare(name, others, per_match, table):
    """Bootstrap one model against others and flag a Pinnacle win.

    Args:
        name (str): Model key in ``per_match``.
        others (list[str]): Keys of the models to compare with.
        per_match (dict[str, pandas.DataFrame]): Per-match walk-forward
            results by model name, same matches in the same order.
        table (str): Output CSV name, without extension.

    Returns:
        None. Prints the comparisons, writes ``<table>.csv`` to
        ``outputs/tables/`` and prints a warning if the model beats
        ``"Pinnacle closing"`` on average.
    """
    crows = []
    for other in others:
        bt = paired_bootstrap(per_match[name]["loss"], per_match[other]["loss"])
        crows.append({"comparison": f"{name} minus {other}", **bt,
                      "seasons_better": seasons_better(per_match[name], per_match[other])})
    comps = pd.DataFrame(crows)
    comps.round(4).to_csv(TABLES / f"{table}.csv", index=False)
    print(comps.round(4).to_string(index=False))
    if "Pinnacle closing" in others and comps.loc[others.index("Pinnacle closing"), "mean_diff"] < 0:
        print(f"WARNING: {name} beats Pinnacle -- 'too good to be true' rule: check for a leak or bug")


def mlp_weights(layers, n_features):
    """Count an MLP's connection weights (biases excluded).

    Used as the simplicity key of the LOG #26 rule.

    Args:
        layers (tuple[int, ...]): Units in each hidden layer.
        n_features (int): Number of input features.

    Returns:
        int: Weights between consecutive layers, with 3 outputs.
    """
    sizes = [n_features, *layers, 3]
    return sum(a * b for a, b in zip(sizes, sizes[1:]))


def run_mlp(data, per_match, lr_name):
    """Tune, check and compare the MLP (LOG #26, #28–#30).

    Args:
        data (pandas.DataFrame): Matches with Elo, form and context
            features for the chosen window.
        per_match (dict[str, pandas.DataFrame]): Per-match walk-forward
            results by model name; must include ``lr_name``,
            ``"Boosting"``, ``"Elo rule"`` and ``"Pinnacle closing"``.
            Gains an ``"MLP"`` entry.
        lr_name (str): Key of the chosen logistic regression in
            ``per_match``.

    Returns:
        None. Prints the results and writes ``mlp_grid``,
        ``mlp_train_vs_validation``, ``mlp_seeds`` and
        ``mlp_comparisons`` CSVs to ``outputs/tables/``.

    Raises:
        RuntimeError: The selection rule picks a setting other than
            ``MLP_LAYERS``, ``MLP_ALPHA`` in ``config``.
    """
    section("MLP: validation curve (LOG #24, #26, #28, #29)")
    settings = [{"layers": l, "alpha": a} for l in MLP_LAYERS_GRID for a in MLP_ALPHA_GRID]
    curve = validation_curve(data, lambda layers, alpha: mlp_predictor(FULL_SET, layers, alpha), settings,
                             n_jobs=N_JOBS)
    curve.assign(layers=curve["layers"].astype(str)).round(4).to_csv(TABLES / "mlp_grid.csv", index=False)
    print(curve.assign(layers=curve["layers"].astype(str))
          .pivot(index="layers", columns="alpha", values="log_loss")
          .reindex([str(l) for l in MLP_LAYERS_GRID]).round(4).to_string())
    pick = choose_simplest(curve, lambda r: (mlp_weights(r["layers"], len(FULL_SET)), -r["alpha"]))
    layers, alpha = tuple(pick["chosen"]["layers"]), float(pick["chosen"]["alpha"])
    print(f"lowest: layers {pick['lowest']['layers']}, L2 {pick['lowest']['alpha']} "
          f"({pick['lowest']['log_loss']:.4f}); chosen by the rule: layers {layers}, L2 {alpha} "
          f"({pick['chosen']['log_loss']:.4f})")
    if (layers, alpha) != (MLP_LAYERS, MLP_ALPHA):
        raise RuntimeError(f"MLP rule picks layers={layers}, alpha={alpha}, "
                           f"but config says {MLP_LAYERS}, {MLP_ALPHA}")

    section("MLP: train vs validation, best epochs (PLAN §8)")
    rows = []
    for train_years, season in walk_forward_splits():
        tr, sc = data[data["Season"].isin(train_years)], data[data["Season"] == season]
        models = fit_mlp(tr, FULL_SET, layers, alpha)
        rows.append({"season": season, "best_epochs": " ".join(str(m[-1].best_epoch_) for m in models),
                     "train": log_loss(predict_mlp(models, tr, FULL_SET), tr["FTR"]),
                     "validation": log_loss(predict_mlp(models, sc, FULL_SET), sc["FTR"])})
    checks = pd.DataFrame(rows)
    checks["gap"] = checks["validation"] - checks["train"]
    checks.round(4).to_csv(TABLES / "mlp_train_vs_validation.csv", index=False)
    print(checks.round(4).to_string(index=False))

    section("MLP: other seed sets (check only; 5 seeds each, LOG #26)")
    first_seeds = [RANDOM_SEED, 100, 200, 300]
    runs = Parallel(n_jobs=N_JOBS)(delayed(walk_forward)(data, mlp_predictor(FULL_SET, layers, alpha, seed))
                                   for seed in first_seeds)
    per_match["MLP"] = runs[0][1]
    srows = [{"first_seed": seed, **{f"ll_{y}": v for y, v in zip(s["season"], s["log_loss"])}}
             for seed, (s, _) in zip(first_seeds, runs)]
    seeds = pd.DataFrame(srows)
    seeds.round(4).to_csv(TABLES / "mlp_seeds.csv", index=False)
    print(seeds.round(4).to_string(index=False))

    section("MLP vs other models (paired bootstrap, 95% CI)")
    compare("MLP", [lr_name, "Boosting", "Elo rule", "Pinnacle closing"], per_match, "mlp_comparisons")



def run_dixon_coles(df, per_match, lr_name):
    """Tune, check and compare Dixon-Coles (LOG #25, #31).

    Args:
        df (pandas.DataFrame): Validated matches from 2010-11 on; only
            scorelines, dates and teams are used.
        per_match (dict[str, pandas.DataFrame]): Per-match walk-forward
            results by model name; must include ``lr_name``,
            ``"Boosting"``, ``"MLP"``, ``"Elo rule"`` and
            ``"Pinnacle closing"``. Gains a ``"Dixon-Coles"`` entry.
        lr_name (str): Key of the chosen logistic regression in
            ``per_match``.

    Returns:
        None. Prints the results and writes ``dc_grid``,
        ``dc_penalty_sensitivity``, ``dc_train_vs_validation``,
        ``dc_hand_check`` and ``dc_comparisons`` CSVs to
        ``outputs/tables/``.

    Raises:
        RuntimeError: The best xi is the largest in ``XI_GRID`` or
            differs from ``DC_XI`` in ``config``.
    """
    section("Dixon-Coles: time decay xi (LOG #25)")
    curve = validation_curve(df, lambda xi: dixon_coles_predictor(xi), [{"xi": x} for x in XI_GRID],
                             n_jobs=N_JOBS)
    curve["half_life_days"] = np.where(curve["xi"] > 0, np.log(2) / curve["xi"].where(curve["xi"] > 0), np.inf)
    curve.round(4).to_csv(TABLES / "dc_grid.csv", index=False)
    print(curve.round(4).to_string(index=False))
    xi = float(curve.loc[curve["log_loss"].idxmin(), "xi"])
    if xi == max(XI_GRID):
        raise RuntimeError(f"best xi {xi} is on the edge of the grid: propose widening (LOG #25)")
    if xi != DC_XI:
        raise RuntimeError(f"best xi is {xi}, but config says {DC_XI}")
    print(f"chosen xi = {xi} (half-life {np.log(2) / xi:.0f} days)")

    section("Dixon-Coles: penalty strength (sensitivity only, LOG #25)")
    prow = []
    for pm_ in [PRIOR_MATCHES / 2, PRIOR_MATCHES, PRIOR_MATCHES * 2]:
        s, pm = walk_forward(df, dixon_coles_predictor(xi, pm_))
        if pm_ == PRIOR_MATCHES:
            per_match["Dixon-Coles"] = pm
        prow.append({"prior_matches": pm_, **{f"ll_{y}": v for y, v in zip(s["season"], s["log_loss"])}})
    pens = pd.DataFrame(prow)
    pens.round(4).to_csv(TABLES / "dc_penalty_sensitivity.csv", index=False)
    print(pens.round(4).to_string(index=False))

    section("Dixon-Coles: train vs validation, fitted values (PLAN §8)")
    rows = []
    val = per_match["Dixon-Coles"].groupby("Season")["loss"].mean()
    for train_years, season in walk_forward_splits():
        tr = df[df["Season"].isin(train_years)]
        history = DixonColesHistory(tr, xi, penalty_strength(tr))
        params = history.fit_before(tr["Date"].max() + pd.Timedelta(days=1))
        probs = history.predict_rows(params, tr.index)
        rows.append({"season": season, "home": params["home"], "rho": params["rho"],
                     "train": log_loss(probs, tr["FTR"]), "validation": val.loc[season]})
    checks = pd.DataFrame(rows)
    checks["gap"] = checks["validation"] - checks["train"]
    checks.round(4).to_csv(TABLES / "dc_train_vs_validation.csv", index=False)
    print(checks.round(4).to_string(index=False))

    section("Dixon-Coles: worked example for a hand-check")
    tr = df[df["Season"].isin(walk_forward_splits()[-1][0])]
    sc = df[df["Season"] == walk_forward_splits()[-1][1]]
    first = sc.sort_values("Date").iloc[[0]]
    history = DixonColesHistory(pd.concat([tr, sc]), xi, penalty_strength(tr))
    params = history.fit_before(first["Date"].iloc[0].normalize()
                                - pd.Timedelta(days=int(first["Date"].iloc[0].weekday())))
    pos = history.matches.index.get_indexer(first.index)
    hs, as_ = history.home_spell[pos][0], history.away_spell[pos][0]
    lam, nu = expected_goals(params, history.home_spell[pos], history.away_spell[pos])
    grid = scoreline_probs(lam[0], nu[0], params["rho"])
    probs = history.predict_rows(params, first.index)[0]
    example = pd.DataFrame([{
        "date": first["Date"].iloc[0].date(), "home": first["HomeTeam"].iloc[0], "away": first["AwayTeam"].iloc[0],
        "home_spell": history.spells[hs], "away_spell": history.spells[as_],
        "mu": params["mu"], "home_adv": params["home"], "rho": params["rho"],
        "att_home": params["att"][hs], "dfn_home": params["dfn"][hs],
        "att_away": params["att"][as_], "dfn_away": params["dfn"][as_],
        "lambda_home_goals": lam[0], "nu_away_goals": nu[0], "p_0_0": grid[0, 0], "p_1_1": grid[1, 1],
        "pH": probs[0], "pD": probs[1], "pA": probs[2]}])
    example.to_csv(TABLES / "dc_hand_check.csv", index=False)
    print(example.T.to_string(header=False))

    section("Dixon-Coles vs other models (paired bootstrap, 95% CI)")
    compare("Dixon-Coles", [lr_name, "Boosting", "MLP", "Elo rule", "Pinnacle closing"], per_match,
            "dc_comparisons")



def layer2_results(per_match, lr_name, n):
    """Write one results table for every model (walk-forward validation).

    Args:
        per_match (dict[str, pandas.DataFrame]): Per-match walk-forward
            results by model name, with ``Season``, ``FTR``, ``pH``,
            ``pD``, ``pA`` and ``loss``.
        lr_name (str): Key of the chosen logistic regression.
        n (int): Chosen form window, used in its label.

    Returns:
        None. Prints the table and writes ``layer2_results.csv`` to
        ``outputs/tables/``.
    """
    section("Layer 2 results: all models, walk-forward validation")
    names = [("Historical shares", "Historical shares"), ("Always home", "Always home"),
             ("Elo rule", "Elo rule"), ("LR Elo", "LR Elo"),
             (lr_name, f"LR Elo + form + context (N={n})"), ("Boosting", "Gradient boosting"),
             ("MLP", "MLP"), ("Dixon-Coles", "Dixon-Coles"), ("Pinnacle closing", "Pinnacle closing")]
    ref = per_match["Historical shares"].groupby("Season")["loss"].mean().mean()
    rows = []
    for key, label in names:
        pm = per_match[key]
        by_season = pm.groupby("Season")["loss"].mean()
        hit = pm[["pH", "pD", "pA"]].to_numpy().argmax(axis=1) == pm["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
        ll = by_season.mean()
        rows.append({"model": label, **{f"ll_{y}": by_season.loc[y] for y in VALIDATION_SEASONS}, "log_loss": ll,
                     "skill_vs_shares": skill_score(ll, ref) if np.isfinite(ll) else np.nan,
                     "accuracy": pd.Series(hit).groupby(pm["Season"].to_numpy()).mean().mean()})
    table = pd.DataFrame(rows)
    table.round(4).to_csv(TABLES / "layer2_results.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
