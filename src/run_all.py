"""Rebuild every Layer 1 number and table: python src/run_all.py.

Writes CSVs to outputs/tables/; the test seasons are never loaded.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import bookmaker_probs, predict_always_home, predict_historical_shares  # noqa: E402
from config import (  # noqa: E402
    ELO_H, ELO_K, TABLES, TRAIN_SEASONS, VALIDATION_SEASONS, WARMUP_SEASONS, WINDOW_CANDIDATES,
)
from elo import H_GRID, K_GRID, compute_elo, predict_elo_rule  # noqa: E402
from evaluate import log_loss, paired_bootstrap, skill_score, walk_forward, walk_forward_splits  # noqa: E402
from features import CONTEXT_COLUMNS, ELO_COLUMNS, FORM_COLUMNS, build_features  # noqa: E402
from load_data import load_matches  # noqa: E402
from models import fit_logreg, logreg_predictor, predict_proba_hda  # noqa: E402

ELO_SET = ELO_COLUMNS
FULL_SET = ELO_COLUMNS + FORM_COLUMNS + CONTEXT_COLUMNS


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
    """Run Layer 1 end to end, print the results and write the tables.

    Args:
        None.

    Returns:
        None. Writes ``elo_grid``, ``window_choice``,
        ``layer1_results``, ``layer1_comparisons``,
        ``logreg_c_sensitivity``, ``logreg_train_vs_validation``,
        ``feature_correlations`` and ``logreg_weights`` CSVs to
        ``outputs/tables/``.
    """
    TABLES.mkdir(parents=True, exist_ok=True)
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
    pd.DataFrame([{"comparison": f"N={a} minus N={b}", **boot, "chosen_window": n}]).to_csv(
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


if __name__ == "__main__":
    main()
