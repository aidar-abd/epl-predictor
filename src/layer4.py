"""Layer 4: learning curve, permutation importance, test, errors.

Called from run_all.py; ``python src/layer4.py`` runs only this layer.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import (  # noqa: E402
    add_match_groups, calibration_table, confusion_table, group_errors, group_permutation_importance,
    learning_curve, most_confident_wrong, season_start_big_clubs,
)
from baselines import bookmaker_probs, predict_always_home, predict_historical_shares  # noqa: E402
from config import (  # noqa: E402
    BOOST_DEPTH, BOOST_MIN_LEAF, DC_XI, ELO_H, ELO_K, FIGURES, MLP_ALPHA, MLP_LAYERS,
    N_BOOTSTRAP, N_JOBS, RANDOM_SEED, TABLES, TEST_SEASONS, TRAIN_SEASONS, VALIDATION_SEASONS,
    WARMUP_SEASONS,
)
from dixon_coles import dixon_coles_predictor  # noqa: E402
from elo import compute_elo, predict_elo_rule  # noqa: E402
from evaluate import (  # noqa: E402
    accuracy, log_loss, match_log_loss, paired_bootstrap, skill_score, walk_forward, walk_forward_splits,
)
from figures import calibration_figure, error_heatmap_figure, learning_curve_figure, results_figure  # noqa: E402
from features import CONTEXT_COLUMNS, ELO_COLUMNS, FORM_COLUMNS, build_features  # noqa: E402
from load_data import load_matches  # noqa: E402
from models import (  # noqa: E402
    LOGREG_C, MLP_N_SEEDS, boosting_predictor, fit_logreg, logreg_predictor, mlp_predictor, predict_proba_hda,
)

FULL_SET = ELO_COLUMNS + FORM_COLUMNS + CONTEXT_COLUMNS
FEATURE_GROUPS = {"Elo": ELO_COLUMNS, "Form": FORM_COLUMNS, "Context": CONTEXT_COLUMNS}
CURVE_SIZES = [1, 2, 4, None]  # last k training seasons; None = all (LOG #42)
N_PERM_REPEATS = 10
N_WINDOW = 10  # chosen form window (LOG #20); run_all.py re-derives and checks it


def section(title):
    """Print a section heading.

    Args:
        title (str): Heading text.

    Returns:
        None.
    """
    print(f"\n=== {title} ===")


def run_learning_curve(data):
    """Run the LR and MLP learning curves on validation (LOG #42).

    Args:
        data (pandas.DataFrame): Pre-test matches with Elo, form and
            context features for the chosen window.

    Returns:
        pandas.DataFrame: ``model``, ``train_seasons``, ``ll_<year>``
        and ``log_loss``. Also writes ``learning_curve.csv`` and
        ``learning_curve.png``.
    """
    section("Learning curve: last k training seasons, walk-forward validation (LOG #42)")
    lr = learning_curve(data, logreg_predictor(FULL_SET), CURVE_SIZES)
    mlp_rows = Parallel(n_jobs=N_JOBS)(
        delayed(learning_curve)(data, mlp_predictor(FULL_SET, MLP_LAYERS, MLP_ALPHA), [k])
        for k in CURVE_SIZES)
    mlp = pd.concat(mlp_rows, ignore_index=True)
    table = pd.concat([lr.assign(model="LR"), mlp.assign(model="MLP")], ignore_index=True)
    table = table[["model", "train_seasons"] + [c for c in table.columns if c.startswith("ll_")] + ["log_loss"]]
    table.round(4).to_csv(TABLES / "learning_curve.csv", index=False)
    print(table.round(4).to_string(index=False))
    learning_curve_figure(table, FIGURES / "learning_curve.png")
    return table


def run_permutation_importance(data):
    """Run LR group permutation importance on validation (LOG #42).

    Args:
        data (pandas.DataFrame): Pre-test matches with Elo, form and
            context features for the chosen window.

    Returns:
        pandas.DataFrame: One row per feature group with ``columns``,
        mean ``rise_mean`` over seasons and ``rise_<year>``. Also writes
        ``permutation_importance.csv``.
    """
    section("Permutation importance: LR, feature groups, validation seasons (LOG #42)")
    rows = []
    for train_years, season in walk_forward_splits():
        tr, sc = data[data["Season"].isin(train_years)], data[data["Season"] == season]
        model = fit_logreg(tr, FULL_SET)
        imp = group_permutation_importance(lambda d: predict_proba_hda(model, d, FULL_SET), sc,
                                           FEATURE_GROUPS, N_PERM_REPEATS)
        rows.append(imp.assign(season=season))
    per_season = pd.concat(rows, ignore_index=True)
    mean = per_season.groupby("group", sort=False).agg(columns=("columns", "first"),
                                                       rise_mean=("rise_mean", "mean")).reset_index()
    wide = per_season.pivot(index="group", columns="season", values="rise_mean")
    wide.columns = [f"rise_{c}" for c in wide.columns]
    table = mean.join(wide, on="group")
    table.round(4).to_csv(TABLES / "permutation_importance.csv", index=False)
    print(table.round(4).to_string(index=False))
    return table


HEADLINE = "LR"  # headline model, fixed before the test seasons were opened (LOG #40)
TEST_MODELS = ["Historical shares", "Always home", "Elo rule", "LR", "Boosting", "MLP", "Dixon-Coles",
               "Average closing"]
PINNACLE = "Pinnacle closing"  # scored only where its odds exist (LOG #44)
TEST_COMPARISONS = [("LR", "Elo rule"), ("LR", "Average closing"), ("LR", "MLP")]
SUBSET_COMPARISONS = [("LR", PINNACLE), ("Average closing", PINNACLE)]
BOOKMAKERS = ["Average closing", PINNACLE]


def frozen_settings(n_window):
    """List the settings frozen before the test seasons are opened.

    Args:
        n_window (int): Chosen rolling form window.

    Returns:
        pandas.DataFrame: ``setting`` and ``value`` columns.
    """
    return pd.DataFrame([
        ("headline_model", "LR Elo + form + context"), ("elo_k", ELO_K), ("elo_h", ELO_H),
        ("form_window", n_window), ("logreg_c", LOGREG_C), ("boost_depth", BOOST_DEPTH),
        ("boost_min_leaf", BOOST_MIN_LEAF), ("mlp_layers", str(MLP_LAYERS)), ("mlp_alpha", MLP_ALPHA),
        ("mlp_n_seeds", MLP_N_SEEDS), ("dc_xi", DC_XI), ("random_seed", RANDOM_SEED),
        ("n_bootstrap", N_BOOTSTRAP), ("features", " ".join(FULL_SET)),
        ("test_seasons", " ".join(map(str, TEST_SEASONS))), ("protocol", "walk-forward (LOG #41)"),
        ("benchmark", "average closing odds; Pinnacle on matches with odds (LOG #44)"),
    ], columns=["setting", "value"])


def predictors_for_test():
    """Build the walk-forward predictors scored on the test seasons.

    Args:
        None.

    Returns:
        dict[str, Callable[[pandas.DataFrame, pandas.DataFrame],
        numpy.ndarray]]: Predictor per name in ``TEST_MODELS``, with the
        frozen ``config`` settings.
    """
    return {"Historical shares": predict_historical_shares, "Always home": predict_always_home,
            "Elo rule": predict_elo_rule, "LR": logreg_predictor(FULL_SET),
            "Boosting": boosting_predictor(FULL_SET, BOOST_DEPTH, BOOST_MIN_LEAF),
            "MLP": mlp_predictor(FULL_SET, MLP_LAYERS, MLP_ALPHA),
            "Dixon-Coles": dixon_coles_predictor(DC_XI),
            "Average closing": lambda tr, sc: bookmaker_probs(sc, "AvgC")}


def results_table(per_match, seasons, reference="Historical shares"):
    """Summarise per-match results into one row per model.

    Args:
        per_match (dict[str, pandas.DataFrame]): Per-match results by
            model name, with ``Season``, ``FTR``, ``pH``, ``pD``, ``pA``
            and ``loss``.
        seasons (Iterable[int]): Start years of the scored seasons.
        reference (str): Model whose log loss is the skill reference.

    Returns:
        pandas.DataFrame: ``model``, ``matches``, ``ll_<year>``,
        unweighted mean ``log_loss``, ``skill_vs_shares`` (NaN if
        infinite) and mean per-season ``accuracy``.
    """
    ref = per_match[reference].groupby("Season")["loss"].mean().mean()
    rows = []
    for name, pm in per_match.items():
        by_season = pm.groupby("Season")["loss"].mean()
        ll = by_season.mean()
        acc = pm.groupby("Season").apply(lambda g: accuracy(g[["pH", "pD", "pA"]].to_numpy(), g["FTR"]),
                                         include_groups=False).mean()
        rows.append({"model": name, "matches": len(pm), **{f"ll_{y}": by_season.loc[y] for y in seasons},
                     "log_loss": ll, "skill_vs_shares": skill_score(ll, ref) if np.isfinite(ll) else np.nan,
                     "accuracy": acc})
    return pd.DataFrame(rows)


def bootstrap_rows(per_match, pairs):
    """Bootstrap the log-loss difference for pairs of models.

    Args:
        per_match (dict[str, pandas.DataFrame]): Per-match results by
            model name, same matches in the same order.
        pairs (Iterable[tuple[str, str]]): (a, b) pairs; differences are
            a minus b.

    Returns:
        list[dict]: Per pair, ``comparison``, ``matches``, the
        ``paired_bootstrap`` fields and ``seasons_a_better``.
    """
    rows = []
    for a, b in pairs:
        bt = paired_bootstrap(per_match[a]["loss"], per_match[b]["loss"])
        la, lb = (per_match[x].groupby("Season")["loss"].mean() for x in (a, b))
        rows.append({"comparison": f"{a} minus {b}", "matches": len(per_match[a]), **bt,
                     "seasons_a_better": int((la < lb).sum())})
    return rows


def too_good(table, benchmark):
    """List models with lower log loss than a bookmaker benchmark.

    Args:
        table (pandas.DataFrame): Output of ``results_table``.
        benchmark (str): Model name of the benchmark row.

    Returns:
        list[str]: Non-bookmaker models that beat the benchmark; empty
        if none.
    """
    bench = table.set_index("model").loc[benchmark, "log_loss"]
    return list(table[(table["log_loss"] < bench) & ~table["model"].isin(BOOKMAKERS)]["model"])


def run_test(df_all, data_all):
    """Score every model once on the test seasons (LOG #40, #41, #44).

    Average closing odds are scored on all test matches; Pinnacle and
    every model are also scored on the matches with Pinnacle odds.

    Args:
        df_all (pandas.DataFrame): All matches, test seasons included
            (used by Dixon-Coles).
        data_all (pandas.DataFrame): The same matches with Elo, form and
            context features.

    Returns:
        tuple[dict[str, pandas.DataFrame], dict[str, pandas.DataFrame]]:
        Per-match test results by model; and the same restricted to the
        Pinnacle subset, with a ``"Pinnacle closing"`` entry. Also
        writes ``test_results``, ``test_results_pinnacle_subset``,
        ``test_comparisons``, ``logreg_train_vs_test`` and
        ``test_predictions`` CSVs, and the ``test_results`` figure.

    Raises:
        RuntimeError: Models scored different numbers of matches, or a
            model beats a bookmaker benchmark (too good to be true).
    """
    section("FINAL TEST: 2024-25 and 2025-26, frozen settings (LOG #40, #41, #44)")
    per_match = {}
    preds = predictors_for_test()
    for name in TEST_MODELS:
        d = df_all if name == "Dixon-Coles" else data_all
        _, per_match[name] = walk_forward(d, preds[name], score_seasons=TEST_SEASONS)
    n_matches = {k: len(v) for k, v in per_match.items()}
    if len(set(n_matches.values())) != 1:
        raise RuntimeError(f"models scored different numbers of matches: {n_matches}")
    table = results_table(per_match, TEST_SEASONS)
    table.round(4).to_csv(TABLES / "test_results.csv", index=False)
    print(table.round(4).to_string(index=False))

    section("Pinnacle subset: test matches with Pinnacle closing odds (LOG #44)")
    test = data_all[data_all["Season"].isin(TEST_SEASONS)]
    pin = bookmaker_probs(test, "PSC")
    has = ~np.isnan(pin).any(axis=1)
    print(f"{int(has.sum())} of {len(test)} test matches have Pinnacle odds "
          f"(missing by season: {test.loc[~has, 'Season'].value_counts().sort_index().to_dict()})")
    subset = {name: pm[has].reset_index(drop=True) for name, pm in per_match.items()}
    pm_pin = subset["LR"][["Season", "Date", "HomeTeam", "AwayTeam", "FTR"]].copy()
    pm_pin[["pH", "pD", "pA"]] = pin[has]
    pm_pin["loss"] = match_log_loss(pin[has], pm_pin["FTR"])
    subset[PINNACLE] = pm_pin
    sub_table = results_table(subset, TEST_SEASONS)
    sub_table.round(4).to_csv(TABLES / "test_results_pinnacle_subset.csv", index=False)
    print(sub_table.round(4).to_string(index=False))

    section("Test comparisons (paired bootstrap, 95% CI; negative = first is better)")
    comps = pd.DataFrame(bootstrap_rows(per_match, TEST_COMPARISONS) + bootstrap_rows(subset, SUBSET_COMPARISONS))
    comps.round(4).to_csv(TABLES / "test_comparisons.csv", index=False)
    print(comps.round(4).to_string(index=False))
    results_figure(table.round(4), comps.round(4), FIGURES / "test_results.png")

    flagged = too_good(table, "Average closing") + too_good(sub_table, PINNACLE)
    if flagged:
        raise RuntimeError(f"TOO GOOD TO BE TRUE: {sorted(set(flagged))} beat the bookmakers on the test set; "
                           "check for leakage before going on")
    print("Too-good-to-be-true check: no model beats average closing odds (760) or Pinnacle (subset).")

    section("LR train vs test log loss (overfitting check, PLAN §8)")
    rows = []
    for train_years, season in walk_forward_splits(TEST_SEASONS):
        tr, sc = data_all[data_all["Season"].isin(train_years)], data_all[data_all["Season"] == season]
        model = fit_logreg(tr, FULL_SET)
        rows.append({"season": season, "train": log_loss(predict_proba_hda(model, tr, FULL_SET), tr["FTR"]),
                     "test": log_loss(predict_proba_hda(model, sc, FULL_SET), sc["FTR"])})
    gap = pd.DataFrame(rows)
    gap["gap"] = gap["test"] - gap["train"]
    gap.round(4).to_csv(TABLES / "logreg_train_vs_test.csv", index=False)
    print(gap.round(4).to_string(index=False))

    long = pd.concat([pm.assign(model=name) for name, pm in per_match.items()] + [pm_pin.assign(model=PINNACLE)],
                     ignore_index=True)
    long.round(6).to_csv(TABLES / "test_predictions.csv", index=False)  # 6 dp: byte-stable across runs
    return per_match, subset


HEATMAP_MODELS = ["Elo rule", "LR", "MLP", "Boosting", "Dixon-Coles", "Average closing"]
GROUP_MODELS = ["Historical shares", "Elo rule", "LR", "MLP", "Dixon-Coles", "Average closing"]
NOTES_FILE = Path(__file__).resolve().parents[1] / "data" / "notes" / "test_worst_lr_notes.csv"  # hand-written, sourced
N_BIG = 6  # big clubs: top 6 by Elo at the start of the season (LOG #43)


def run_error_analysis(per_match, data_all):
    """Run the test-season error analysis (LOG #43).

    Args:
        per_match (dict[str, pandas.DataFrame]): Per-match test results
            by model name, from ``run_test``.
        data_all (pandas.DataFrame): All matches with Elo and context
            features and the goals columns.

    Returns:
        None. Writes ``big_clubs``, ``test_errors_by_group``,
        ``test_worst_lr``, ``error_heatmap_summary``,
        ``test_calibration_lr``, ``test_confusion_*`` and
        ``test_draws_and_spread`` CSVs, and the heatmap and calibration
        figures.
    """
    section("Big clubs: top 6 by Elo at season start (LOG #43)")
    big = season_start_big_clubs(data_all[data_all["Season"].isin(TEST_SEASONS)], N_BIG)
    big.round(1).to_csv(TABLES / "big_clubs.csv", index=False)
    for season, g in big[big["big"]].groupby("Season"):
        print(season, ", ".join(g["Team"]))

    section("Errors by group: log loss on the test seasons")
    grouped = {name: add_match_groups(per_match[name], data_all, big) for name in GROUP_MODELS}
    errors = group_errors(grouped, ["Season", "promoted_group", "big_group"])
    wide = errors.pivot_table(index=["grouping", "group", "matches"], columns="model", values="log_loss",
                              sort=False)[GROUP_MODELS].reset_index()
    wide["LR_minus_bookmaker"] = wide["LR"] - wide["Average closing"]
    wide.round(4).to_csv(TABLES / "test_errors_by_group.csv", index=False)
    print(wide.round(4).to_string(index=False))

    section("LR: 10 most confidently wrong test matches")
    worst = most_confident_wrong(per_match["LR"], 10)
    keys = ["Season", "Date", "HomeTeam", "AwayTeam"]
    goals = data_all[keys + ["FTHG", "FTAG"]]
    worst = worst.merge(goals, on=keys, how="left")
    worst["score"] = worst["FTHG"].astype(int).astype(str) + "-" + worst["FTAG"].astype(int).astype(str)
    bm = per_match["Average closing"].set_index(keys)
    worst["bookmaker_p_actual"] = [float(np.exp(-bm.loc[tuple(r[k] for k in keys), "loss"]))
                                   for _, r in worst.iterrows()]
    cols = ["Date", "HomeTeam", "AwayTeam", "score", "FTR", "pick", "p_pick", "p_actual", "bookmaker_p_actual", "loss"]
    worst = worst[cols]
    worst["Date"] = pd.to_datetime(worst["Date"]).dt.strftime("%Y-%m-%d")
    notes = pd.read_csv(NOTES_FILE, dtype=str)
    worst = worst.merge(notes, on=["Date", "HomeTeam", "AwayTeam"], how="left", validate="1:1")
    if worst["what_happened"].isna().any():
        print("WARNING: no note for", worst.loc[worst["what_happened"].isna(), ["Date", "HomeTeam"]].values.tolist())
    worst.round(3).to_csv(TABLES / "test_worst_lr.csv", index=False)
    print(worst.drop(columns=["what_happened", "source"]).round(3).to_string(index=False))

    section("Error heatmap: models x test matches (PLAN §8)")
    losses = pd.DataFrame({name: per_match[name]["loss"].to_numpy() for name in HEATMAP_MODELS})
    error_heatmap_figure(losses, FIGURES / "error_heatmap.png")
    corr = losses.corr()
    pairs = [corr.iloc[i, j] for i in range(len(corr)) for j in range(i + 1, len(corr))]
    hardest = losses.mean(axis=1).sort_values().index[-len(losses) // 10:]
    summary = pd.DataFrame([{"mean_pairwise_loss_correlation": float(np.mean(pairs)),
                             "min_pairwise_loss_correlation": float(np.min(pairs)),
                             "hardest_10pct_matches": len(hardest),
                             "hardest_10pct_share_of_total_loss_LR": float(losses.loc[hardest, "LR"].sum()
                                                                            / losses["LR"].sum())}])
    summary.round(4).to_csv(TABLES / "error_heatmap_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))

    section("LR calibration, prediction spread, confusion matrix (PLAN §7)")
    calib = calibration_table(per_match["LR"])
    calib.round(4).to_csv(TABLES / "test_calibration_lr.csv", index=False)
    calibration_figure(calib, per_match["LR"], FIGURES / "calibration_lr.png")
    print(calib.round(3).to_string(index=False))
    rows = []
    for name in ["LR", "Average closing"]:
        conf, recall = confusion_table(per_match[name])
        conf.to_csv(TABLES / f"test_confusion_{'lr' if name == 'LR' else 'bookmaker'}.csv")
        print(f"{name} (rows actual, columns predicted):")
        print(conf.to_string())
        spread = per_match[name][["pH", "pD", "pA"]]
        rows.append({"model": name, "draw_recall": recall, "draws": int((per_match[name]["FTR"] == "D").sum()),
                     "max_pD": float(spread["pD"].max()), "mean_pD": float(spread["pD"].mean()),
                     "share_pick_over_60pct": float((spread.max(axis=1) > 0.6).mean())})
    spread_table = pd.DataFrame(rows)
    spread_table.round(4).to_csv(TABLES / "test_draws_and_spread.csv", index=False)
    print(spread_table.round(4).to_string(index=False))


def all_data(n_window=N_WINDOW):
    """Write the frozen settings, then load every season incl. test.

    Args:
        n_window (int): Rolling form window for the features.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame]: All matches from the
        first warm-up season to the last test season; and the same with
        Elo, form and context features. Writes ``test_settings.csv``
        before loading.
    """
    frozen_settings(n_window).to_csv(TABLES / "test_settings.csv", index=False)
    years = WARMUP_SEASONS + sorted(set(TRAIN_SEASONS) | set(VALIDATION_SEASONS) | set(TEST_SEASONS))
    df = load_matches(years, allow_test=True)
    return df, df.join(compute_elo(df, ELO_K, ELO_H)).join(build_features(df, n_window))


def validation_data():
    """Load the pre-test seasons and build their features.

    Args:
        None.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame]: Matches from the
        first warm-up season to the last validation season; and the same
        with Elo, form and context features (window ``N_WINDOW``).
    """
    years = WARMUP_SEASONS + sorted(set(TRAIN_SEASONS) | set(VALIDATION_SEASONS))
    df = load_matches(years)
    return df, df.join(compute_elo(df, ELO_K, ELO_H)).join(build_features(df, N_WINDOW))


def check_same_history(data, data_all):
    """Check that adding the test seasons changes no earlier feature.

    Args:
        data (pandas.DataFrame): Pre-test matches with features, built
            without the test seasons.
        data_all (pandas.DataFrame): All matches with features, built
            with the test seasons.

    Returns:
        None. Prints the number of identical rows.

    Raises:
        AssertionError: A pre-test feature or result differs.
    """
    cols = ELO_COLUMNS + FORM_COLUMNS + CONTEXT_COLUMNS + ["FTR"]
    old = data[cols].reset_index(drop=True)
    new = data_all.loc[data_all["Season"] < min(TEST_SEASONS), cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(old, new, check_exact=True)
    print(f"No look-ahead: {len(old)} pre-test rows identical with and without the test seasons.")


def run_validation_checks(data):
    """Run the learning curve and permutation importance.

    Args:
        data (pandas.DataFrame): Pre-test matches with Elo, form and
            context features for the chosen window.

    Returns:
        None. Writes the tables and figure of both checks.
    """
    run_learning_curve(data)
    run_permutation_importance(data)


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    _, data = validation_data()
    run_validation_checks(data)
    df_all, data_all = all_data()
    check_same_history(data, data_all)
    per_match, _ = run_test(df_all, data_all)
    run_error_analysis(per_match, data_all)
