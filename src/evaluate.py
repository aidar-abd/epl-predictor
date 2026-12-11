"""Metrics, walk-forward validation, the paired bootstrap and tuning.

Probabilities are always an (n, 3) array in the order home, draw, away.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import N_BOOTSTRAP, RANDOM_SEED, TRAIN_SEASONS, VALIDATION_SEASONS  # noqa: E402

OUTCOMES = ["H", "D", "A"]


def outcome_index(ftr) -> np.ndarray:
    """Convert match results to column positions in a probability row.

    Args:
        ftr (Iterable[str]): Full-time results, each ``"H"``, ``"D"``
            or ``"A"``.

    Returns:
        numpy.ndarray: 0 for home win, 1 for draw, 2 for away win.

    Raises:
        ValueError: A result is not H, D or A.
    """
    ftr =pd.Series(ftr).reset_index(drop=True)
    unknown = sorted(set(ftr) - set(OUTCOMES))
    if unknown:
        raise ValueError(f"unknown results {unknown}; expected H, D or A")
    return ftr.map({o: i for i, o in enumerate(OUTCOMES)}).to_numpy()


def check_probs(probs, n_rows: int | None = None, atol: float = 1e-6) -> np.ndarray:
    """Validate home/draw/away probabilities.

    Args:
        probs (array-like): One row per match, columns home, draw, away.
        n_rows (int | None): Expected number of rows; None skips the
            row-count check.
        atol (float): Allowed distance of each row sum from 1.

    Returns:
        numpy.ndarray: The probabilities as a float array.

    Raises:
        ValueError: Wrong shape or row count, missing values, values
            outside 0 to 1, or a row that does not sum to 1.
    """
    p =np.asarray(probs, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"probabilities must have shape (n, 3), got {p.shape}")
    if n_rows is not None and len(p) != n_rows:
        raise ValueError(f"{len(p)} probability rows for {n_rows} matches")
    if np.isnan(p).any():
        raise ValueError("probabilities contain missing values")
    if (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must be between 0 and 1")
    sums = p.sum(axis=1)
    if not np.allclose(sums, 1, atol=atol):
        raise ValueError(f"probabilities must add up to 1; worst row sums to {sums[np.argmax(abs(sums - 1))]:.6f}")
    return p


def match_log_loss(probs, ftr) -> np.ndarray:
    """Return the log loss of each match.

    Args:
        probs (array-like): Home/draw/away probabilities, one row per
            match.
        ftr (Iterable[str]): Actual results: ``"H"``, ``"D"``, ``"A"``.

    Returns:
        numpy.ndarray: ``-ln`` of the probability given to the actual
        result; ``inf`` where that probability is 0.

    Raises:
        ValueError: Invalid probabilities or results.
    """
    y =outcome_index(ftr)
    p = check_probs(probs, len(y))
    with np.errstate(divide="ignore"):
        return -np.log(p[np.arange(len(y)), y])


def log_loss(probs, ftr) -> float:
    """Return the mean log loss over matches; lower is better.

    Args:
        probs (array-like): Home/draw/away probabilities, one row per
            match.
        ftr (Iterable[str]): Actual results: ``"H"``, ``"D"``, ``"A"``.

    Returns:
        float: Mean log loss; ``inf`` if any match got probability 0.

    Raises:
        ValueError: Invalid probabilities or results.
    """
    return float(match_log_loss(probs, ftr).mean())


def accuracy(probs, ftr) -> float:
    """Return the share of matches whose most likely result happened.

    Ties go to the first of home, draw, away.

    Args:
        probs (array-like): Home/draw/away probabilities, one row per
            match.
        ftr (Iterable[str]): Actual results: ``"H"``, ``"D"``, ``"A"``.

    Returns:
        float: Accuracy between 0 and 1.

    Raises:
        ValueError: Invalid probabilities or results.
    """
    y =outcome_index(ftr)
    p = check_probs(probs, len(y))
    return float((p.argmax(axis=1) == y).mean())


def skill_score(model_log_loss: float, reference_log_loss: float) -> float:
    """Return the relative improvement in log loss over a reference.

    Args:
        model_log_loss (float): Mean log loss of the model.
        reference_log_loss (float): Mean log loss of the reference,
            usually historical shares.

    Returns:
        float: ``1 - model / reference``; positive means better than
        the reference, 0 means equal.
    """
    return 1 - model_log_loss / reference_log_loss


def walk_forward_splits(score_seasons=VALIDATION_SEASONS, first_train_season: int = TRAIN_SEASONS[0]):
    """List walk-forward rounds: train on the past, score one season.

    Args:
        score_seasons (Iterable[int]): Start years of the seasons to
            score.
        first_train_season (int): Start year of the first training
            season.

    Returns:
        list[tuple[list[int], int]]: For each scored season, the
        training start years (``first_train_season`` up to the season
        before) and the scored start year.
    """
    return [(list(range(first_train_season, s)), s) for s in score_seasons]


def walk_forward(df: pd.DataFrame, predict, score_seasons=VALIDATION_SEASONS,
                 first_train_season: int = TRAIN_SEASONS[0]):
    """Score a predictor with walk-forward validation.

    Each round passes the predictor only the training seasons and the
    season being scored.

    Args:
        df (pandas.DataFrame): Matches with ``Season``, ``Date``,
            ``HomeTeam``, ``AwayTeam`` and ``FTR``.
        predict (Callable[[pandas.DataFrame, pandas.DataFrame],
            array-like]): Takes (training matches, matches to score) and
            returns home/draw/away probabilities for the latter.
        score_seasons (Iterable[int]): Start years of the seasons to
            score.
        first_train_season (int): Start year of the first training
            season.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame]: A summary with
        ``season``, ``matches``, ``log_loss`` and ``accuracy`` per
        scored season plus a ``"mean"`` row (unweighted mean over
        seasons, total matches); and one row per scored match with
        teams, result, ``pH``/``pD``/``pA`` and ``loss``.

    Raises:
        ValueError: A scored season has no matches, or the predictor
            returns invalid probabilities.
    """
    summary, per_match = [], []
    for train_years, season in walk_forward_splits(score_seasons, first_train_season):
        train = df[df["Season"].isin(train_years)]
        score = df[df["Season"] == season]
        if score.empty:
            raise ValueError(f"no matches to score in season {season}")
        probs = check_probs(predict(train, score), len(score))
        losses = match_log_loss(probs, score["FTR"])
        summary.append({"season": season, "matches": len(score), "log_loss": losses.mean(),
                        "accuracy": accuracy(probs, score["FTR"])})
        per_match.append(pd.DataFrame({"Season": season, "Date": score["Date"].to_numpy(),
                                       "HomeTeam": score["HomeTeam"].to_numpy(),
                                       "AwayTeam": score["AwayTeam"].to_numpy(),
                                       "FTR": score["FTR"].to_numpy(),
                                       "pH": probs[:, 0], "pD": probs[:, 1], "pA": probs[:, 2],
                                       "loss": losses}))
    summary.append({"season": "mean", "matches": sum(r["matches"] for r in summary),
                    "log_loss": float(np.mean([r["log_loss"] for r in summary])),
                    "accuracy": float(np.mean([r["accuracy"] for r in summary]))})
    return pd.DataFrame(summary), pd.concat(per_match, ignore_index=True)


def paired_bootstrap(loss_a, loss_b, n_boot: int = N_BOOTSTRAP, seed: int = RANDOM_SEED,
                     level: float = 0.95) -> dict:
    """Bootstrap a confidence interval for the mean difference in loss.

    Matches are resampled with replacement, keeping both models'
    losses for each match together (paired); percentile interval.

    Args:
        loss_a (array-like): Per-match losses of model A.
        loss_b (array-like): Per-match losses of model B, same matches
            in the same order.
        n_boot (int): Number of resamples.
        seed (int): Random seed, so results repeat exactly.
        level (float): Confidence level, e.g. 0.95.

    Returns:
        dict: ``mean_diff`` (mean of A minus B; negative means A is
        better), ``ci_low``, ``ci_high``, and ``includes_zero`` (bool).

    Raises:
        ValueError: Inputs are not 1-D, differ in length, are empty,
            or contain non-finite losses.
    """
    a, b =np.asarray(loss_a, dtype=float), np.asarray(loss_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("loss_a and loss_b must be 1-D arrays of the same, non-zero length")
    diff = a - b
    if not np.isfinite(diff).all():
        raise ValueError("losses must be finite to bootstrap their difference")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(means, [tail, 100 - tail])
    return {"mean_diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "includes_zero": bool(lo <= 0 <= hi)}


def validation_curve(df: pd.DataFrame, make_predictor, settings: list[dict],
                     score_seasons=VALIDATION_SEASONS, n_jobs: int = 1) -> pd.DataFrame:
    """Score every setting of a model with walk-forward validation.

    Args:
        df (pandas.DataFrame): Matches with features, ``Season``,
            ``Date``, ``HomeTeam``, ``AwayTeam`` and ``FTR``.
        make_predictor (Callable[..., Callable]): Takes one setting's
            values as keyword arguments and returns a walk-forward
            predictor.
        settings (list[dict]): Settings to try, each a dict of keyword
            arguments for ``make_predictor``.
        score_seasons (Iterable[int]): Start years of the seasons to
            score.
        n_jobs (int): Settings scored in parallel (joblib; -1 = all
            cores). Results do not depend on it.

    Returns:
        pandas.DataFrame: One row per setting, in the given order: the
        setting's values, ``ll_<season>`` for each scored season and
        ``log_loss`` (unweighted mean over seasons).

    Raises:
        ValueError: A scored season has no matches, or a predictor
            returns invalid probabilities.
    """
    summaries = Parallel(n_jobs=n_jobs)(
        delayed(walk_forward)(df, make_predictor(**setting), score_seasons) for setting in settings)
    rows = []
    for setting, (summary, _) in zip(settings, summaries):
        s = summary.set_index("season")["log_loss"]
        rows.append({**setting, **{f"ll_{y}": s.loc[y] for y in score_seasons}, "log_loss": s.loc["mean"]})
    return pd.DataFrame(rows)


def choose_simplest(curve: pd.DataFrame, simplicity_key, margin: float = 0.001) -> dict:
    """Pick the simplest setting within a margin of the best (LOG #26).

    Args:
        curve (pandas.DataFrame): Output of ``validation_curve``.
        simplicity_key (Callable[[dict], Any]): Sort key for one row as
            a dict; smaller means simpler.
        margin (float): Largest log loss above the lowest that still
            counts as a tie.

    Returns:
        dict: ``chosen``, the simplest row within ``margin`` of the
        lowest log loss, and ``lowest``, the row with the lowest log
        loss; each a dict of column values.

    Raises:
        ValueError: ``curve`` is empty.
    """
    if curve.empty:
        raise ValueError("no settings to choose from")
    best = curve["log_loss"].min()
    ranked = sorted(curve.to_dict("records"), key=simplicity_key)
    chosen = next(r for r in ranked if r["log_loss"] <= best + margin)
    lowest = curve.loc[curve["log_loss"].idxmin()].to_dict()
    return {"chosen": chosen, "lowest": lowest}
