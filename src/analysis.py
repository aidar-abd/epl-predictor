"""Layer 4 helpers: learning curve, permutation importance, errors."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RANDOM_SEED, VALIDATION_SEASONS  # noqa: E402
from evaluate import match_log_loss, walk_forward  # noqa: E402


def last_seasons_predictor(predict, k: int | None):
    """Restrict a predictor's training matches to the latest seasons.

    Args:
        predict (Callable[[pandas.DataFrame, pandas.DataFrame],
            array-like]): Walk-forward predictor (training, scored).
        k (int | None): Number of latest training seasons kept; None
            keeps all.

    Returns:
        Callable[[pandas.DataFrame, pandas.DataFrame], array-like]: The
        same predictor, fitted on the last ``k`` training seasons only.
    """
    def wrapped(train: pd.DataFrame, score: pd.DataFrame) -> np.ndarray:
        """Fit on the last ``k`` training seasons; predict ``score``.

        Args:
            train (pandas.DataFrame): Training matches with ``Season``.
            score (pandas.DataFrame): Matches to predict.

        Returns:
            numpy.ndarray: Home/draw/away probabilities per match.

        Raises:
            ValueError: ``k`` is less than 1.
        """
        if k is None:
            return predict(train, score)
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        keep = sorted(train["Season"].unique())[-k:]
        return predict(train[train["Season"].isin(keep)], score)
    return wrapped


def learning_curve(df: pd.DataFrame, predict, sizes, score_seasons=VALIDATION_SEASONS) -> pd.DataFrame:
    """Score a predictor walk-forward for several training lengths.

    Only the training rows change; the feature columns (Elo, form)
    are taken from ``df`` as they are.

    Args:
        df (pandas.DataFrame): Matches with ``Season``, ``Date``,
            ``HomeTeam``, ``AwayTeam``, ``FTR`` and the features.
        predict (Callable[[pandas.DataFrame, pandas.DataFrame],
            array-like]): Walk-forward predictor (training, scored).
        sizes (Iterable[int | None]): Latest training seasons to keep;
            None means all.
        score_seasons (Iterable[int]): Start years of scored seasons.

    Returns:
        pandas.DataFrame: One row per size with ``train_seasons``
        (``"all"`` for None), ``ll_<year>`` per scored season and the
        unweighted mean ``log_loss``.
    """
    rows = []
    for k in sizes:
        summary, _ = walk_forward(df, last_seasons_predictor(predict, k), score_seasons)
        s = summary.set_index("season")
        rows.append({"train_seasons": "all" if k is None else k,
                     **{f"ll_{y}": s.loc[y, "log_loss"] for y in score_seasons},
                     "log_loss": s.loc["mean", "log_loss"]})
    return pd.DataFrame(rows)


def group_permutation_importance(predict_proba, score: pd.DataFrame, groups: dict, n_repeats: int = 10,
                                 seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Measure the rise in log loss when feature groups are shuffled.

    All columns of a group are shuffled with the same row order, so
    the group moves as one block.

    Args:
        predict_proba (Callable[[pandas.DataFrame], numpy.ndarray]):
            Fitted model returning home/draw/away probabilities.
        score (pandas.DataFrame): Scored matches with ``FTR`` and the
            feature columns; not modified.
        groups (dict[str, list[str]]): Column names per group.
        n_repeats (int): Shuffles per group.
        seed (int): Seed of the random shuffles.

    Returns:
        pandas.DataFrame: One row per group with ``columns`` (count),
        ``base_log_loss``, ``rise_mean`` and ``rise_sd`` (over repeats).
    """
    base = float(match_log_loss(predict_proba(score), score["FTR"]).mean())
    rng = np.random.default_rng(seed)
    rows = []
    for name, cols in groups.items():
        rises = []
        for _ in range(n_repeats):
            shuffled = score.copy()
            order = rng.permutation(len(score))
            shuffled[cols] = score[cols].to_numpy()[order]
            rises.append(float(match_log_loss(predict_proba(shuffled), score["FTR"]).mean()) - base)
        rows.append({"group": name, "columns": len(cols), "base_log_loss": base,
                     "rise_mean": float(np.mean(rises)), "rise_sd": float(np.std(rises, ddof=1))})
    return pd.DataFrame(rows)


OUTCOME_CODES = ["H", "D", "A"]
PROB_COLUMNS = ["pH", "pD", "pA"]


def season_start_big_clubs(data: pd.DataFrame, n_big: int = 6) -> pd.DataFrame:
    """Rank teams by their Elo rating at the start of each season.

    The start rating is the pre-match Elo of a team's first match of
    the season (LOG #43).

    Args:
        data (pandas.DataFrame): Matches with ``Season``, ``Date``,
            ``HomeTeam``, ``AwayTeam``, ``EloHome`` and ``EloAway``.
        n_big (int): Number of top-rated teams marked as big.

    Returns:
        pandas.DataFrame: One row per season and team with ``Elo``,
        ``rank`` (1 = highest; ties by first appearance) and ``big``.
    """
    home = data[["Season", "Date", "HomeTeam", "EloHome"]].set_axis(["Season", "Date", "Team", "Elo"], axis=1)
    away = data[["Season", "Date", "AwayTeam", "EloAway"]].set_axis(["Season", "Date", "Team", "Elo"], axis=1)
    long = pd.concat([home, away]).sort_values(["Season", "Date"], kind="stable")
    start = long.groupby(["Season", "Team"], sort=False).first().reset_index()[["Season", "Team", "Elo"]]
    start["rank"] = start.groupby("Season")["Elo"].rank(ascending=False, method="first").astype(int)
    start["big"] = start["rank"] <= n_big
    return start.sort_values(["Season", "rank"]).reset_index(drop=True)


def add_match_groups(per_match: pd.DataFrame, data: pd.DataFrame, big: pd.DataFrame) -> pd.DataFrame:
    """Label matches by promoted and big-club groups.

    Args:
        per_match (pandas.DataFrame): Per-match results with
            ``Season``, ``Date``, ``HomeTeam`` and ``AwayTeam``.
        data (pandas.DataFrame): Matches with those keys and the
            ``HomePromoted`` and ``AwayPromoted`` flags.
        big (pandas.DataFrame): Output of ``season_start_big_clubs``.

    Returns:
        pandas.DataFrame: ``per_match`` plus ``big_group`` (``"big vs
        big"``, ``"big vs small"`` or ``"small vs small"``) and
        ``promoted_group`` (``"promoted team involved"`` or
        ``"established only"``).

    Raises:
        ValueError: A match is not found in ``data``.
    """
    keys = ["Season", "Date", "HomeTeam", "AwayTeam"]
    out = per_match.merge(data[keys + ["HomePromoted", "AwayPromoted"]], on=keys, how="left", validate="m:1")
    if out[["HomePromoted", "AwayPromoted"]].isna().any().any():
        raise ValueError("some matches have no promoted flags")
    is_big = set(zip(big.loc[big["big"], "Season"], big.loc[big["big"], "Team"]))
    n_big = (out.apply(lambda r: (r["Season"], r["HomeTeam"]) in is_big, axis=1).astype(int)
             + out.apply(lambda r: (r["Season"], r["AwayTeam"]) in is_big, axis=1).astype(int))
    out["big_group"] = n_big.map({0: "small vs small", 1: "big vs small", 2: "big vs big"})
    promoted = (out["HomePromoted"] > 0) | (out["AwayPromoted"] > 0)
    out["promoted_group"] = np.where(promoted, "promoted team involved", "established only")
    return out.drop(columns=["HomePromoted", "AwayPromoted"])


def group_errors(per_match: dict, group_columns) -> pd.DataFrame:
    """Compute mean log loss per group for several models.

    Args:
        per_match (dict[str, pandas.DataFrame]): Per-match results by
            model name, with ``loss`` and the grouping columns.
        group_columns (Iterable[str]): Columns to group by, one at a
            time.

    Returns:
        pandas.DataFrame: One row per grouping, group value and model,
        with ``matches`` and ``log_loss``.
    """
    rows = []
    for col in group_columns:
        for name, pm in per_match.items():
            for value, g in pm.groupby(col, sort=True):
                rows.append({"grouping": col, "group": value, "model": name, "matches": len(g),
                             "log_loss": float(g["loss"].mean())})
    return pd.DataFrame(rows)


def most_confident_wrong(pm: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Return the wrongly picked matches with the highest log loss.

    Args:
        pm (pandas.DataFrame): Per-match results with ``pH``, ``pD``,
            ``pA``, ``FTR`` and ``loss``.
        k (int): Number of matches returned.

    Returns:
        pandas.DataFrame: Up to ``k`` rows where the top pick was wrong,
        highest loss first, with ``pick``, ``p_pick`` (its probability)
        and ``p_actual`` (probability given to the result) added.
    """
    probs = pm[PROB_COLUMNS].to_numpy()
    out = pm.copy()
    out["pick"] = np.array(OUTCOME_CODES)[probs.argmax(axis=1)]
    out["p_pick"] = probs.max(axis=1)
    out["p_actual"] = np.exp(-pm["loss"].to_numpy())
    wrong = out[out["pick"] != out["FTR"]]
    return wrong.sort_values("loss", ascending=False, kind="stable").head(k).reset_index(drop=True)


def calibration_table(pm: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Compare predicted probabilities with observed frequencies.

    Args:
        pm (pandas.DataFrame): Per-match results with ``pH``, ``pD``,
            ``pA`` and ``FTR``.
        n_bins (int): Equal-width probability bins from 0 to 1; a
            probability of exactly 1 goes in the top bin.

    Returns:
        pandas.DataFrame: One row per outcome and non-empty bin with
        ``bin_low``, ``bin_high``, ``matches``, ``mean_predicted`` and
        ``observed`` (share of those matches with that outcome).
    """
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for code, col in zip(OUTCOME_CODES, PROB_COLUMNS):
        p = pm[col].to_numpy()
        hit = (pm["FTR"] == code).to_numpy()
        bins = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
        for b in range(n_bins):
            m = bins == b
            if m.any():
                rows.append({"outcome": code, "bin_low": edges[b], "bin_high": edges[b + 1], "matches": int(m.sum()),
                             "mean_predicted": float(p[m].mean()), "observed": float(hit[m].mean())})
    return pd.DataFrame(rows)


def confusion_table(pm: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Cross-tabulate actual results against the model's top pick.

    Args:
        pm (pandas.DataFrame): Per-match results with ``pH``, ``pD``,
            ``pA`` and ``FTR``.

    Returns:
        tuple[pandas.DataFrame, float]: Counts with actual H/D/A as rows
        and predicted H/D/A as columns; and draw recall (share of real
        draws picked as draws), NaN if there are no draws.
    """
    pick = np.array(OUTCOME_CODES)[pm[PROB_COLUMNS].to_numpy().argmax(axis=1)]
    table = pd.crosstab(pd.Categorical(pm["FTR"], OUTCOME_CODES), pd.Categorical(pick, OUTCOME_CODES),
                        rownames=["actual"], colnames=["predicted"], dropna=False)
    n_draws = int((pm["FTR"] == "D").sum())
    recall = float(table.loc["D", "D"] / n_draws) if n_draws else float("nan")
    return table, recall
