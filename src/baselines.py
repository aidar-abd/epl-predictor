"""Non-AI baselines (historical shares, always home) and bookmaker odds.

Predictors take (train, score) and return home/draw/away probabilities.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import OUTCOMES, outcome_index  # noqa: E402


def historical_shares(train: pd.DataFrame) -> np.ndarray:
    """Return the share of home wins, draws and away wins.

    Args:
        train (pandas.DataFrame): Training matches with ``FTR``.

    Returns:
        numpy.ndarray: Three shares (home, draw, away) summing to 1.

    Raises:
        ValueError: No training matches, or an unknown result.
    """
    if train.empty:
        raise ValueError("no training matches to compute shares from")
    y = outcome_index(train["FTR"])
    return np.bincount(y, minlength=3) / len(y)


def predict_historical_shares(train: pd.DataFrame, score: pd.DataFrame) -> np.ndarray:
    """Predict the training-set result shares for every match.

    Args:
        train (pandas.DataFrame): Training matches with ``FTR``.
        score (pandas.DataFrame): Matches to predict; only their number
            is used.

    Returns:
        numpy.ndarray: Shape (len(score), 3); every row is the same.

    Raises:
        ValueError: No training matches, or an unknown result.
    """
    return np.tile(historical_shares(train), (len(score), 1))


def predict_always_home(train: pd.DataFrame, score: pd.DataFrame) -> np.ndarray:
    """Predict a certain home win for every match.

    Its log loss is infinite whenever the home team does not win, so
    it is reported by accuracy only (LOG #12).

    Args:
        train (pandas.DataFrame): Ignored; kept for the walk-forward
            signature.
        score (pandas.DataFrame): Matches to predict; only their number
            is used.

    Returns:
        numpy.ndarray: Shape (len(score), 3); every row is [1, 0, 0].
    """
    return np.tile([1.0, 0.0, 0.0], (len(score), 1))


def odds_to_probs(odds) -> np.ndarray:
    """Convert decimal odds to probabilities with the margin removed.

    Uses the proportional method: 1/odds, divided by the row sum.

    Args:
        odds (array-like): Decimal odds, columns home, draw, away.

    Returns:
        numpy.ndarray: Probabilities summing to 1 per row; rows with
        any missing odds are all NaN.

    Raises:
        ValueError: Wrong shape, or odds of 1 or less in a complete row.
    """
    o =np.asarray(odds, dtype=float)
    if o.ndim != 2 or o.shape[1] != 3:
        raise ValueError(f"odds must have shape (n, 3), got {o.shape}")
    valid = ~np.isnan(o).any(axis=1)
    if (o[valid] <= 1).any():
        raise ValueError("decimal odds must be greater than 1")
    inv = 1 / o
    return inv / inv.sum(axis=1, keepdims=True)


def bookmaker_probs(df: pd.DataFrame, prefix: str = "PSC") -> np.ndarray | None:
    """Turn a bookmaker's odds columns into match probabilities.

    Args:
        df (pandas.DataFrame): Matches with ``{prefix}H``, ``{prefix}D``
            and ``{prefix}A`` odds columns.
        prefix (str): Odds column prefix: ``"PSC"`` is Pinnacle closing,
            ``"AvgC"`` the market average closing.

    Returns:
        numpy.ndarray | None: Probabilities, one row per match, NaN
        rows where odds are missing (with a warning); None, with a
        warning, if any of the columns is absent.

    Raises:
        ValueError: Odds of 1 or less.
    """
    cols =[f"{prefix}{o}" for o in OUTCOMES]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        warnings.warn(f"odds columns {missing} not found; bookmaker benchmark skipped")
        return None
    probs = odds_to_probs(df[cols])
    n_missing = int(np.isnan(probs).any(axis=1).sum())
    if n_missing:
        warnings.warn(f"{n_missing} of {len(df)} matches have no {prefix} odds; their rows are NaN")
    return probs


def bookmaker_margin(df: pd.DataFrame, prefix: str = "PSC") -> pd.Series:
    """Return the bookmaker margin (overround) of each match.

    Args:
        df (pandas.DataFrame): Matches with ``{prefix}H/D/A`` odds.
        prefix (str): Odds column prefix, e.g. ``"PSC"``.

    Returns:
        pandas.Series: Sum of 1/odds minus 1 (0.03 = 3% margin); NaN
        where odds are missing.
    """
    cols =[f"{prefix}{o}" for o in OUTCOMES]
    return (1 / df[cols]).sum(axis=1) - 1
