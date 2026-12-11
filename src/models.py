"""ML models. Layer 1: multinomial logistic regression (LOG #19).

Predictors take (train, score) and return home/draw/away probabilities.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import OUTCOMES  # noqa: E402

LOGREG_C = 1.0


def make_logreg(c: float = LOGREG_C):
    """Create an unfitted standardise-then-logistic-regression pipeline.

    Args:
        c (float): Inverse regularisation strength (C); passed to
            scikit-learn as ``alpha = 1 / c``.

    Returns:
        sklearn.pipeline.Pipeline: ``StandardScaler`` followed by a
        multinomial ``LogisticRegression``.
    """
    # scikit-learn 1.10 renamed C to alpha = 1 / C (same model).
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / c, max_iter=2000))


def _check_features(df: pd.DataFrame, features: list[str], what: str) -> None:
    """Stop if feature columns are missing or contain missing values.

    Args:
        df (pandas.DataFrame): Matches to check.
        features (list[str]): Feature column names.
        what (str): Label for the error message, e.g. "training data".

    Returns:
        None.

    Raises:
        ValueError: A column is absent or has missing values.
    """
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"{what}: missing feature columns {missing}")
    nan_cols = df[features].columns[df[features].isna().any()].tolist()
    if nan_cols:
        raise ValueError(f"{what}: missing values in {nan_cols}")


def fit_logreg(train: pd.DataFrame, features: list[str], c: float = LOGREG_C):
    """Fit logistic regression on training matches.

    Args:
        train (pandas.DataFrame): Training matches with the feature
            columns and ``FTR``.
        features (list[str]): Feature column names.
        c (float): Inverse regularisation strength (C).

    Returns:
        sklearn.pipeline.Pipeline: The fitted pipeline; the scaler's
        mean and spread come from ``train`` only.

    Raises:
        ValueError: Missing or incomplete feature columns, or a result
            (H, D or A) absent from ``train``.
    """
    _check_features(train, features, "training data")
    if set(train["FTR"]) != set(OUTCOMES):
        raise ValueError("training data must contain home wins, draws and away wins")
    return make_logreg(c).fit(train[features].to_numpy(float), train["FTR"].to_numpy())


def predict_proba_hda(model, score: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Predict home/draw/away probabilities with a fitted model.

    Args:
        model (sklearn.pipeline.Pipeline): Output of ``fit_logreg``.
        score (pandas.DataFrame): Matches with the feature columns.
        features (list[str]): Feature column names, as used in fitting.

    Returns:
        numpy.ndarray: Shape (len(score), 3), columns home, draw, away
        (reordered from scikit-learn's alphabetical A, D, H).

    Raises:
        ValueError: Missing or incomplete feature columns.
    """
    _check_features(score, features, "data to predict")
    probs = model.predict_proba(score[features].to_numpy(float))
    order = [list(model.classes_).index(o) for o in OUTCOMES]  # classes_ are sorted A, D, H
    return probs[:, order]


def logreg_predictor(features: list[str], c: float = LOGREG_C):
    """Wrap logistic regression as a walk-forward predictor.

    Args:
        features (list[str]): Feature column names.
        c (float): Inverse regularisation strength (C).

    Returns:
        Callable[[pandas.DataFrame, pandas.DataFrame], numpy.ndarray]:
        Fits on the first table (training) and returns home/draw/away
        probabilities for the second.
    """
    def predict(train: pd.DataFrame, score: pd.DataFrame) -> np.ndarray:
        """Fit on ``train`` and predict ``score``.

        Args:
            train (pandas.DataFrame): Training matches.
            score (pandas.DataFrame): Matches to predict.

        Returns:
            numpy.ndarray: Home/draw/away probabilities per match.
        """
        return predict_proba_hda(fit_logreg(train, features, c), score, features)
    return predict
