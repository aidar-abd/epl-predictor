"""ML models: logistic regression, gradient boosting and a small MLP.

Predictors take (train, score) and return home/draw/away probabilities.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RANDOM_SEED  # noqa: E402
from evaluate import OUTCOMES  # noqa: E402

LOGREG_C = 1.0

# Gradient boosting (LOG #23, #26): fixed settings; depth and leaf size are tuned.
BOOST_LEARNING_RATE = 0.05
BOOST_MAX_ITER = 1000
BOOST_PATIENCE = 10
BOOST_DEPTH_GRID = [1, 2, 3, 4, 6]
BOOST_MIN_LEAF_GRID = [20, 50, 100]

# Small neural network (LOG #24, #26): fixed settings; layer sizes and L2 penalty are tuned.
MLP_MAX_EPOCHS = 2000
MLP_PATIENCE = 10  # epochs without a lower holdout log loss
MLP_HOLDOUT = 0.1  # random, result-stratified share of the training matches
MLP_N_SEEDS = 5  # predictions of this many seeds are averaged
MLP_LAYERS_GRID = [(1,), (2,), (4,), (8,), (16,), (32,), (16, 16)]  # (1), (2) added (LOG #29)
MLP_ALPHA_GRID = [0.001, 0.1, 1.0, 10.0]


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
    return _fit(make_logreg(c), train, features)


def _fit(model, train: pd.DataFrame, features: list[str]):
    """Check the training data, then fit a classifier on it.

    Args:
        model (sklearn.base.ClassifierMixin): Unfitted classifier or
            pipeline.
        train (pandas.DataFrame): Training matches with the feature
            columns and ``FTR``.
        features (list[str]): Feature column names.

    Returns:
        sklearn.base.ClassifierMixin: ``model``, fitted in place.

    Raises:
        ValueError: Missing or incomplete feature columns, or a result
            (H, D or A) absent from ``train``.
    """
    _check_training(train, features)
    return model.fit(train[features].to_numpy(float), train["FTR"].to_numpy())


def _check_training(train: pd.DataFrame, features: list[str]) -> None:
    """Stop if training data cannot be used to fit a model.

    Args:
        train (pandas.DataFrame): Training matches with the feature
            columns and ``FTR``.
        features (list[str]): Feature column names.

    Returns:
        None.

    Raises:
        ValueError: Missing or incomplete feature columns, or a result
            (H, D or A) absent from ``train``.
    """
    _check_features(train, features, "training data")
    if set(train["FTR"]) != set(OUTCOMES):
        raise ValueError("training data must contain home wins, draws and away wins")


def make_boosting(depth: int, min_leaf: int, seed: int = RANDOM_SEED):
    """Create an unfitted gradient boosting classifier.

    Learning rate, tree cap and early stopping are fixed (LOG #26).

    Args:
        depth (int): Maximum depth of each tree.
        min_leaf (int): Minimum training matches in each leaf.
        seed (int): Random seed for the early-stopping holdout.

    Returns:
        sklearn.ensemble.HistGradientBoostingClassifier: Unfitted model
        that stops early on a random, result-stratified 10% of the
        training matches.
    """
    # Early stopping holds out a random 10% of the training rows (stratified by result).
    return HistGradientBoostingClassifier(
        learning_rate=BOOST_LEARNING_RATE, max_iter=BOOST_MAX_ITER, max_depth=depth,
        min_samples_leaf=min_leaf, early_stopping=True, n_iter_no_change=BOOST_PATIENCE,
        scoring="loss", validation_fraction=0.1, random_state=seed)


def fit_boosting(train: pd.DataFrame, features: list[str], depth: int, min_leaf: int,
                 seed: int = RANDOM_SEED):
    """Fit gradient boosting on training matches.

    Args:
        train (pandas.DataFrame): Training matches with the feature
            columns and ``FTR``.
        features (list[str]): Feature column names.
        depth (int): Maximum depth of each tree.
        min_leaf (int): Minimum training matches in each leaf.
        seed (int): Random seed for the early-stopping holdout.

    Returns:
        sklearn.ensemble.HistGradientBoostingClassifier: The fitted
        model; ``n_iter_`` gives the boosting rounds kept.

    Raises:
        ValueError: Missing or incomplete feature columns, or a result
            (H, D or A) absent from ``train``.
    """
    return _fit(make_boosting(depth, min_leaf, seed), train, features)


def boosting_predictor(features: list[str], depth: int, min_leaf: int, seed: int = RANDOM_SEED):
    """Wrap gradient boosting as a walk-forward predictor.

    Args:
        features (list[str]): Feature column names.
        depth (int): Maximum depth of each tree.
        min_leaf (int): Minimum training matches in each leaf.
        seed (int): Random seed for the early-stopping holdout.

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
        return predict_proba_hda(fit_boosting(train, features, depth, min_leaf, seed), score, features)
    return predict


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




def make_mlp(layers: tuple[int, ...], alpha: float, seed: int = RANDOM_SEED) -> MLPClassifier:
    """Create an unfitted MLP for epoch-by-epoch training.

    Args:
        layers (tuple[int, ...]): Units in each hidden layer.
        alpha (float): L2 penalty on the weights.
        seed (int): Random seed for starting weights and shuffling.

    Returns:
        sklearn.neural_network.MLPClassifier: Unfitted network with the
        Adam optimiser and scikit-learn's early stopping off.
    """
    return MLPClassifier(hidden_layer_sizes=layers, alpha=alpha, solver="adam", random_state=seed)


def holdout_log_loss(model, x: np.ndarray, y: np.ndarray) -> float:
    """Return a classifier's mean log loss on held-out rows.

    Args:
        model (sklearn.base.ClassifierMixin): Fitted classifier with
            ``classes_`` sorted alphabetically (A, D, H).
        x (numpy.ndarray): Feature rows, already standardised.
        y (numpy.ndarray): Results (``"H"``, ``"D"`` or ``"A"``).

    Returns:
        float: Mean of −ln(probability given to the actual result);
        probabilities are clipped at 1e-15, so it is always finite.
    """
    p = np.clip(model.predict_proba(x), 1e-15, 1)
    return float(-np.mean(np.log(p[np.arange(len(y)), np.searchsorted(model.classes_, y)])))


def fit_one_mlp(train: pd.DataFrame, features: list[str], layers: tuple[int, ...], alpha: float,
                seed: int = RANDOM_SEED):
    """Fit one MLP with early stopping on holdout log loss (LOG #28).

    The scaler is fit on all training matches. A random, stratified
    ``MLP_HOLDOUT`` share is held out; training runs one epoch at a
    time and stops ``MLP_PATIENCE`` epochs after the lowest holdout
    log loss (or at ``MLP_MAX_EPOCHS``). That epoch's weights are kept.

    Args:
        train (pandas.DataFrame): Training matches with the feature
            columns and ``FTR``.
        features (list[str]): Feature column names.
        layers (tuple[int, ...]): Units in each hidden layer.
        alpha (float): L2 penalty on the weights.
        seed (int): Random seed for the holdout split, starting weights
            and shuffling.

    Returns:
        sklearn.pipeline.Pipeline: Fitted scaler and best-epoch MLP;
        the MLP carries ``holdout_losses_`` (one per epoch run) and
        ``best_epoch_`` (1-based).

    Raises:
        ValueError: Missing or incomplete feature columns, or a result
            (H, D or A) absent from ``train``.
    """
    _check_training(train, features)
    x, y = train[features].to_numpy(float), train["FTR"].to_numpy()
    scaler = StandardScaler().fit(x)
    x_fit, x_hold, y_fit, y_hold = train_test_split(
        scaler.transform(x), y, test_size=MLP_HOLDOUT, random_state=seed, stratify=y)
    mlp = make_mlp(layers, alpha, seed)
    classes = np.array(sorted(OUTCOMES))
    losses, best, best_epoch = [], None, 0
    for epoch in range(1, MLP_MAX_EPOCHS + 1):
        mlp.partial_fit(x_fit, y_fit, classes=classes)
        losses.append(holdout_log_loss(mlp, x_hold, y_hold))
        if best is None or losses[-1] < losses[best_epoch - 1]:
            best, best_epoch = copy.deepcopy(mlp), epoch
        elif epoch - best_epoch >= MLP_PATIENCE:
            break
    best.holdout_losses_ = losses
    best.best_epoch_ = best_epoch
    return make_pipeline(scaler, best)


def mlp_seeds(seed: int = RANDOM_SEED, n_seeds: int = MLP_N_SEEDS) -> list[int]:
    """Return the consecutive seeds of one MLP ensemble.

    Args:
        seed (int): First seed.
        n_seeds (int): Number of seeds.

    Returns:
        list[int]: ``seed``, ``seed + 1``, ..., ``seed + n_seeds - 1``.
    """
    return [seed + i for i in range(n_seeds)]


def fit_mlp(train: pd.DataFrame, features: list[str], layers: tuple[int, ...], alpha: float,
            seed: int = RANDOM_SEED, n_seeds: int = MLP_N_SEEDS) -> list:
    """Fit one MLP per seed on the same training matches.

    Args:
        train (pandas.DataFrame): Training matches with the feature
            columns and ``FTR``.
        features (list[str]): Feature column names.
        layers (tuple[int, ...]): Units in each hidden layer.
        alpha (float): L2 penalty on the weights.
        seed (int): First seed (see ``mlp_seeds``).
        n_seeds (int): Number of networks.

    Returns:
        list[sklearn.pipeline.Pipeline]: Fitted pipelines, one per seed.

    Raises:
        ValueError: Missing or incomplete feature columns, or a result
            (H, D or A) absent from ``train``.
    """
    return [fit_one_mlp(train, features, layers, alpha, s) for s in mlp_seeds(seed, n_seeds)]


def predict_mlp(models: list, score: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Average the home/draw/away probabilities of several MLPs.

    Args:
        models (list[sklearn.pipeline.Pipeline]): Output of ``fit_mlp``.
        score (pandas.DataFrame): Matches with the feature columns.
        features (list[str]): Feature column names, as used in fitting.

    Returns:
        numpy.ndarray: Shape (len(score), 3), columns home, draw, away.

    Raises:
        ValueError: Missing or incomplete feature columns.
    """
    return np.mean([predict_proba_hda(m, score, features) for m in models], axis=0)


def mlp_predictor(features: list[str], layers: tuple[int, ...], alpha: float,
                  seed: int = RANDOM_SEED, n_seeds: int = MLP_N_SEEDS):
    """Wrap a seed-averaged MLP as a walk-forward predictor.

    Args:
        features (list[str]): Feature column names.
        layers (tuple[int, ...]): Units in each hidden layer.
        alpha (float): L2 penalty on the weights.
        seed (int): First seed (see ``mlp_seeds``).
        n_seeds (int): Number of networks averaged.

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
        return predict_mlp(fit_mlp(train, features, layers, alpha, seed, n_seeds), score, features)
    return predict
