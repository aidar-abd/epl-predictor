"""Elo ratings (plain, results only) and the Elo rule baseline.

Every match gets both teams' ratings from before kickoff.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import historical_shares  # noqa: E402
from config import WARMUP_SEASONS  # noqa: E402
from features import check_history  # noqa: E402

START_RATING = 1500.0
SEASON_PULL_BACK = 1 / 3  # share of the gap to the average removed each summer
RESULT_SCORE = {"H": 1.0, "D": 0.5, "A": 0.0}

# Settings tried when tuning (LOG #9).
K_GRID = [10, 15, 20, 25, 30, 40, 50, 60, 80]  # 50-80 added (LOG #13)
H_GRID = [0, 25, 50, 75, 100]


def expected_home_score(r_home, r_away, home_advantage):
    """Return the home team's expected score from Elo ratings.

    Args:
        r_home (float | array-like): Home team rating(s) before the
            match.
        r_away (float | array-like): Away team rating(s) before the
            match.
        home_advantage (float): Rating points added to the home team
            (H).

    Returns:
        numpy.ndarray: Expected home score between 0 and 1 (win = 1,
        draw = 0.5); 0-dimensional for scalar inputs.
    """
    return 1 / (1 + 10 ** ((np.asarray(r_away) - (np.asarray(r_home) + home_advantage)) / 400))


def elo_update(r_home: float, r_away: float, result: str, k: float, home_advantage: float):
    """Update both ratings after one match; the change is zero-sum.

    Args:
        r_home (float): Home team rating before the match.
        r_away (float): Away team rating before the match.
        result (str): ``"H"``, ``"D"`` or ``"A"``.
        k (float): Update size (K).
        home_advantage (float): Rating points added to the home team
            (H).

    Returns:
        tuple[float, float]: New home and away ratings.

    Raises:
        ValueError: The result is not H, D or A.
    """
    if result not in RESULT_SCORE:
        raise ValueError(f"unknown result {result!r}; expected H, D or A")
    change = k * (RESULT_SCORE[result] - float(expected_home_score(r_home, r_away, home_advantage)))
    return r_home + change, r_away - change


def start_new_season(ratings: dict, last_teams: set, new_teams: set, start: float = START_RATING,
                     pull_back: float = SEASON_PULL_BACK) -> dict:
    """Carry ratings into a new season.

    Promoted teams (in ``new_teams`` but not ``last_teams``) take the
    average rating of the relegated teams; then every rating moves
    ``pull_back`` of the way toward ``start``.

    Args:
        ratings (dict[str, float]): End-of-season rating of each team
            in ``last_teams``.
        last_teams (set[str]): Teams in the season just finished.
        new_teams (set[str]): Teams in the new season.
        start (float): Average rating that ratings are pulled toward.
        pull_back (float): Share of the gap to ``start`` removed,
            0 to 1.

    Returns:
        dict[str, float]: Season-start rating of each team in
        ``new_teams``.

    Raises:
        ValueError: The numbers of relegated and promoted teams differ.
    """
    relegated = last_teams - new_teams
    promoted = new_teams - last_teams
    if len(relegated) != len(promoted):
        raise ValueError(f"{len(relegated)} teams left but {len(promoted)} joined; league size changed")
    new = {t: ratings[t] for t in new_teams - promoted}
    if promoted:
        inherited = float(np.mean([ratings[t] for t in relegated]))
        new.update({t: inherited for t in promoted})
    return {t: r + pull_back * (start - r) for t, r in new.items()}


def compute_elo(df: pd.DataFrame, k: float, home_advantage: float, start: float = START_RATING,
                pull_back: float = SEASON_PULL_BACK,
                first_season: int | None = WARMUP_SEASONS[0]) -> pd.DataFrame:
    """Rate every match with both teams' Elo ratings before kickoff.

    Matches are processed by date (then home team). All teams of the
    first season start at ``start``; later seasons go through
    ``start_new_season``.

    Args:
        df (pandas.DataFrame): Matches with ``Season``, ``Date``,
            ``HomeTeam``, ``AwayTeam`` and ``FTR``; consecutive seasons
            of one league, unique index.
        k (float): Update size (K), positive.
        home_advantage (float): Rating points added to the home team
            (H).
        start (float): Starting rating, also the long-run average.
        pull_back (float): Share of the gap to ``start`` removed each
            summer, 0 to 1.
        first_season (int | None): Season the data must start in;
            None skips the check.

    Returns:
        pandas.DataFrame: Same index and order as ``df``, with
        ``EloHome``, ``EloAway`` (before kickoff), ``EloDiff`` (home +
        H - away) and ``EloExpHome`` (expected home score).

    Raises:
        ValueError: No matches, K not positive, ``pull_back`` outside
            0 to 1, seasons not consecutive, the league size changes,
            or data not starting in ``first_season``.
    """
    if df.empty:
        raise ValueError("no matches to rate")
    check_history(df, first_season)
    if k <= 0:
        raise ValueError("K must be positive")
    if not 0 <= pull_back <= 1:
        raise ValueError("pull_back must be between 0 and 1")
    ordered = df.sort_values(["Date", "HomeTeam"], kind="stable")
    ratings, season, teams = {}, None, set()
    pre_home, pre_away = {}, {}
    for idx, m in zip(ordered.index, ordered.itertuples(index=False)):
        if m.Season != season:
            season_df = ordered[ordered["Season"] == m.Season]
            new_teams = set(season_df["HomeTeam"]) | set(season_df["AwayTeam"])
            if season is None:
                ratings = {t: start for t in new_teams}
            else:
                if m.Season != season + 1:
                    raise ValueError(f"seasons must be consecutive; {season} is followed by {m.Season}")
                ratings = start_new_season(ratings, teams, new_teams, start, pull_back)
            season, teams = m.Season, new_teams
        pre_home[idx], pre_away[idx] = ratings[m.HomeTeam], ratings[m.AwayTeam]
        ratings[m.HomeTeam], ratings[m.AwayTeam] = elo_update(
            ratings[m.HomeTeam], ratings[m.AwayTeam], m.FTR, k, home_advantage)
    out = pd.DataFrame({"EloHome": pd.Series(pre_home), "EloAway": pd.Series(pre_away)}).loc[df.index]
    out["EloDiff"] = out["EloHome"] + home_advantage - out["EloAway"]
    out["EloExpHome"] = expected_home_score(out["EloHome"], out["EloAway"], home_advantage)
    return out


def elo_rule_probs(expected_home, draw_rate: float) -> np.ndarray:
    """Turn Elo expected scores into home/draw/away probabilities.

    Draw = ``draw_rate``; the rest is split as E and 1 - E.

    Args:
        expected_home (array-like): Expected home scores (E), 0 to 1.
        draw_rate (float): Draw probability for every match, in [0, 1).

    Returns:
        numpy.ndarray: Shape (n, 3): (1 - d)E, d, (1 - d)(1 - E).

    Raises:
        ValueError: ``draw_rate`` outside [0, 1).
    """
    e =np.asarray(expected_home, dtype=float)
    if not 0 <= draw_rate < 1:
        raise ValueError("draw_rate must be in [0, 1)")
    return np.column_stack([(1 - draw_rate) * e, np.full(len(e), draw_rate), (1 - draw_rate) * (1 - e)])


def predict_elo_rule(train: pd.DataFrame, score: pd.DataFrame) -> np.ndarray:
    """Predict with the Elo rule, using the training draw rate.

    Args:
        train (pandas.DataFrame): Training matches with ``FTR``.
        score (pandas.DataFrame): Matches to predict, with
            ``EloExpHome`` from ``compute_elo``.

    Returns:
        numpy.ndarray: Home/draw/away probabilities, one row per match.

    Raises:
        ValueError: No training matches, or an unknown result.
    """
    draw_rate = historical_shares(train)[1]
    return elo_rule_probs(score["EloExpHome"], draw_rate)
