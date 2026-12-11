"""Form and context features, built only from matches before kickoff.

Rules: LOG #6, #10 (form, promoted padding), #14-#16 (context, stats),
#32 (early-season columns, tested and dropped, LOG #33).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WARMUP_SEASONS  # noqa: E402

FORM_STATS = ["Pts", "GD", "SF", "SA", "STF", "STA"]  # LOG #16
REST_CAP = 14
POINTS = {"H": (3, 0), "D": (1, 1), "A": (0, 3)}


def check_history(df: pd.DataFrame, first_season: int | None) -> None:
    """Stop unless the data starts in the required first season.

    Promotion and Elo depend on the earliest season given, so starting
    later silently changes features (LOG #18).

    Args:
        df (pandas.DataFrame): Matches with ``Season``.
        first_season (int | None): Required earliest start year; None
            skips the check (toy data in tests).

    Returns:
        None.

    Raises:
        ValueError: The data starts in another season.
    """
    if first_season is not None and len(df) and int(df["Season"].min()) != first_season:
        raise ValueError(f"features need history from season {first_season}; "
                         f"data starts in {int(df['Season'].min())}")


def team_match_table(df: pd.DataFrame) -> pd.DataFrame:
    """Reshape matches into one row per team per match.

    Each row holds the team's own view of the match (points, goal
    difference, shots and shots on target for and against), its
    Premier League spell, promotion status and match number.

    Args:
        df (pandas.DataFrame): Matches with ``Season``, ``Date``,
            ``HomeTeam``, ``AwayTeam``, ``FTHG``, ``FTAG``, ``FTR``,
            ``HS``, ``AS``, ``HST`` and ``AST``; unique index.

    Returns:
        pandas.DataFrame: Two rows per match, sorted by date then
        match (away row first), with ``MatchId`` (the index in
        ``df``), ``Season``, ``Date``, ``Team``, ``IsHome``, the
        ``FORM_STATS`` columns (float), ``SpellStart`` (first season
        of the team's unbroken run), ``Promoted`` (spell starts this
        season, not the first season in ``df``) and ``MatchNo``
        (1-based, within the season).

    Raises:
        ValueError: Missing columns or a repeated index.
    """
    missing =[c for c in ["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST"]
               if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    if not df.index.is_unique:
        raise ValueError("match index must be unique")
    common = {"MatchId": df.index, "Season": df["Season"].to_numpy(), "Date": df["Date"].to_numpy()}
    home = pd.DataFrame({**common, "Team": df["HomeTeam"].to_numpy(), "IsHome": True,
                         "Pts": df["FTR"].map(lambda r: POINTS[r][0]).to_numpy(),
                         "GD": (df["FTHG"] - df["FTAG"]).to_numpy(),
                         "SF": df["HS"].to_numpy(), "SA": df["AS"].to_numpy(),
                         "STF": df["HST"].to_numpy(), "STA": df["AST"].to_numpy()})
    away = pd.DataFrame({**common, "Team": df["AwayTeam"].to_numpy(), "IsHome": False,
                         "Pts": df["FTR"].map(lambda r: POINTS[r][1]).to_numpy(),
                         "GD": (df["FTAG"] - df["FTHG"]).to_numpy(),
                         "SF": df["AS"].to_numpy(), "SA": df["HS"].to_numpy(),
                         "STF": df["AST"].to_numpy(), "STA": df["HST"].to_numpy()})
    long = pd.concat([home, away], ignore_index=True)
    long[FORM_STATS] = long[FORM_STATS].astype(float)
    long = long.sort_values(["Date", "MatchId", "IsHome"], kind="stable").reset_index(drop=True)

    # A team's current Premier League spell starts in the first season of an unbroken run.
    teams_by_season = long.groupby("Season")["Team"].agg(set).to_dict()
    first_season = min(teams_by_season)
    spell_start = {}
    for s in sorted(teams_by_season):
        for t in teams_by_season[s]:
            spell_start[(t, s)] = spell_start.get((t, s - 1), s) if t in teams_by_season.get(s - 1, set()) else s
    long["SpellStart"] = [spell_start[(t, s)] for t, s in zip(long["Team"], long["Season"])]
    # Promoted: the spell starts this season, and we can tell (there is an earlier season in the data).
    long["Promoted"] = (long["SpellStart"] == long["Season"]) & (long["Season"] > first_season)
    long["MatchNo"] = long.groupby(["Season", "Team"]).cumcount() + 1
    return long


def promoted_fallback(long: pd.DataFrame, n: int) -> pd.DataFrame:
    """Compute the promoted-team fallback for each season.

    For season s: the per-match average of each stat over the first
    ``n`` matches of every promoted team in seasons before s only.

    Args:
        long (pandas.DataFrame): Output of ``team_match_table``.
        n (int): Form window (matches).

    Returns:
        pandas.DataFrame: One row per season in ``long``, one column
        per stat in ``FORM_STATS``; NaN when no earlier promoted team
        exists.
    """
    first_n = long[long["Promoted"] & (long["MatchNo"] <= n)]
    by_season = first_n.groupby("Season")[FORM_STATS].agg(["sum", "count"])
    rows = {}
    for s in sorted(long["Season"].unique()):
        earlier = by_season[by_season.index < s]
        if earlier.empty:
            rows[s] = {c: np.nan for c in FORM_STATS}
        else:
            rows[s] = {c: earlier[(c, "sum")].sum() / earlier[(c, "count")].sum() for c in FORM_STATS}
    return pd.DataFrame.from_dict(rows, orient="index")[FORM_STATS]


def padded_form(own_values, n: int, fallback: float) -> float:
    """Return the padded form of one stat (the LOG #10 formula).

    Args:
        own_values (Iterable[float]): The team's own values, oldest
            first; only the last ``n`` are used.
        n (int): Form window (matches).
        fallback (float): Value standing in for each missing match.

    Returns:
        float: (sum of own values + (n - count) * fallback) / n.
    """
    own = list(own_values)[-n:]
    return (sum(own) + (n - len(own)) * fallback) / n


def rolling_form(long: pd.DataFrame, n: int) -> pd.DataFrame:
    """Compute each team's form before each match.

    Uses the last ``n`` earlier matches in the team's current spell;
    with fewer, pads with the fallback of the spell's first season.

    Args:
        long (pandas.DataFrame): Output of ``team_match_table``.
        n (int): Form window (matches), at least 1.

    Returns:
        pandas.DataFrame: Same index as ``long``, one column per stat
        in ``FORM_STATS``; NaN where padding is needed but no
        fallback exists (first seasons in the data).

    Raises:
        ValueError: ``n`` is less than 1.
    """
    if n < 1:
        raise ValueError("window n must be at least 1")
    fallback = promoted_fallback(long, n)
    out = pd.DataFrame(index=long.index, columns=FORM_STATS, dtype=float)
    for _, g in long.groupby(["Team", "SpellStart"], sort=False):
        values = g[FORM_STATS].to_numpy()
        for i, (row, season, promoted_season) in enumerate(zip(g.index, g["Season"], g["SpellStart"])):
            own = values[max(0, i - n):i]  # strictly earlier matches in this spell
            if len(own) == n:
                out.loc[row] = own.mean(axis=0)
            else:
                fb = fallback.loc[promoted_season].to_numpy()  # promoted teams use their first season's fallback
                out.loc[row] = (own.sum(axis=0) + (n - len(own)) * fb) / n
    return out


def build_features(df: pd.DataFrame, n: int,
                   first_season: int | None = WARMUP_SEASONS[0]) -> pd.DataFrame:
    """Build the form and context features for every match.

    Rest days count from the team's previous match in the same season,
    capped at ``REST_CAP``; season openers get ``REST_CAP``. Season
    progress is the two teams' mean match number divided by
    2 * (teams in the season - 1).

    Args:
        df (pandas.DataFrame): Matches, as for ``team_match_table``.
        n (int): Form window (matches), at least 1.
        first_season (int | None): Season the data must start in;
            None skips the check.

    Returns:
        pandas.DataFrame: Same index as ``df`` with ``Home``/``Away``
        versions of each ``FORM_STATS`` column and of ``Rest`` and
        ``Promoted`` (0/1), plus ``SeasonProgress``.

    Raises:
        ValueError: Missing columns, a repeated index, ``n`` < 1, or
            data not starting in ``first_season``.
    """
    check_history(df, first_season)
    long = team_match_table(df)
    form = rolling_form(long, n)
    long = long.join(form.add_prefix("F_"))
    prev_date = long.groupby(["Team", "Season"])["Date"].shift()
    long["Rest"] = (long["Date"] - prev_date).dt.days.clip(upper=REST_CAP).fillna(REST_CAP)
    teams_per_season = long.groupby("Season")["Team"].nunique()
    long["Progress"] = long["MatchNo"] / (2 * (long["Season"].map(teams_per_season) - 1))

    cols = {f"F_{s}": s for s in FORM_STATS}
    cols.update({"Rest": "Rest", "Promoted": "Promoted"})
    home = long[long["IsHome"]].set_index("MatchId")
    away = long[~long["IsHome"]].set_index("MatchId")
    out = pd.DataFrame(index=df.index)
    for src, name in cols.items():
        out[f"Home{name}"] = home[src]
        out[f"Away{name}"] = away[src]
    out["HomePromoted"] = out["HomePromoted"].astype(int)
    out["AwayPromoted"] = out["AwayPromoted"].astype(int)
    out["SeasonProgress"] = (home["Progress"] + away["Progress"]) / 2
    return out


FORM_COLUMNS = [f"{side}{s}" for s in FORM_STATS for side in ("Home", "Away")]
CONTEXT_COLUMNS = ["HomeRest", "AwayRest", "HomePromoted", "AwayPromoted", "SeasonProgress"]
ELO_COLUMNS = ["EloHome", "EloAway", "EloDiff"]

EARLY_COLUMNS = ["HomeShare", "AwayShare", "HomePtsXShare", "AwayPtsXShare", "HomeGDXShare", "AwayGDXShare"]


def early_season_features(df: pd.DataFrame, features: pd.DataFrame, n: int) -> pd.DataFrame:
    """Build the early-season columns: share and form x share (LOG #32).

    A team's share is the fraction of its last ``n`` league matches
    played this season: min(match number - 1, n) / n.

    Args:
        df (pandas.DataFrame): Matches, as for ``team_match_table``.
        features (pandas.DataFrame): Output of ``build_features`` for
            ``df`` with the same ``n``; needs ``HomePts``, ``AwayPts``,
            ``HomeGD`` and ``AwayGD``.
        n (int): Form window (matches).

    Returns:
        pandas.DataFrame: Same index as ``df``, columns
        ``EARLY_COLUMNS``; missing wherever the form value is missing.
    """
    long = team_match_table(df)
    share = (np.minimum(long["MatchNo"] - 1, n) / n).to_numpy()
    side = pd.DataFrame({"MatchId": long["MatchId"], "IsHome": long["IsHome"], "Share": share})
    side = side.pivot(index="MatchId", columns="IsHome", values="Share").loc[df.index]
    out = pd.DataFrame({"HomeShare": side[True], "AwayShare": side[False]}, index=df.index)
    for stat in ["Pts", "GD"]:
        out[f"Home{stat}XShare"] = features[f"Home{stat}"] * out["HomeShare"]
        out[f"Away{stat}XShare"] = features[f"Away{stat}"] * out["AwayShare"]
    return out[EARLY_COLUMNS]
