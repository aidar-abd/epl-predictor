"""Dixon-Coles goals model, refit weekly on earlier matches only.

Settings: LOG #25 and #31.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import team_match_table  # noqa: E402

XI_GRID = [0.0, 0.001, 0.002, 0.003, 0.005]  # time decay per day (LOG #25)
PRIOR_MATCHES = 3.0  # penalty strength, in matches' worth of data (LOG #25)
MAX_GOALS = 15  # scorelines 0-0 .. 15-15 (10-10 left up to 0.06% out, LOG #31)
RHO_BOUNDS = (-0.25, 0.25)
MAX_TRUNCATED = 1e-4  # probability allowed beyond MAX_GOALS (rows renormalised) before stopping
MAX_GRADIENT = 1e-2  # largest gradient accepted as converged (objective sums over many matches)


def tau(x, y, lam, nu, rho):
    """Return the Dixon-Coles low-score correction factor.

    Args:
        x (array-like): Home goals.
        y (array-like): Away goals, broadcastable with ``x``.
        lam (float | numpy.ndarray): Expected home goals, broadcast to
            the shape of ``x``.
        nu (float | numpy.ndarray): Expected away goals, same shape
            rule as ``lam``.
        rho (float): Low-score correction (negative: more 0-0, 1-1).

    Returns:
        numpy.ndarray: Factor for each scoreline: changed for 0-0,
        0-1, 1-0 and 1-1, 1 for every other score.
    """
    x, y = np.asarray(x), np.asarray(y)
    lam, nu = np.broadcast_to(lam, x.shape), np.broadcast_to(nu, x.shape)
    t = np.ones(np.broadcast(x, y).shape)
    t = np.where((x == 0) & (y == 0), 1 - lam * nu * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lam * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + nu * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return t


def _neg_log_lik(theta, h, a, hg, ag, w, prior_att, prior_dfn, kappa):
    """Return the penalised negative log-likelihood and its gradient.

    Expected goals: home exp(mu + home + att[h] - dfn[a]), away
    exp(mu + att[a] - dfn[h]). Penalty: kappa / 2 times the squared
    distance of every attack and defence from its starting value.

    Args:
        theta (numpy.ndarray): mu, home advantage, rho, then one attack
            per spell, then one defence per spell.
        h (numpy.ndarray): Home spell index of each match.
        a (numpy.ndarray): Away spell index of each match.
        hg (numpy.ndarray): Home goals.
        ag (numpy.ndarray): Away goals.
        w (numpy.ndarray): Weight of each match.
        prior_att (numpy.ndarray): Starting attack per spell.
        prior_dfn (numpy.ndarray): Starting defence per spell.
        kappa (float): Penalty strength.

    Returns:
        tuple[float, numpy.ndarray]: The objective (log factorials
        left out) and its gradient with respect to ``theta``.
    """
    s = len(prior_att)
    mu, home, rho = theta[:3]
    att, dfn = theta[3:3 + s], theta[3 + s:]
    lam = np.exp(mu + home + att[h] - dfn[a])
    nu = np.exp(mu + att[a] - dfn[h])

    t, t_lam, t_nu, t_rho = np.ones(len(h)), np.zeros(len(h)), np.zeros(len(h)), np.zeros(len(h))
    m00, m01, m10, m11 = (hg == 0) & (ag == 0), (hg == 0) & (ag == 1), (hg == 1) & (ag == 0), (hg == 1) & (ag == 1)
    t[m00], t_lam[m00], t_nu[m00], t_rho[m00] = 1 - lam[m00] * nu[m00] * rho, -nu[m00] * rho, -lam[m00] * rho, -lam[m00] * nu[m00]
    t[m01], t_lam[m01], t_rho[m01] = 1 + lam[m01] * rho, rho, lam[m01]
    t[m10], t_nu[m10], t_rho[m10] = 1 + nu[m10] * rho, rho, nu[m10]
    t[m11], t_rho[m11] = 1 - rho, -1.0
    t = np.maximum(t, 1e-10)

    ll = np.log(t) + hg * np.log(lam) - lam + ag * np.log(nu) - nu  # log factorials dropped (constant)
    pen_att, pen_dfn = att - prior_att, dfn - prior_dfn
    value = -np.sum(w * ll) + 0.5 * kappa * (pen_att @ pen_att + pen_dfn @ pen_dfn)

    g_lam = w * (hg - lam + lam * t_lam / t)  # derivative of w * ll with respect to log(lam)
    g_nu = w * (ag - nu + nu * t_nu / t)
    g_rho = np.sum(w * t_rho / t)
    g_att = np.bincount(h, g_lam, s) + np.bincount(a, g_nu, s)
    g_dfn = -np.bincount(a, g_lam, s) - np.bincount(h, g_nu, s)
    grad = -np.concatenate([[g_lam.sum() + g_nu.sum(), g_lam.sum(), g_rho], g_att, g_dfn])
    grad[3:3 + s] += kappa * pen_att
    grad[3 + s:] += kappa * pen_dfn
    return value, grad


def fit_dixon_coles(h, a, hg, ag, w, prior_att, prior_dfn, kappa, start=None) -> dict:
    """Fit Dixon-Coles by penalised, weighted maximum likelihood.

    Args:
        h (array-like): Home spell index of each match.
        a (array-like): Away spell index of each match.
        hg (array-like): Home goals.
        ag (array-like): Away goals.
        w (array-like): Weight of each match.
        prior_att (numpy.ndarray): Starting attack per spell; its
            length sets the number of spells.
        prior_dfn (numpy.ndarray): Starting defence per spell.
        kappa (float): Penalty strength.
        start (numpy.ndarray | None): Initial ``theta`` (e.g. the last
            fit); None starts from the goal averages and priors.

    Returns:
        dict: ``mu``, ``home`` (home advantage), ``rho``, ``att`` and
        ``dfn`` (arrays, one value per spell), and ``theta`` (all
        values as one array, usable as ``start``).

    Raises:
        RuntimeError: The largest gradient at the end exceeds
            ``MAX_GRADIENT``.
    """
    s = len(prior_att)
    h, a = np.asarray(h, dtype=int), np.asarray(a, dtype=int)
    hg, ag, w = np.asarray(hg, dtype=float), np.asarray(ag, dtype=float), np.asarray(w, dtype=float)
    if start is None:
        start = np.concatenate([[np.log(max(hg.mean(), 0.1) * max(ag.mean(), 0.1)) / 2, 0.2, 0.0],
                                prior_att, prior_dfn]) if len(h) else np.concatenate([[0, 0, 0], prior_att, prior_dfn])
    bounds = [(None, None), (None, None), RHO_BOUNDS] + [(None, None)] * (2 * s)
    res = minimize(_neg_log_lik, start, jac=True, method="L-BFGS-B", bounds=bounds,
                   args=(h, a, hg, ag, w, np.asarray(prior_att, float), np.asarray(prior_dfn, float), kappa),
                   options={"maxiter": 5000, "gtol": 1e-7, "ftol": 1e-13})
    grad_norm = float(np.abs(res.jac).max())
    if grad_norm > MAX_GRADIENT:
        raise RuntimeError(f"Dixon-Coles fit did not converge (largest gradient {grad_norm:.2g}): {res.message}")
    th = res.x
    return {"mu": th[0], "home": th[1], "rho": th[2], "att": th[3:3 + s], "dfn": th[3 + s:], "theta": th}


def expected_goals(params: dict, h, a):
    """Return expected home and away goals for matches.

    Args:
        params (dict): Output of ``fit_dixon_coles``.
        h (array-like): Home spell index of each match.
        a (array-like): Away spell index of each match.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: Expected home goals
        (lambda) and expected away goals (nu).
    """
    lam = np.exp(params["mu"] + params["home"] + params["att"][h] - params["dfn"][a])
    nu = np.exp(params["mu"] + params["att"][a] - params["dfn"][h])
    return lam, nu


def scoreline_probs(lam: float, nu: float, rho: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Return the probability of every scoreline up to a cap.

    Args:
        lam (float): Expected home goals.
        nu (float): Expected away goals.
        rho (float): Low-score correction.
        max_goals (int): Highest goals counted per team.

    Returns:
        numpy.ndarray: Shape (max_goals + 1, max_goals + 1); row is
        home goals, column away goals. Not renormalised.
    """
    goals = np.arange(max_goals + 1)
    p = np.outer(poisson.pmf(goals, lam), poisson.pmf(goals, nu))
    return p * tau(goals[:, None], goals[None, :], lam, nu, rho)


def outcome_probs(lam, nu, rho: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Return home/draw/away probabilities from expected goals.

    Args:
        lam (float | array-like): Expected home goals per match.
        nu (float | array-like): Expected away goals per match.
        rho (float): Low-score correction.
        max_goals (int): Highest goals counted per team.

    Returns:
        numpy.ndarray: Shape (n, 3), columns home, draw, away;
        renormalised to sum to 1 over the counted scorelines.

    Raises:
        ValueError: More than ``MAX_TRUNCATED`` of a match's
            probability lies beyond ``max_goals``.
    """
    rows = []
    for l_, n_ in zip(np.atleast_1d(lam), np.atleast_1d(nu)):
        p = scoreline_probs(l_, n_, rho, max_goals)
        total = p.sum()
        if 1 - total > MAX_TRUNCATED:
            raise ValueError(f"{1 - total:.2g} of the probability lies beyond {max_goals} goals")
        rows.append(np.array([np.tril(p, -1).sum(), np.trace(p), np.triu(p, 1).sum()]) / total)
    return np.array(rows)


def _spells(matches: pd.DataFrame) -> pd.DataFrame:
    """Return each match's home and away Premier League spell.

    Spells come from ``features.team_match_table``, so promotion is
    defined as for the form features.

    Args:
        matches (pandas.DataFrame): Matches with the columns
            ``team_match_table`` needs; unique index.

    Returns:
        pandas.DataFrame: ``HomeSpell`` and ``AwaySpell`` keys such as
        ``"Burnley|2023"`` (team and spell start season), indexed and
        ordered like ``matches``.
    """
    long = team_match_table(matches)
    long["Spell"] = long["Team"] + "|" + long["SpellStart"].astype(str)
    side = long.pivot(index="MatchId", columns="IsHome", values="Spell")
    return pd.DataFrame({"HomeSpell": side[True], "AwaySpell": side[False]}).loc[matches.index]


def week_starts(dates: pd.Series) -> pd.Series:
    """Return the Monday that starts each date's week.

    Args:
        dates (pandas.Series): Match dates.

    Returns:
        pandas.Series: Midnight of the Monday on or before each date.
    """
    return dates.dt.normalize() - pd.to_timedelta(dates.dt.day_of_week, unit="D")  # Monday


class DixonColesHistory:
    """Match history prepared for repeated Dixon-Coles fits.

    Building it computes the promoted teams' starting values, which
    needs one fit at the start of every season after the first.

    Args:
        matches (pandas.DataFrame): Matches with ``Season``, ``Date``,
            ``HomeTeam``, ``AwayTeam``, ``FTHG``, ``FTAG`` and the
            columns ``team_match_table`` needs; unique index.
        xi (float): Time decay per day.
        kappa (float): Penalty strength.

    Attributes:
        matches (pandas.DataFrame): ``matches`` sorted by date.
        spells (list[str]): Spell keys, sorted; position = index.
        index (dict[str, int]): Spell key to index.
        prior_att (numpy.ndarray): Starting attack per spell.
        prior_dfn (numpy.ndarray): Starting defence per spell.
        relegated_by_season (dict[int, list[str]]): For each season
            after the first, the spells of the teams relegated the
            season before.
    """

    def __init__(self, matches: pd.DataFrame, xi: float, kappa: float):
        self.matches = matches.sort_values("Date", kind="stable")
        self.xi, self.kappa = xi, kappa
        sp = _spells(self.matches)
        self.spells = sorted(set(sp["HomeSpell"]) | set(sp["AwaySpell"]))
        self.index = {n: i for i, n in enumerate(self.spells)}
        self.home_spell = sp["HomeSpell"].map(self.index).to_numpy()
        self.away_spell = sp["AwaySpell"].map(self.index).to_numpy()
        self.hg = self.matches["FTHG"].to_numpy(float)
        self.ag = self.matches["FTAG"].to_numpy(float)
        self.dates = self.matches["Date"].to_numpy()
        self.seasons = self.matches["Season"].to_numpy()
        self.prior_att, self.prior_dfn = self._priors(sp)

    def fit_before(self, cutoff, start=None) -> dict:
        """Fit on matches before a date, weighted by their age.

        Args:
            cutoff (datetime-like): Only matches strictly before it are
                used; a match's weight is exp(-xi * days before it).
            start (numpy.ndarray | None): Initial ``theta``.

        Returns:
            dict: Output of ``fit_dixon_coles``.

        Raises:
            RuntimeError: The fit does not converge.
        """
        past = self.dates < np.datetime64(cutoff)
        age = (np.datetime64(cutoff) - self.dates[past]) / np.timedelta64(1, "D")
        return fit_dixon_coles(self.home_spell[past], self.away_spell[past], self.hg[past], self.ag[past],
                               np.exp(-self.xi * age), self.prior_att, self.prior_dfn, self.kappa, start)

    def _priors(self, sp: pd.DataFrame):
        """Compute every spell's starting attack and defence (LOG #25).

        Sets ``prior_att``, ``prior_dfn`` and ``relegated_by_season``
        as it goes, since each season's fit uses earlier priors.

        Args:
            sp (pandas.DataFrame): Output of ``_spells`` for
                ``self.matches``.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: Starting attack and
            defence per spell.
        """
        # 0 (league average); a spell starting in a later season begins at the average of the
        # teams relegated the season before, from a fit made at that season's start (LOG #25).
        self.prior_att = np.zeros(len(self.spells))
        self.prior_dfn = np.zeros(len(self.spells))
        spell_start = np.array([int(n.split("|")[1]) for n in self.spells])
        self.relegated_by_season = {}
        for s in sorted(set(self.seasons))[1:]:
            params = self.fit_before(self.dates[self.seasons == s].min())
            now = self.matches["Season"] == s
            teams_now = set(self.matches.loc[now, "HomeTeam"]) | set(self.matches.loc[now, "AwayTeam"])
            last = self.seasons == s - 1
            relegated = sorted({x for x in set(sp["HomeSpell"][last]) | set(sp["AwaySpell"][last])
                                if x.split("|")[0] not in teams_now})
            self.relegated_by_season[s] = relegated
            new = spell_start == s
            if relegated and new.any():
                rel = [self.index[r] for r in relegated]
                self.prior_att[new] = params["att"][rel].mean()
                self.prior_dfn[new] = params["dfn"][rel].mean()
        return self.prior_att, self.prior_dfn

    def predict_rows(self, params: dict, rows, max_goals: int = MAX_GOALS) -> np.ndarray:
        """Return home/draw/away probabilities for chosen matches.

        Args:
            params (dict): Output of ``fit_before``.
            rows (pandas.Index): Index labels of matches in ``matches``.
            max_goals (int): Highest goals counted per team.

        Returns:
            numpy.ndarray: Shape (len(rows), 3), columns home, draw,
            away.
        """
        pos = self.matches.index.get_indexer(rows)
        lam, nu = expected_goals(params, self.home_spell[pos], self.away_spell[pos])
        return outcome_probs(lam, nu, params["rho"], max_goals)


def penalty_strength(train: pd.DataFrame, prior_matches: float = PRIOR_MATCHES) -> float:
    """Return the penalty strength worth a number of matches of data.

    Args:
        train (pandas.DataFrame): Training matches with ``FTHG`` and
            ``FTAG``.
        prior_matches (float): Matches' worth of data.

    Returns:
        float: ``prior_matches`` times the average goals per team per
        match (the information one match gives about a team's rate).
    """
    return prior_matches * (train["FTHG"].mean() + train["FTAG"].mean()) / 2


def dixon_coles_predictor(xi: float, prior_matches: float = PRIOR_MATCHES, max_goals: int = MAX_GOALS):
    """Wrap Dixon-Coles as a walk-forward predictor, refit weekly.

    Args:
        xi (float): Time decay per day.
        prior_matches (float): Penalty strength in matches' worth.
        max_goals (int): Highest goals counted per team.

    Returns:
        Callable[[pandas.DataFrame, pandas.DataFrame], numpy.ndarray]:
        For each Monday-to-Sunday week of the second table, fits on all
        matches before that Monday (training matches and earlier scored
        matches) and returns home/draw/away probabilities.
    """
    def predict(train: pd.DataFrame, score: pd.DataFrame) -> np.ndarray:
        """Predict ``score`` week by week from earlier matches.

        Args:
            train (pandas.DataFrame): Training matches.
            score (pandas.DataFrame): Matches to predict.

        Returns:
            numpy.ndarray: Home/draw/away probabilities per match, in
            the order of ``score``.
        """
        history = DixonColesHistory(pd.concat([train, score]), xi, penalty_strength(train, prior_matches))
        out = pd.DataFrame(index=score.index, columns=["pH", "pD", "pA"], dtype=float)
        weeks = week_starts(score["Date"])
        start = None
        for week in sorted(weeks.unique()):
            params = history.fit_before(week, start)  # matches before this Monday only
            start = params["theta"]
            rows = score.index[weeks == week]
            out.loc[rows] = history.predict_rows(params, rows, max_goals)
        return out.to_numpy()
    return predict
