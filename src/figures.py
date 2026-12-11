"""Static figures for the report page (PNG, matplotlib)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3 (dataviz reference palette)
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
OUTCOME_NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}


def _style(ax):
    """Apply the shared light axis style.

    Args:
        ax (matplotlib.axes.Axes): Axes to style.

    Returns:
        None.
    """
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def learning_curve_figure(curve: pd.DataFrame, path):
    """Plot the LR and MLP learning curves.

    Args:
        curve (pandas.DataFrame): Output of ``run_learning_curve`` with
            ``model``, ``train_seasons`` and ``log_loss``.
        path (pathlib.Path): Output PNG.

    Returns:
        None. Saves the figure to ``path``.
    """
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    labels = [str(v) for v in curve.loc[curve["model"] == "LR", "train_seasons"]]
    x = np.arange(len(labels))
    for color, model in zip(SERIES, ["LR", "MLP"]):
        y = curve.loc[curve["model"] == model, "log_loss"].to_numpy()
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{model}  {y[-1]:.4f}", (x[-1], y[-1]), xytext=(10, -12 if model == "LR" else 6),
                    textcoords="offset points", color=TEXT, fontsize=9, va="center")
    ax.set_xticks(x, [f"last {v}" if v != "all" else "all (6-8)" for v in labels])
    ax.set_xlim(-0.3, len(x) - 0.3 + 0.9)
    ax.set_xlabel("Training seasons before each validation season", color=TEXT_2, fontsize=9)
    ax.set_ylabel("Mean log loss (lower is better)", color=TEXT_2, fontsize=9)
    ax.set_title("Learning curve, walk-forward validation 2021-22 to 2023-24", color=TEXT, fontsize=10, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def calibration_figure(calib: pd.DataFrame, pm: pd.DataFrame, path, model_name="LR"):
    """Plot calibration per outcome, with prediction histograms below.

    Args:
        calib (pandas.DataFrame): Output of ``calibration_table``.
        pm (pandas.DataFrame): Per-match results with ``pH``, ``pD``
            and ``pA``.
        path (pathlib.Path): Output PNG.
        model_name (str): Model name in the title.

    Returns:
        None. Saves the figure to ``path``.
    """
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.2), dpi=150, sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.2]})
    for j, code in enumerate(["H", "D", "A"]):
        ax, hx = axes[0, j], axes[1, j]
        c = calib[calib["outcome"] == code]
        ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle="--")
        ax.plot(c["mean_predicted"], c["observed"], color=SERIES[0], linewidth=2, marker="o",
                markersize=7, markeredgecolor="white", markeredgewidth=2)
        ax.set_title(OUTCOME_NAMES[code], color=TEXT, fontsize=10, loc="left")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        _style(ax)
        hx.hist(pm[f"p{code}"], bins=np.linspace(0, 1, 21), color=SERIES[0], edgecolor="white", linewidth=1)
        _style(hx)
        hx.set_xlabel("Predicted probability", color=TEXT_2, fontsize=9)
    axes[0, 0].set_ylabel("Share that happened", color=TEXT_2, fontsize=9)
    axes[1, 0].set_ylabel("Matches", color=TEXT_2, fontsize=9)
    fig.suptitle(f"Calibration and prediction spread, {model_name}, test seasons 2024-25 and 2025-26 "
                 "(dashed = perfect calibration)", color=TEXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def results_figure(results: pd.DataFrame, comparisons: pd.DataFrame, path, headline="LR",
                   benchmark="Average closing"):
    """Plot test log loss by model against the bookmakers.

    A dot plot, not bars: log loss values sit far from 0, and bars on a
    cut axis would exaggerate the gaps. The bookmaker is a dashed line;
    the subtitle gives the paired bootstrap intervals (LOG #48).

    Args:
        results (pandas.DataFrame): ``test_results`` with ``model`` and
            ``log_loss``; models with infinite loss are left out.
        comparisons (pandas.DataFrame): ``test_comparisons`` with
            ``comparison``, ``mean_diff``, ``ci_low``, ``ci_high``.
        path (pathlib.Path): Output PNG.
        headline (str): Model drawn in the first series colour and
            compared in the subtitle.
        benchmark (str): Bookmaker model, drawn as the dashed line.

    Returns:
        None. Saves the figure to ``path``.

    Raises:
        KeyError: ``headline`` or ``benchmark`` is not in ``results``,
            or a comparison of ``headline`` with ``benchmark`` or the
            Elo rule is missing.
    """
    r = results[np.isfinite(results["log_loss"])].sort_values("log_loss", ascending=False)
    if not {headline, benchmark} <= set(r["model"]):
        raise KeyError(f"results need finite rows for {headline!r} and {benchmark!r}")
    comp = comparisons.set_index("comparison")
    lines = []
    for other, label in [(benchmark, "average odds"), ("Elo rule", "Elo rule")]:
        c = comp.loc[f"{headline} minus {other}"]
        verdict = "tie" if c["ci_low"] <= 0 <= c["ci_high"] else ("worse" if c["mean_diff"] > 0 else "better")
        lines.append(f"{headline} − {label}: {c['mean_diff']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}], {verdict}")
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    y = np.arange(len(r))
    bench = float(r.loc[r["model"] == benchmark, "log_loss"].iloc[0])
    ax.axvline(bench, color=SERIES[1], linewidth=1.5, linestyle="--")
    for yi, (_, row) in zip(y, r.iterrows()):
        color = SERIES[0] if row["model"] == headline else SERIES[1] if row["model"] == benchmark else TEXT_2
        ax.plot(row["log_loss"], yi, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{row['log_loss']:.4f}", (row["log_loss"], yi), xytext=(9, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    labels = ["Average closing odds" if m == benchmark else f"{m} (headline)" if m == headline else m
              for m in r["model"]]
    ax.set_yticks(y, labels, fontsize=9, color=TEXT)
    lo, hi = r["log_loss"].min(), r["log_loss"].max()
    ax.set_xlim(lo - 0.01, hi + 0.02)
    ax.set_xlabel(f"Mean log loss on {int(r['matches'].iloc[0])} test matches (lower is better)", color=TEXT_2, fontsize=9)
    ax.set_title("Test seasons: our models vs the bookmakers\n" + "\n".join(lines)
                 + "\n(paired bootstrap, 95% CI; negative = LR better)", color=TEXT, fontsize=8.5, loc="left")
    _style(ax)
    ax.grid(False, axis="y")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def error_heatmap_figure(losses: pd.DataFrame, path, cap: float = 3.0):
    """Plot per-match log loss for several models, easiest to hardest.

    Args:
        losses (pandas.DataFrame): One column per model, one row per
            match, values are log loss.
        path (pathlib.Path): Output PNG.
        cap (float): Losses above this are drawn at this value.

    Returns:
        None. Saves the figure to ``path``.
    """
    order = losses.mean(axis=1).sort_values(kind="stable").index
    m = losses.loc[order].to_numpy().T
    fig, ax = plt.subplots(figsize=(9.6, 3.2), dpi=150)
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    im = ax.imshow(np.minimum(m, cap), aspect="auto", cmap=cmap, vmin=0, vmax=cap, interpolation="nearest")
    ax.set_yticks(range(len(losses.columns)), losses.columns, fontsize=9, color=TEXT)
    ax.set_xticks([0, len(order) - 1], ["easiest", "hardest"], fontsize=9, color=TEXT_2)
    ax.set_xlabel(f"{len(order)} test matches, sorted by average error across models", color=TEXT_2, fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label(f"Log loss (capped at {cap:g})", color=TEXT_2, fontsize=9)
    cb.ax.tick_params(labelsize=8, colors=TEXT_2)
    cb.outline.set_visible(False)
    ax.set_title("Error heatmap: each cell is one model's log loss on one match", color=TEXT, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
