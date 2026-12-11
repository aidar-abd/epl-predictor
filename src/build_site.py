"""Build the report page: python src/build_site.py.

Fills site/template.html with numbers, tables and figures from
outputs/ and writes docs/index.html (GitHub Pages, LOG #45). No number
on the page is typed by hand: every value comes from the CSVs written by
run_all.py. The build stops if a value is missing, not finite, or
unused, or if the template names a value that was not computed.
"""
import html
import math
import shutil
import string
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    FIGURES, FOOTBALL_DATA_NOTES_URL, ROOT, TABLES, TEST_SEASONS, TRAIN_SEASONS, VALIDATION_SEASONS,
    WARMUP_SEASONS, season_label,
)
from load_data import load_matches  # noqa: E402

TEMPLATE = ROOT / "site" / "template.html"
DOCS = ROOT / "docs"
REPO_URL = "https://github.com/aidar-abd/epl-predictor"  # the build refuses a placeholder ("<")
PAGE_FIGURES = ["test_results.png", "calibration_lr.png", "learning_curve.png", "error_heatmap.png"]
MINUS = "−"


class BuildError(RuntimeError):
    """Raised when the page cannot be built.

    A value, table, figure or setting is missing or not valid.
    """


def _finite(x, name):
    """Return ``x`` as a float, or stop if it is missing or not finite.

    Args:
        x (object): Value to check.
        name (str): Name used in the error message.

    Returns:
        float: ``x`` as a float.

    Raises:
        BuildError: ``x`` is missing, not a number, or not finite.
    """
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise BuildError(f"{name}: not a number ({x!r})") from None
    if not math.isfinite(v):
        raise BuildError(f"{name}: not finite ({x!r})")
    return v


def num(x, d=4, name="value"):
    """Format a number with a fixed number of decimals.

    Args:
        x (object): Value to format.
        d (int): Decimals.
        name (str): Name used in the error message.

    Returns:
        str: The number as text, e.g. ``"1.0100"``.

    Raises:
        BuildError: ``x`` is missing or not finite.
    """
    return f"{_finite(x, name):.{d}f}"


def signed(x, d=4, name="value"):
    """Format a number with an explicit sign.

    Args:
        x (object): Value to format.
        d (int): Decimals.
        name (str): Name used in the error message.

    Returns:
        str: The number with ``+`` or a true minus sign (U+2212).

    Raises:
        BuildError: ``x`` is missing or not finite.
    """
    s = f"{_finite(x, name):+.{d}f}"
    return s.replace("-", MINUS)


def pct(x, d=1, name="value"):
    """Format a share as a percentage.

    Args:
        x (object): Share between 0 and 1, e.g. 0.417.
        d (int): Decimals of the percentage.
        name (str): Name used in the error message.

    Returns:
        str: Percentage text, e.g. ``"41.7%"``.

    Raises:
        BuildError: ``x`` is missing or not finite.
    """
    return f"{100 * _finite(x, name):.{d}f}%"


def ci_text(row, d=4):
    """Format a bootstrap result as a mean with its interval.

    Args:
        row (pandas.Series | dict): Has ``mean_diff``, ``ci_low`` and
            ``ci_high``.
        d (int): Decimals.

    Returns:
        str: Text such as ``"+0.0208 [+0.0069, +0.0346]"``.

    Raises:
        BuildError: A field is missing or not finite.
    """
    return (f"{signed(row['mean_diff'], d, 'mean_diff')} [{signed(row['ci_low'], d, 'ci_low')}, "
            f"{signed(row['ci_high'], d, 'ci_high')}]")


def read_table(tables, name):
    """Read one CSV from the tables folder.

    Args:
        tables (pathlib.Path): Folder holding the CSVs.
        name (str): File name without ``.csv``.

    Returns:
        pandas.DataFrame: The table.

    Raises:
        BuildError: The file is missing or empty.
    """
    path = Path(tables) / f"{name}.csv"
    if not path.exists():
        raise BuildError(f"missing table {path}; run python src/run_all.py")
    df = pd.read_csv(path)
    if df.empty:
        raise BuildError(f"table {path} is empty")
    return df


def row(df, col, value, name):
    """Return the single row of a table with a given value.

    Args:
        df (pandas.DataFrame): Table to search.
        col (str): Column to match on.
        value (object): Value that must appear exactly once in ``col``.
        name (str): Table name used in the error message.

    Returns:
        pandas.Series: The matching row.

    Raises:
        BuildError: No row or more than one row matches.
    """
    hit = df[df[col] == value]
    if len(hit) != 1:
        raise BuildError(f"{name}: expected one row with {col} == {value!r}, found {len(hit)}")
    return hit.iloc[0]


def html_table(df, columns, formats=None, caption=None):
    """Render a DataFrame as a small HTML table.

    Args:
        df (pandas.DataFrame): Rows to show.
        columns (dict[str, str]): Column name -> header text, in order.
        formats (dict[str, callable] | None): Column name -> function
            turning a cell into text; other cells are escaped as text.
        caption (str | None): Optional caption (HTML allowed).

    Returns:
        str: HTML for the table, wrapped so it scrolls sideways on
        phones.

    Raises:
        BuildError: A column is missing.
    """
    formats = formats or {}
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise BuildError(f"table columns missing: {missing}")
    head = "".join(f"<th>{html.escape(h)}</th>" for h in columns.values())
    body = []
    for _, r in df.iterrows():
        cells = []
        for c in columns:
            text = formats[c](r[c]) if c in formats else html.escape(str(r[c]))
            cells.append(f"<td>{text}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    cap = f"<caption>{caption}</caption>" if caption else ""
    return (f'<div class="table-wrap"><table>{cap}<thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def loss_cell(x):
    """Format a log-loss table cell.

    Args:
        x (object): Log loss; may be infinite.

    Returns:
        str: Four decimals, or the infinity sign with a ``*`` note
        marker if ``x`` is infinite.

    Raises:
        BuildError: ``x`` is missing (NaN).
    """
    return "∞*" if math.isinf(float(x)) else num(x)


def share_cell(x):
    """Format a share table cell as a percentage.

    Args:
        x (object): Share between 0 and 1, or NaN.

    Returns:
        str: Percentage text, or an en dash if ``x`` is missing.
    """
    return "–" if pd.isna(x) else pct(x)


def collect_values(tables=TABLES, repo_url=REPO_URL):
    """Compute every value the template needs, as display text.

    Args:
        tables (pathlib.Path): Folder holding the CSVs from run_all.py.
        repo_url (str): Public URL of the code repository.

    Returns:
        dict[str, str]: Placeholder name -> text or HTML.

    Raises:
        BuildError: A table, row or value is missing, or ``repo_url`` is
            still a placeholder.
    """
    if not repo_url or "<" in repo_url:
        raise BuildError(f"REPO_URL is not set ({repo_url!r}); set it in src/build_site.py before building")
    v = {"repo_url": html.escape(repo_url), "notes_url": FOOTBALL_DATA_NOTES_URL}

    # Data and split (seasons from config, counts from the raw data)
    years = WARMUP_SEASONS + sorted(set(TRAIN_SEASONS) | set(VALIDATION_SEASONS)) + list(TEST_SEASONS)
    years = list(range(min(years), max(years) + 1))
    df = load_matches(years, allow_test=True)
    v.update({
        "first_season": season_label(years[0]), "last_season": season_label(years[-1]),
        "n_seasons": str(len(years)), "n_matches": f"{len(df):,}",
        "warmup_first": season_label(WARMUP_SEASONS[0]), "warmup_last": season_label(WARMUP_SEASONS[-1]),
        "train_first": season_label(TRAIN_SEASONS[0]),
        "val_first": season_label(VALIDATION_SEASONS[0]), "val_last": season_label(VALIDATION_SEASONS[-1]),
        "n_val_matches": f"{int(df['Season'].isin(VALIDATION_SEASONS).sum()):,}",
        "test_first": season_label(TEST_SEASONS[0]), "test_last": season_label(TEST_SEASONS[-1]),
        "n_test_matches": f"{int(df['Season'].isin(TEST_SEASONS).sum()):,}",
    })

    settings = read_table(tables, "test_settings").set_index("setting")["value"]
    v["n_features"] = str(len(str(settings["features"]).split()))
    v["form_window"] = str(settings["form_window"])
    v["elo_k"] = str(settings["elo_k"])

    # Validation (model choice)
    val = read_table(tables, "layer2_results")
    lr_val_name = val.loc[val["model"].str.startswith("LR Elo +"), "model"]
    if len(lr_val_name) != 1:
        raise BuildError("layer2_results: expected one 'LR Elo + ...' row")
    lr_val = row(val, "model", lr_val_name.iloc[0], "layer2_results")
    v.update({
        "lr_val": num(lr_val["log_loss"]), "lr_val_skill": pct(lr_val["skill_vs_shares"]),
        "mlp_val": num(row(val, "model", "MLP", "layer2_results")["log_loss"]),
        "elo_val": num(row(val, "model", "Elo rule", "layer2_results")["log_loss"]),
        "pin_val": num(row(val, "model", "Pinnacle closing", "layer2_results")["log_loss"]),
        "shares_val": num(row(val, "model", "Historical shares", "layer2_results")["log_loss"]),
        "home_share_val": pct(row(val, "model", "Always home", "layer2_results")["accuracy"]),
    })
    val_cols = {"model": "Model", **{f"ll_{y}": season_label(y) for y in VALIDATION_SEASONS},
                "log_loss": "Mean log loss", "skill_vs_shares": "Skill", "accuracy": "Accuracy"}
    v["table_validation"] = html_table(
        val, val_cols, {**{c: loss_cell for c in val_cols if c.startswith("ll_") or c == "log_loss"},
                        "skill_vs_shares": share_cell, "accuracy": share_cell})

    # Test results
    test = read_table(tables, "test_results")
    t = {m: row(test, "model", m, "test_results") for m in
         ["Historical shares", "Always home", "Elo rule", "LR", "MLP", "Boosting", "Dixon-Coles", "Average closing"]}
    v.update({
        "lr_test": num(t["LR"]["log_loss"]), "avg_test": num(t["Average closing"]["log_loss"]),
        "elo_test": num(t["Elo rule"]["log_loss"]), "mlp_test": num(t["MLP"]["log_loss"]),
        "dc_test": num(t["Dixon-Coles"]["log_loss"]), "shares_test": num(t["Historical shares"]["log_loss"]),
        "lr_test_skill": pct(t["LR"]["skill_vs_shares"]), "avg_test_skill": pct(t["Average closing"]["skill_vs_shares"]),
        "lr_test_acc": pct(t["LR"]["accuracy"]), "avg_test_acc": pct(t["Average closing"]["accuracy"]),
        "home_share_test": pct(t["Always home"]["accuracy"]),
        "lr_test_1": num(t["LR"][f"ll_{TEST_SEASONS[0]}"]), "lr_test_2": num(t["LR"][f"ll_{TEST_SEASONS[1]}"]),
        "avg_test_1": num(t["Average closing"][f"ll_{TEST_SEASONS[0]}"]),
        "avg_test_2": num(t["Average closing"][f"ll_{TEST_SEASONS[1]}"]),
    })
    test_cols = {"model": "Model", **{f"ll_{y}": season_label(y) for y in TEST_SEASONS},
                 "log_loss": "Mean log loss", "skill_vs_shares": "Skill", "accuracy": "Accuracy"}
    test_fmt = {**{c: loss_cell for c in test_cols if c.startswith("ll_") or c == "log_loss"},
                "skill_vs_shares": share_cell, "accuracy": share_cell}
    shown = test.assign(model=test["model"].replace({"Average closing": "Average closing odds"}))
    v["table_test"] = html_table(shown, test_cols, test_fmt)

    v["gap_bk_val"] = signed(_finite(lr_val["log_loss"], "lr_val")
                             - _finite(row(val, "model", "Pinnacle closing", "layer2_results")["log_loss"], "pin_val"))

    comps = read_table(tables, "test_comparisons")
    c = {name: row(comps, "comparison", name, "test_comparisons") for name in
         ["LR minus Elo rule", "LR minus Average closing", "LR minus MLP", "LR minus Pinnacle closing",
          "Average closing minus Pinnacle closing"]}
    v["gap_bk_test"] = signed(c["LR minus Average closing"]["mean_diff"])
    v.update({"cmp_lr_elo": ci_text(c["LR minus Elo rule"]), "cmp_lr_avg": ci_text(c["LR minus Average closing"]),
              "cmp_lr_mlp": ci_text(c["LR minus MLP"]), "cmp_lr_pin": ci_text(c["LR minus Pinnacle closing"]),
              "cmp_avg_pin": ci_text(c["Average closing minus Pinnacle closing"])})
    comp_view = comps.assign(
        ci=[ci_text(r) for _, r in comps.iterrows()],
        verdict=["tie (CI includes 0)" if bool(r["includes_zero"]) else
                 ("first is better" if r["mean_diff"] < 0 else "first is worse") for _, r in comps.iterrows()],
        comparison=comps["comparison"].str.replace("Average closing", "Average closing odds"))
    v["table_comparisons"] = html_table(comp_view, {"comparison": "Comparison", "matches": "Matches",
                                                    "ci": "Mean difference [95% CI]", "verdict": "Reading"},
                                        {"ci": lambda s: s})

    pin = read_table(tables, "test_results_pinnacle_subset")
    v.update({"n_pin": str(int(row(pin, "model", "LR", "pinnacle")["matches"])),
              "lr_pin_sub": num(row(pin, "model", "LR", "pinnacle")["log_loss"]),
              "pin_sub": num(row(pin, "model", "Pinnacle closing", "pinnacle")["log_loss"]),
              "avg_pin_sub": num(row(pin, "model", "Average closing", "pinnacle")["log_loss"])})

    conf = read_table(tables, "test_confusion_lr").set_index("actual")
    v["table_confusion"] = html_table(
        conf.reset_index().rename(columns={"actual": "Actual"}),
        {"Actual": "Actual ↓ / predicted →", "H": "Home", "D": "Draw", "A": "Away"},
        {"Actual": lambda s: {"H": "Home win", "D": "Draw", "A": "Away win"}[s]})
    v["lr_draw_picks"] = str(int(conf["D"].sum()))
    draws = read_table(tables, "test_draws_and_spread")
    v.update({"n_draws": str(int(row(draws, "model", "LR", "draws")["draws"])),
              "lr_max_pd": pct(row(draws, "model", "LR", "draws")["max_pD"], 0),
              "avg_max_pd": pct(row(draws, "model", "Average closing", "draws")["max_pD"], 0),
              "lr_draw_recall": pct(row(draws, "model", "LR", "draws")["draw_recall"], 0)})

    calib = read_table(tables, "test_calibration_lr")
    worst_bin = calib[calib["outcome"] == "H"].assign(gap=lambda d: d["mean_predicted"] - d["observed"])
    worst_bin = worst_bin[worst_bin["matches"] >= 30].sort_values("gap").iloc[-1]
    v.update({"cal_bin": f"{pct(worst_bin['bin_low'], 0)}–{pct(worst_bin['bin_high'], 0)}",
              "cal_pred": pct(worst_bin["mean_predicted"], 0), "cal_obs": pct(worst_bin["observed"], 0),
              "cal_n": str(int(worst_bin["matches"]))})

    # Features
    imp = read_table(tables, "permutation_importance")
    v.update({f"imp_{g.lower()}": signed(row(imp, "group", g, "importance")["rise_mean"]) for g in
              ["Elo", "Form", "Context"]})
    v["table_importance"] = html_table(
        imp, {"group": "Feature group", "columns": "Columns", "rise_mean": "Rise in log loss when shuffled"},
        {"rise_mean": lambda x: signed(x)})
    early = read_table(tables, "early_season_test").iloc[0]
    v["cmp_early"] = ci_text(early)
    win = read_table(tables, "window_choice").iloc[0]
    v["cmp_window"] = ci_text(win)
    ek = read_table(tables, "elo_k_in_model")
    best_k = ek.loc[ek["log_loss"].idxmin()]
    v["elo_k_best"] = str(int(best_k["K"]))
    v["elo_k_diff"] = signed(best_k["best_minus_K50"])

    # Learning vs irreducible error
    lc = read_table(tables, "learning_curve")
    for m in ["LR", "MLP"]:
        for s in ["1", "2", "4", "all"]:
            v[f"lc_{m.lower()}_{s}"] = num(row(lc[lc["model"] == m], "train_seasons", s, "learning_curve")["log_loss"])
    heat = read_table(tables, "error_heatmap_summary").iloc[0]
    v.update({"heat_corr": num(heat["mean_pairwise_loss_correlation"], 2),
              "heat_corr_min": num(heat["min_pairwise_loss_correlation"], 2),
              "heat_hard_share": pct(heat["hardest_10pct_share_of_total_loss_LR"], 0)})
    gap = read_table(tables, "logreg_train_vs_test")
    v["gap_1"] = signed(row(gap, "season", TEST_SEASONS[0], "train_vs_test")["gap"], 3)
    v["gap_2"] = signed(row(gap, "season", TEST_SEASONS[1], "train_vs_test")["gap"], 3)

    # Groups and worst misses
    grp = read_table(tables, "test_errors_by_group")
    grp_view = grp[grp["grouping"] != "Season"]
    v["table_groups"] = html_table(
        grp_view.assign(group=grp_view["group"].str.capitalize()),
        {"group": "Matches", "matches": "N", "LR": "LR", "Average closing": "Bookmakers",
         "LR_minus_bookmaker": "LR − bookmakers"},
        {"LR": num, "Average closing": num, "LR_minus_bookmaker": lambda x: signed(x)})
    v["gap_promoted"] = signed(row(grp, "group", "promoted team involved", "groups")["LR_minus_bookmaker"], 3)
    v["gap_established"] = signed(row(grp, "group", "established only", "groups")["LR_minus_bookmaker"], 3)
    big = read_table(tables, "big_clubs")
    v["big_n"] = str(int(big.groupby("Season")["big"].sum().iloc[0]))

    worst = read_table(tables, "test_worst_lr")
    if worst["what_happened"].isna().any():
        raise BuildError("test_worst_lr: a match has no 'what happened' note")
    v.update({"n_worst": str(len(worst)), "worst_away": str(int((worst["FTR"] == "A").sum())),
              "worst_bk_min": pct(worst["bookmaker_p_actual"].min(), 0),
              "worst_bk_max": pct(worst["bookmaker_p_actual"].max(), 0)})

    def source_cell(url):
        """Format the source cell of the worst-misses table.

        Args:
            url (object): Match-report URL, or NaN/blank if none.

        Returns:
            str: An HTML link labelled "report", or "none found".
        """
        if pd.isna(url) or not str(url).strip():
            return "none found"
        return f'<a href="{html.escape(str(url))}">report</a>'

    v["table_worst"] = html_table(
        worst.assign(match=worst["HomeTeam"] + " " + worst["score"] + " " + worst["AwayTeam"]),
        {"Date": "Date", "match": "Match", "p_actual": "LR gave the result", "bookmaker_p_actual": "Bookmakers gave",
         "loss": "Log loss", "what_happened": "What happened", "source": "Source"},
        {"p_actual": lambda x: pct(x), "bookmaker_p_actual": lambda x: pct(x), "loss": lambda x: num(x, 3),
         "source": source_cell})
    return v


def render(template_text, values):
    """Fill the template; stop on any missing or unused value.

    Args:
        template_text (str): Template with ``$name`` placeholders
            (``$$`` for a literal dollar sign).
        values (dict[str, str]): Placeholder values.

    Returns:
        str: The filled page.

    Raises:
        BuildError: A placeholder has no value, a value is empty, or a
            value is never used by the template.
    """
    tpl = string.Template(template_text)
    used = set(tpl.get_identifiers())
    empty = sorted(k for k, x in values.items() if x is None or str(x).strip() == "")
    if empty:
        raise BuildError(f"empty values: {empty}")
    missing = sorted(used - set(values))
    if missing:
        raise BuildError(f"template placeholders with no value: {missing}")
    unused = sorted(set(values) - used)
    if unused:
        raise BuildError(f"values never used by the template: {unused}")
    return tpl.substitute(values)


def build(tables=TABLES, figures=FIGURES, out_dir=DOCS, template=TEMPLATE, repo_url=REPO_URL):
    """Build the report page into ``out_dir``.

    Args:
        tables (pathlib.Path): Folder of CSVs from run_all.py.
        figures (pathlib.Path): Folder of PNGs from run_all.py.
        out_dir (pathlib.Path): Output folder (``docs/`` for GitHub
            Pages).
        template (pathlib.Path): HTML template.
        repo_url (str): Public URL of the code repository.

    Returns:
        pathlib.Path: Path of the written ``index.html``.

    Raises:
        BuildError: A value, table, figure or the repo URL is missing.
    """
    values = collect_values(tables, repo_url)
    page = render(Path(template).read_text(encoding="utf-8"), values)
    missing = [f for f in PAGE_FIGURES if not (Path(figures) / f).exists()]
    if missing:
        raise BuildError(f"missing figures {missing}; run python src/run_all.py")
    out_dir = Path(out_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    for f in PAGE_FIGURES:
        shutil.copy2(Path(figures) / f, out_dir / "figures" / f)
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    index = out_dir / "index.html"
    index.write_text(page, encoding="utf-8")
    return index


if __name__ == "__main__":
    print(f"wrote {build()}")
