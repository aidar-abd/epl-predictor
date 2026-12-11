import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import build_site as b  # noqa: E402
from config import FIGURES, TABLES  # noqa: E402
from figures import results_figure  # noqa: E402

URL = "https://github.com/example/epl-predictor"


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    """Build the page once in a temp folder; return (folder, HTML)."""
    out = tmp_path_factory.mktemp("docs")
    index = b.build(out_dir=out, repo_url=URL)
    return out, index.read_text(encoding="utf-8")


@pytest.fixture
def tables_copy(tmp_path):
    """Copy outputs/tables/ to a temp folder that a test may damage."""
    dst = tmp_path / "tables"
    shutil.copytree(TABLES, dst)
    return dst


def test_page_builds_with_every_placeholder_filled(page):
    out, text = page
    assert not re.search(r"\$[A-Za-z_{]", text)
    assert "nan" not in re.sub(r"<[^>]+>", " ", text).lower().split()
    assert (out / ".nojekyll").exists()
    for f in b.PAGE_FIGURES:
        assert (out / "figures" / f).stat().st_size > 0
        assert f'src="figures/{f}"' in text  # relative paths, so it works under the Pages subpath


def test_page_numbers_match_the_tables(page):
    """Read the CSVs directly and find their values on the page."""
    _, text = page
    test = pd.read_csv(TABLES / "test_results.csv").set_index("model")
    for model in ["LR", "Average closing", "Elo rule", "Historical shares"]:
        assert f"{test.loc[model, 'log_loss']:.4f}" in text, model
    comps = pd.read_csv(TABLES / "test_comparisons.csv").set_index("comparison")
    row = comps.loc["LR minus Average closing"]
    assert f"+{row['mean_diff']:.4f} [+{row['ci_low']:.4f}, +{row['ci_high']:.4f}]" in text
    worst = pd.read_csv(TABLES / "test_worst_lr.csv")
    assert f"{worst['loss'].iloc[0]:.3f}" in text
    assert URL in text and "football-data.co.uk" in text


def test_render_stops_on_missing_unused_or_empty_values():
    with pytest.raises(b.BuildError, match="no value"):
        b.render("a $x and $y", {"x": "1"})
    with pytest.raises(b.BuildError, match="never used"):
        b.render("a $x", {"x": "1", "y": "2"})
    with pytest.raises(b.BuildError, match="empty"):
        b.render("a $x", {"x": " "})
    assert b.render("costs $$5, $x", {"x": "1"}) == "costs $5, 1"


def test_number_formatters_refuse_missing_values():
    for bad in [np.nan, np.inf, None, "abc"]:
        with pytest.raises(b.BuildError):
            b.num(bad)
    assert b.signed(-0.0008) == "−0.0008" and b.signed(0.02) == "+0.0200"
    assert b.loss_cell(np.inf) == "∞*"


def test_build_stops_on_a_missing_value(tables_copy, tmp_path):
    t = pd.read_csv(tables_copy / "test_results.csv")
    t.loc[t["model"] == "LR", "log_loss"] = np.nan
    t.to_csv(tables_copy / "test_results.csv", index=False)
    with pytest.raises(b.BuildError, match="not finite"):
        b.build(tables=tables_copy, out_dir=tmp_path / "out", repo_url=URL)
    assert not (tmp_path / "out" / "index.html").exists()  # nothing half-written


def test_build_stops_on_a_missing_row_or_table(tables_copy, tmp_path):
    t = pd.read_csv(tables_copy / "test_results.csv")
    t[t["model"] != "Elo rule"].to_csv(tables_copy / "test_results.csv", index=False)
    with pytest.raises(b.BuildError, match="Elo rule"):
        b.build(tables=tables_copy, out_dir=tmp_path / "out", repo_url=URL)
    t.to_csv(tables_copy / "test_results.csv", index=False)  # restore, then drop a whole table
    (tables_copy / "test_comparisons.csv").unlink()
    with pytest.raises(b.BuildError, match="missing table"):
        b.collect_values(tables_copy, URL)


def test_build_stops_on_a_missing_figure_or_placeholder_url(tmp_path):
    figs = tmp_path / "figs"
    shutil.copytree(FIGURES, figs)
    (figs / "test_results.png").unlink()
    with pytest.raises(b.BuildError, match="missing figures"):
        b.build(figures=figs, out_dir=tmp_path / "out", repo_url=URL)
    with pytest.raises(b.BuildError, match="REPO_URL"):
        b.collect_values(TABLES, "https://github.com/<github-user>/epl-predictor")


def test_results_figure_needs_the_headline_and_benchmark(tmp_path):
    results = pd.read_csv(TABLES / "test_results.csv")
    comps = pd.read_csv(TABLES / "test_comparisons.csv")
    with pytest.raises(KeyError):
        results_figure(results[results["model"] != "LR"], comps, tmp_path / "x.png")
    results_figure(results, comps, tmp_path / "ok.png")  # the infinite "Always home" row is left out
    assert (tmp_path / "ok.png").stat().st_size > 0
