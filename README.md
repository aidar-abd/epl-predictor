# Premier League match predictor

A machine-learning model that gives home-win / draw / away-win probabilities for a
Premier League match before kickoff. It is evaluated on two seasons it never saw and
compared with simple non-AI rules and with bookmakers' closing odds.

**Report page:** https://aidar-abd.github.io/epl-predictor/
(MIT 15.561, Fall 2026, HW 4.)

Every number, table and figure on the page is produced by the code in this repository
from the data in this repository. No number on the page is typed by hand.

## Reproduce everything

Requires **Python 3.13** (tested with 3.13.15). From the repository root:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python -m pytest              # all tests, ~1.5 min
python src/run_all.py         # every table, figure and the page, ~8 min
```

`run_all.py` writes the tables to `outputs/tables/`, the figures to `outputs/figures/`
and the page to `docs/index.html`. Random seeds are fixed, so a rerun gives
byte-identical tables and figures. The run also checks itself and **stops** if:

- a tuning grid now picks a different setting from the one saved in `src/config.py`;
- opening the test seasons changes any earlier feature (look-ahead check);
- any model beats the bookmakers on the test seasons ("too good to be true": assume a bug);
- the page is missing any value, table or figure.

To rebuild only the page from existing outputs (seconds): `python src/build_site.py`.

The raw data is already in `data/raw/`. To download it again (completed seasons are
never overwritten): `python src/download_data.py`.

## Where each part of the page comes from

| Page item | Output | Made by |
|---|---|---|
| Validation table (section 6) | `outputs/tables/layer2_results.csv` | `run_all.layer2_results` |
| Feature-group importance (section 5) | `permutation_importance.csv` | `layer4.run_permutation_importance` |
| Form window, early-season and Elo K checks (section 5) | `window_choice.csv`, `early_season_test.csv`, `elo_k_in_model.csv` | `run_all.main`, `run_early_season`, `run_elo_k_check` |
| Test results table and chart (section 7) | `test_results.csv`, `figures/test_results.png` | `layer4.run_test`, `figures.results_figure` |
| Bootstrap comparisons, Pinnacle subset | `test_comparisons.csv`, `test_results_pinnacle_subset.csv` | `layer4.run_test` |
| Calibration figure, confusion matrix, draws | `figures/calibration_lr.png`, `test_calibration_lr.csv`, `test_confusion_lr.csv`, `test_draws_and_spread.csv` | `layer4.run_error_analysis` |
| Learning curve (section 10) | `learning_curve.csv`, `figures/learning_curve.png` | `layer4.run_learning_curve` |
| Error heatmap, train vs test gap | `figures/error_heatmap.png`, `error_heatmap_summary.csv`, `logreg_train_vs_test.csv` | `layer4.run_error_analysis`, `layer4.run_test` |
| Errors by group, big clubs | `test_errors_by_group.csv`, `big_clubs.csv` | `layer4.run_error_analysis` |
| 10 worst misses | `test_worst_lr.csv` (notes from `data/notes/test_worst_lr_notes.csv`) | `layer4.run_error_analysis` |
| Data counts and seasons | `data/raw/football-data/` | `build_site.collect_values` |

Per-match test predictions for every model are in `outputs/tables/test_predictions.csv`.

## Data and credits

- **[football-data.co.uk](https://www.football-data.co.uk/englandm.php)**: Premier League
  results, match statistics and bookmakers' closing odds, 2010-11 to 2025-26
  (column meanings: [notes.txt](https://www.football-data.co.uk/notes.txt)). Files are
  stored unchanged in `data/raw/football-data/`; `manifest.csv` records each download's
  date and SHA-256 hash.
- **Match reports** for the 10 worst misses are linked per match in
  `data/notes/test_worst_lr_notes.csv` (one line each, written by hand, text only).
- No API keys or secrets are needed or stored.

## How the evaluation works

- **Split by time:** 2010-11 to 2014-15 only warm up the Elo ratings; models train from
  2015-16; settings were chosen with walk-forward validation on 2021-22 to 2023-24; the
  test seasons 2024-25 and 2025-26 were opened once, at the end, with settings frozen
  (`outputs/tables/test_settings.csv`).
- **No leakage:** every feature uses only matches played before kickoff; bookmaker odds
  are a benchmark, never an input.
- **Metric:** log loss (the same for tuning and reporting); paired bootstrap 95%
  confidence intervals for differences between models.

## Repository layout

```
src/
  config.py         settings: league, seasons, chosen model settings, paths
  download_data.py  download football-data CSVs (with a manifest)
  load_data.py      load and validate the raw CSVs
  elo.py            Elo ratings and the Elo-rule baseline
  features.py       form and context features (earlier matches only)
  baselines.py      historical shares, always home, bookmaker odds -> probabilities
  models.py         logistic regression, gradient boosting, small neural network
  dixon_coles.py    Dixon-Coles goals model
  evaluate.py       log loss, walk-forward validation, paired bootstrap
  analysis.py       learning curve, permutation importance, error-analysis helpers
  layer4.py         final test and error analysis
  figures.py        static figures (matplotlib)
  build_site.py     fills site/template.html -> docs/index.html
  run_all.py        one command: every output above
site/template.html  page template (placeholders only, no numbers)
docs/               generated page (GitHub Pages serves this folder)
tests/              pytest tests (unit, recomputation, error handling, planted
                    look-ahead bug, end-to-end pipeline, page build)
data/raw/           raw data, never edited
data/notes/         hand-written notes on the worst misses
outputs/            generated tables and figures
notebooks/          data exploration (Layer 0)
```

## How AI was used

The code, tests, page text and this README were written with Claude Code (an AI coding
agent), under the student's direction. The student chose the problem, data, features,
models, metrics and settings, and approved each step. `CLAUDE.md` holds the rules the
agent followed, `PLAN.md` the plan, and `LOG.md` every decision with who made it and
where the student pushed back.
