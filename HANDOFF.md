# Handoff

Current state of the project, for the agent starting the next chat.
Rewritten at the end of every layer (see `CLAUDE.md`). History is in `LOG.md`.

**Last updated:** 2026-12-10, end of Layer 4 (approved by the student).
**Next:** Layer 5 — Webpage, README, deployment (`PLAN.md` §6 Layer 5, §10).
The student is **short on time**: keep Layer 5 lean (one clean report page,
README, clean rebuild). Layer 6 (live page) comes after, only if time allows.

Read `CLAUDE.md`, then this file, then `PLAN.md`, then `LOG.md` before starting.
Raise decisions **one at a time**, concisely (LOG #32).

---

## Status by layer

| Layer | Status |
|---|---|
| 0 — Setup and exploration | Complete. |
| 1 — Backbone | Complete. |
| 2 — More models | Complete. |
| 3 — Team style (Understat) | Skipped → Optional (LOG #37). |
| 4 — Final test and error analysis | **Complete** (2026-12-10). 128 tests pass. |
| 5 — Webpage, README, deployment | Not started. **Start here.** Also holds the `run_all.py` integration test (LOG #39). |
| 6 — Live page | Not started. |

## What exists now

| Path | What it is |
|---|---|
| `src/run_all.py` | **One command** rebuilds every table and figure (~8 min). Layers 1–2, then Layer 4: validation checks, frozen test, error analysis. Stops if a grid or rule picks a setting other than `config.py`, if the test changes any pre-test feature, or if any model beats a bookmaker on the test set. |
| `src/layer4.py` | Layer 4 steps: `run_validation_checks` (learning curve LR + MLP, group permutation importance), `all_data` (writes `test_settings.csv`, **then** loads test seasons with `allow_test=True`), `check_same_history` (no look-ahead), `run_test` (all models, Pinnacle subset, bootstrap, too-good check, LR train vs test), `run_error_analysis`. `python src/layer4.py` runs only Layer 4 (~1.5 min). |
| `src/analysis.py` | Helpers: `last_seasons_predictor`, `learning_curve`, `group_permutation_importance`, `season_start_big_clubs`, `add_match_groups`, `group_errors`, `most_confident_wrong`, `calibration_table`, `confusion_table`. |
| `src/figures.py` | Static PNGs (matplotlib, validated palette): learning curve, calibration + spread, error heatmap. |
| `data/notes/test_worst_lr_notes.csv` | **Hand-written** one-line "what happened" + source URL for LR's 10 worst test matches (text only, no numbers). One is "Not verified" (Man City 1-2 Aston Villa, 2026-05-24: no report found). |
| `outputs/tables/` | 40 CSVs. Layer 4: `learning_curve`, `permutation_importance`, `test_settings`, `test_results`, `test_results_pinnacle_subset`, `test_comparisons`, `logreg_train_vs_test`, `test_predictions` (per match, every model), `big_clubs`, `test_errors_by_group`, `test_worst_lr`, `error_heatmap_summary`, `test_calibration_lr`, `test_confusion_lr`, `test_confusion_bookmaker`, `test_draws_and_spread`. |
| `outputs/figures/` | `learning_curve.png`, `calibration_lr.png`, `error_heatmap.png`. No other figures yet (Layer 5 decides what else the page needs). |
| `tests/` | 128 tests (~75 s). Layer 4 adds `test_analysis.py` (15) and `test_layer4.py` (4, incl. a **planted look-ahead** and the too-good flag). |

## Commands

```bash
# from epl-predictor/  (Windows; Git Bash paths shown)
.venv/Scripts/python -m pytest -q        # 128 tests, ~75 s
.venv/Scripts/python src/run_all.py      # every table and figure, ~8 min
```

## Key numbers

**Walk-forward validation** (1,140 matches, 2021-22 → 2023-24): LR 0.9514 (best),
MLP 0.9528, boosting 0.9616, Dixon-Coles 0.9616, Elo rule 0.9673, historical
shares 1.0582, Pinnacle 0.9328. Table: `layer2_results.csv`.

**Final test** (2024-25 + 2025-26, 760 matches, opened once, settings frozen):

| Model | 2024-25 | 2025-26 | Log loss | Skill | Accuracy |
|---|---|---|---|---|---|
| Historical shares | 1.0811 | 1.0838 | 1.0824 | 0% | 41.7% |
| Elo rule | 0.9878 | 1.0339 | 1.0108 | 6.6% | 52.1% |
| **LR (headline, LOG #40)** | 0.9849 | 1.0351 | **1.0100** | 6.7% | 50.7% |
| MLP | 0.9841 | 1.0381 | 1.0111 | 6.6% | 50.3% |
| Boosting | 1.0084 | 1.0443 | 1.0264 | 5.2% | 51.3% |
| Dixon-Coles | 0.9798 | 1.0329 | 1.0063 | 7.0% | 49.7% |
| **Average closing odds** (benchmark) | 0.9667 | 1.0118 | **0.9893** | 8.6% | 52.5% |

Pinnacle subset (590 matches; Pinnacle odds missing for the last 170 of 2025-26,
LOG #44): LR 0.9994, Pinnacle 0.9769, average odds 0.9752.

Bootstrap (95% CI, negative = first better): LR − Elo rule −0.0008 [−0.0141, +0.0133]
(tie); LR − MLP −0.0011 [−0.0073, +0.0053] (tie); LR − average odds +0.0208
[+0.0069, +0.0346]; LR − Pinnacle +0.0213 [+0.0056, +0.0369]; average − Pinnacle
−0.0012 [−0.0029, +0.0004] (tie, justifies average odds on the live page).

**Reading for the webpage:**
- Test seasons were harder for everyone (shares 1.058 → 1.082; home wins 45.8% → 41.7%;
  Pinnacle 0.933 → 0.977). LR's gap to the bookmakers held (≈0.019 → 0.021), so the
  drop in skill (10.1% → 6.7%) is mostly the seasons, not overfitting.
- LR no longer beats the Elo rule on test (it did on validation by 0.016): form adds
  little out of sample. Honest negative result.
- Dixon-Coles was best of our models on test but was **not** chosen (would be
  choosing on the test set); it stays a comparison.
- No "too good to be true" flag.

**Learning curve** (validation, mean log loss by training seasons 1 / 2 / 4 / all):
LR 1.0144 / 0.9724 / 0.9531 / 0.9514 (flat after ~4 → mostly irreducible error);
MLP 0.9958 / 0.9701 / 0.9602 / 0.9528 (still improving → data-hungry).

**Permutation importance** (LR, groups, rise in log loss): Elo +0.215, form +0.030,
context +0.0003 (≈0; rest days, promoted flag, season progress add nothing). Elo's
rise exceeds LR's total skill because shuffled ratings make confident wrong predictions.

**Error analysis** (test):
- Big clubs (top 6 Elo at season start): 2024-25 Man City, Arsenal, Liverpool,
  Chelsea, Aston Villa, Man United; 2025-26 Brighton replaces Man United.
- LR − bookmaker gap is largest for matches with a promoted team (+0.029; the
  bookmakers know summer signings) and small vs small (+0.028); smallest for big vs
  big (+0.011, only 60 matches) and big vs small (+0.015).
- 10 worst LR misses: all upsets the bookmakers also missed (they gave the result
  8–18%); 9 of 10 away wins; 3 red cards; 4 promoted sides winning away.
- Heatmap: per-match losses correlate 0.92 on average across models (min 0.88);
  hardest 10% of matches = 19% of LR's loss → shared, irreducible upsets.
- Calibration good from 10% to 60%; overconfident on strong home favourites
  (0.7–0.8 bin: 75% predicted, 59% happened, 69 matches); under-predicts draws in
  one-sided matches. Draw recall 0% for LR and bookmakers (max draw probability
  34% / 32%): normal in football, and why log loss is the main metric.
- LR train vs test gap +0.026 (2024-25), +0.074 (2025-26, the harder season).

## Decisions made in Layer 4 (see LOG.md)

| # | Decision |
|---|---|
| 40 | Headline model **LR**; all models scored on test for comparison only. |
| 41 | Test protocol **walk-forward** (as validation); settings frozen in `test_settings.csv`. |
| 42 | Learning curve LR + MLP (last 1/2/4/all seasons); permutation importance LR by group (Elo / form / context); validation only. |
| 43 | Error analysis "lean full"; big clubs = top 6 Elo at season start. |
| 44 | Benchmark on test: **average closing odds** (all 760); Pinnacle on its 590-match subset. |

## Known issues and findings

- **Pinnacle odds stop on 2026-01-17** in the football-data 2025-26 file (LOG #44).
  The live page already uses average odds (LOG #5).
- **Context features add nothing** (permutation ≈ 0) but stay in the frozen model.
- **LR ≈ Elo rule on test**; the form inputs did not carry over.
- No **student hand-check** of a Layer 4 value yet. Suggested: Arsenal 0-1 West Ham
  (2025-02-22), LR gave the away win 0.056 → loss −ln 0.056 = 2.887 (`test_worst_lr.csv`).
- `run_all.py` re-scores the test seasons on every run (reproducibility, no tuning;
  LOG #41). Never change a setting after looking at test results.
- Earlier items still open: MLP seed sensitivity (0.950–0.959 on validation); early-season
  weakness of N = 10; Dixon-Coles reacts slowly; xG/style untested (LOG #37); `layer4.HEADLINE`
  is unused (documents LOG #40); "§" prints as "�" in the Windows console.

## Open questions for Layer 5 (raise one at a time, concisely)

1. **Page tool and hosting:** plain HTML template filled by Python (e.g. Jinja2, would be a
   new dependency) vs Python string templates; GitHub Pages from `site/` or `docs/`.
2. **Page content and order** (PLAN §10): which tables and figures go on the page; which
   extra figures (if any) are worth the time (e.g. a results bar chart).
3. **README scope** and the `run_all.py` integration test design (small sample, PLAN §9).
4. Before publishing: clean rebuild in a fresh venv; student pushes and publishes
   (agent never does, CLAUDE.md); incognito URL check.

## Housekeeping

- Git: Layer 0 = `master` (`81745b1`); Layer 1 = branch `layer-1` (`499475d`); Layer 2 =
  branch `layer-2` (`137642d`); Layer 4 = branch `layer-4` (`5103719`, checked out).
  Commit only when the student asks (suggest a `layer-5` branch). Nothing is pushed.
- Test seasons have now been opened (Layer 4). Do not tune anything on them.
- No README yet (Layer 5). `site/` and `docs/` folders exist and are empty.

## First steps for Layer 5

1. Read the files above; run `python -m pytest` (expect 128 passed) and
   `python src/run_all.py` (~8 min; expect the numbers above).
2. Raise the open questions one at a time, starting with page tool and hosting.
3. Build the page from Python-filled templates (no hand-typed numbers; the build
   stops if a value is missing), credit data sources, write the README.
4. Integration test, clean rebuild, then hand over to the student to publish.
