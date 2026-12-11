# Handoff

Current state of the project, for the agent starting the next chat.
Rewritten at the end of every layer (see `CLAUDE.md`). History is in `LOG.md`.

**Last updated:** 2026-12-10, end of Layer 2 (approved by the student).
**Next:** Layer 4 — Final test and error analysis (`PLAN.md` §6).
**Layer 3 (Understat) was skipped and moved to "Optional"** (LOG #37): the scrape
fails at the source. The student is **short on time** (a few hours): keep Layer 4
lean and leave time for Layer 5 (webpage, README).

Read `CLAUDE.md`, then this file, then `PLAN.md`, then `LOG.md` before starting.
Raise decisions **one at a time**, concisely (the student asked for shorter
decision write-ups, LOG #32).

---

## Status by layer

| Layer | Status |
|---|---|
| 0 — Setup and exploration | Complete. |
| 1 — Backbone | Complete. |
| 2 — More models | **Complete** (2026-12-10). 109 tests pass. |
| 3 — Team style (Understat) | **Skipped → Optional** (LOG #37). |
| 4 — Final test and error analysis | Not started. **Start here.** |
| 5 — Webpage, README, deployment | Not started. Also holds the `run_all.py` integration test (LOG #39). |
| 6 — Live page | Not started. |

## What exists now

| Path | What it is |
|---|---|
| `src/config.py` | Settings. Layer 2 adds the chosen settings: `BOOST_DEPTH = 1`, `BOOST_MIN_LEAF = 50`, `MLP_LAYERS = (2,)`, `MLP_ALPHA = 0.1`, `DC_XI = 0.002`, and `N_JOBS = -1` (parallel fits; results do not depend on it). |
| `src/models.py` | LR (LOG #19); gradient boosting = scikit-learn `HistGradientBoostingClassifier`, lr 0.05, early stopping on log loss (LOG #23, #26, #27); MLP = scikit-learn `MLPClassifier` trained epoch by epoch with **our own early stopping on holdout log loss** (`fit_one_mlp`, LOG #28), 5 seeds averaged (`fit_mlp`, `predict_mlp`, `mlp_predictor`). All predictors: `predict(train, score) -> (n, 3)` H/D/A. |
| `src/dixon_coles.py` | Own Dixon-Coles (LOG #25, #31): attack/defence per Premier League **spell**, home advantage, ρ; time weights exp(−ξ·days); penalty toward starting values (league average; promoted spells start at the relegated teams' average); **refit weekly** on matches before that Monday; scorelines up to 15–15. `DixonColesHistory`, `dixon_coles_predictor(xi)`. |
| `src/features.py` | Adds `early_season_features` / `EARLY_COLUMNS` (tested and **dropped**, LOG #33; kept only for the reproducible test). |
| `src/evaluate.py` | Adds `validation_curve` (any grid on walk-forward, optional `n_jobs`) and `choose_simplest` (LOG #26 rule). |
| `src/run_all.py` | **One command, ~6–7 min** (parallel, LOG #36/#38). Layer 1 sections, then: early-season test, Elo K as model input, boosting, MLP, Dixon-Coles, and the combined `layer2_results.csv`. It **stops** if a grid picks a setting other than `config.py`, or if a dropped/kept result flips. Output is identical across runs. |
| `outputs/tables/` | 24 CSVs. Layer 2: `layer2_results`, `boosting_*` (4), `mlp_*` (4), `dc_*` (5, incl. `dc_hand_check`), `early_season_test`, `elo_k_in_model`. |
| `tests/` | 109 tests (~75 s): adds `test_dixon_coles.py` (13: known answers, gradient, parameter recovery, spells, promoted starts, **no look-ahead, planted leak, score shuffle**), boosting and MLP tests in `test_models.py` (incl. early-stopping recomputation and **label shuffle for every model type**), tuning helpers in `test_evaluate.py`, early-season columns in `test_features.py`. |

## Commands

```bash
# from epl-predictor/  (Windows; Git Bash paths shown)
.venv/Scripts/python -m pytest -q        # 109 tests, ~80 s
.venv/Scripts/python src/run_all.py      # every Layer 1-2 number and table, ~6-7 min
```

## Key numbers (walk-forward validation, 1,140 matches, 2021-22 → 2023-24)

| Model | 2021-22 | 2022-23 | 2023-24 | Mean log loss | Accuracy |
|---|---|---|---|---|---|
| Historical shares | 1.0695 | 1.0510 | 1.0540 | 1.0582 | 45.8% |
| Elo rule (K 50, H 75) | 0.9803 | 0.9707 | 0.9509 | 0.9673 | 54.8% |
| **LR, Elo + form + context (N = 10)** | 0.9598 | 0.9706 | 0.9239 | **0.9514** | 55.8% |
| MLP (2 units, L2 0.1, 5 seeds) | 0.9671 | 0.9688 | 0.9225 | 0.9528 | 56.0% |
| Gradient boosting (depth 1, leaf 50) | 0.9697 | 0.9686 | 0.9465 | 0.9616 | 56.0% |
| Dixon-Coles (ξ 0.002) | 0.9525 | 1.0074 | 0.9249 | 0.9616 | 54.8% |
| Pinnacle closing (benchmark) | 0.9367 | 0.9622 | 0.8995 | 0.9328 | 57.6% |

Skill vs historical shares: LR 10.1%, MLP 10.0%, boosting and Dixon-Coles 9.1%,
Elo rule 8.6%, Pinnacle 11.9%. Table: `outputs/tables/layer2_results.csv`.

Paired bootstrap (95% CI, negative = first better):
- MLP − LR +0.0014 [−0.0057, +0.0087] (tie); boosting − LR +0.0102 [−0.0001, +0.0208];
  Dixon-Coles − LR +0.0102 [−0.0035, +0.0240].
- MLP − boosting −0.0088 [−0.0173, −0.0005]; MLP − Elo rule −0.0145 [−0.0231, −0.0055].
- Every model is behind Pinnacle (+0.020 to +0.029, CIs exclude 0): **no "too good
  to be true" flag**.
- Tuned models' validation scores are slightly optimistic (picked on these seasons;
  LR was not tuned), LOG #26.

**Reading:** the simplest versions win everywhere (depth-1 trees, 2-unit network);
nothing beats logistic regression. Neither the early-season columns (LOG #33) nor
a different Elo K as model input (LOG #35) helped.

## Decisions made in Layer 2 (see LOG.md)

| # | Decision |
|---|---|
| 23 | Boosting library: scikit-learn `HistGradientBoostingClassifier` (no new package). |
| 24, 28 | MLP: scikit-learn `MLPClassifier`; **own early stopping on log loss** (scikit-learn's stops on accuracy). |
| 25, 31 | Dixon-Coles: own code; ξ tuned; weekly refit; promoted spells start at the relegated average; scorelines 15–15 (10–10 was not negligible). |
| 26 | Tuning: small fixed grids, simplest setting within 0.001 of the best, widen once if on an edge. |
| 27, 29, 30 | Results: boosting depth 1 / leaf 50; MLP grid widened to (1), (2); MLP (2) / 0.1. |
| 32, 33 | Early-season form × share test in LR: **dropped**. |
| 34, 35 | Elo K as model input (10–50): **keep 50** (K 40 ties). |
| 36, 38 | `run_all.py` parallel over settings: 14.8 → ~7 min, identical tables. |
| 37 | **Layer 3 skipped → Optional** (Understat scrape broken). |
| 39 | Part 5 trimmed: learning curve and permutation importance → **Layer 4**; integration test → **Layer 5**. |

## Known issues and findings

- **MLP seed sensitivity:** other 5-seed sets give 0.9502–0.9592 (spread 0.009,
  larger than most grid gaps). The MLP ≈ LR conclusion does not depend on it.
- **Dixon-Coles reacts slowly** (half-life ~1 year): bad 2022-23 (teams whose level
  changed: Newcastle, Chelsea, Brentford, Leicester, Liverpool). Not a promoted-team
  problem (it is slightly better than Elo for promoted teams early on).
- **Negative weight on recent points with Elo in LR:** only partly Elo over-reaction
  (shrinks with lower K but stays negative); mostly overlap with goal difference
  and shots (r = 0.93), LOG #35.
- **Early-season weakness of N = 10** (matches 1–5, LOG #20) stays a limitation.
- **Not used / limitations for the webpage:** xG and playing style (Understat
  scrape failed, LOG #37); cup and European matches in rest days; constant home
  advantage (2020-21 no crowds).
- Dixon-Coles "train vs validation" is not a clean overfitting measure (time-weighted model).
- Code notes (docstring reports): MLP stops silently at 2,000 epochs (max seen 758);
  Dixon-Coles convergence check could false-alarm if ρ sat on its ±0.25 bound (seen
  −0.10 to +0.07); `choose_simplest` returns `lowest` with ints as floats.
- `choose_window` breaks ties toward the first item of `WINDOW_CANDIDATES` (keep `[5, 10]`).
- The "§" in `run_all.py` headings prints as "�" in the Windows console (cosmetic).

## Open questions for Layer 4 (raise one at a time, concisely)

1. **Which model is "the" model** for the webpage and the live page: LR (best mean,
   simplest, interpretable) or MLP (tie)? All models can still be scored on the test
   set for comparison; decide before opening it.
2. **Test protocol:** e.g. train on 2015-16 → 2023-24 and score 2024-25; then
   2015-16 → 2024-25 and score 2025-26 (walk-forward, as in validation), or one fit
   for both. Freeze settings first; log them. `load_matches(..., allow_test=True)`
   opens the test seasons — **once**.
3. Learning curve design (moved from Layer 2): which models, how many training
   seasons (e.g. last 1, 2, 4, all), on validation only.
4. Permutation importance (moved from Layer 2): which model(s), on validation only.
5. Error analysis scope given the time left (PLAN Layer 4): errors by group,
   10 most confidently wrong matches, error heatmap, calibration and confusion
   matrix (PLAN §7). Also the average-odds vs Pinnacle check on the test seasons (LOG #5).

## Housekeeping

- Git: Layer 0 = `master` (`81745b1`); Layer 1 = one commit on branch `layer-1`.
  **Layer 2 is not committed** (working tree on `layer-1`). Commit only when the
  student asks (suggest a `layer-2` branch).
- Test seasons (2024-25, 2025-26) have **never been loaded**.
- No README yet (Layer 5).
- A throwaway `soccerdata` venv from the Understat probe lives in the session
  scratchpad, outside the project; nothing was added to `requirements.txt`.

## First steps for Layer 4

1. Read the files above; run `python -m pytest` (expect 109 passed) and
   `python src/run_all.py` (~6–7 min; expect the numbers above).
2. Raise the open questions one at a time, starting with the model choice and
   the test protocol; freeze and log all choices before loading the test seasons.
3. Run the learning curve and permutation importance on validation first.
4. Open the test seasons once; score all models + baselines + Pinnacle (and
   average odds); bootstrap the key comparisons; then the error analysis.
