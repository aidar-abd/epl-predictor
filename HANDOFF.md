# Handoff

Current state of the project, for the agent starting the next chat.
Rewritten at the end of every layer (see `CLAUDE.md`). History is in `LOG.md`.

**Last updated:** 2026-12-10, end of Layer 1 (approved by the student).
**Next:** Layer 2 — More models (`PLAN.md` §6).

Read `CLAUDE.md`, then this file, then `PLAN.md`, then `LOG.md` before starting.
Note the `CLAUDE.md` rule added in Layer 1: **raise one decision at a time** (LOG #7).

---

## Status by layer

| Layer | Status |
|---|---|
| 0 — Setup and exploration | Complete (Part B moved to Layer 3, LOG #4). |
| 1 — Backbone | **Complete** (2026-12-10). 83 tests pass; both hand-checks done. |
| 2 — More models | Not started. **Start here.** |
| 3–6 | Not started. |

## What exists now

| Path | What it is |
|---|---|
| `src/config.py` | Settings: league, season splits, paths, `ELO_K = 50`, `ELO_H = 75`, `WINDOW_CANDIDATES = [5, 10]`, `RANDOM_SEED = 2026`, `N_BOOTSTRAP = 2000`. |
| `src/load_data.py` | `load_matches(years)` = load + validate (row counts from the data, duplicates, FTR vs goals, numeric counts, one match per team per day, dates, team-name look-alikes). **Refuses test seasons** unless `allow_test=True`. |
| `src/evaluate.py` | `log_loss`, `match_log_loss`, `accuracy`, `skill_score`, `check_probs` (every prediction is checked), `walk_forward(df, predict)` (train 2015-16 → season−1, score 2021-22, 2022-23, 2023-24), `paired_bootstrap`. **Reuse for every model.** Predictor signature: `predict(train_df, score_df) -> (n, 3)` H/D/A. |
| `src/baselines.py` | Historical shares, always home (accuracy only, LOG #12), bookmaker odds → probabilities (proportional margin removal; missing odds → warning). |
| `src/elo.py` | Plain Elo (LOG #9, #13): start 1500 (2010-11), promoted teams inherit the relegated average, ⅓ pull-back each summer. `compute_elo(df, K, H)` gives `EloHome`, `EloAway`, `EloDiff`, `EloExpHome` before kickoff. Elo rule: H = (1−d)E, D = d, A = (1−d)(1−E). |
| `src/features.py` | `build_features(df, n)`: 12 form columns (points, GD, shots and shots on target for/against, both teams, LOG #16), rest days capped at 14 (LOG #14), promoted flags, season progress 0–1 (LOG #15). Form carries over seasons; promoted teams padded with earlier promoted teams' average (LOG #10). **History guard:** data must start in 2010-11 (LOG #18). Column lists: `ELO_COLUMNS`, `FORM_COLUMNS`, `CONTEXT_COLUMNS`. |
| `src/models.py` | Multinomial logistic regression, standardised features (scaler fit on training rounds only), C = 1 passed as `alpha = 1/C` (scikit-learn 1.10), LOG #19. `logreg_predictor(features)`. |
| `src/run_all.py` | **One command** rebuilds every Layer 1 number (~26 s): Elo grid, both windows, baselines, LR, window choice, ablation, bootstrap comparisons, C sensitivity, train vs validation, correlations, weights. Writes 8 CSVs to `outputs/tables/`. Stops if the Elo grid best ≠ `config`. Output is identical across runs. |
| `tests/` | 83 tests: `test_load_data` (25), `test_evaluate` (17), `test_baselines` (7), `test_elo` (13), `test_features` (15), `test_models` (6). Includes no-look-ahead tests, planted-bug tests (Elo and features), label shuffle, independent recomputations from the raw CSVs, and both student hand-checks (dated). |
| `.claude/skills/python-docstrings/SKILL.md` | Docstring skill (LOG #11). All `src/` modules except `download_data.py` have been documented and approved. |
| `requirements.txt` | Now also `scikit-learn==1.10.0`. |

## Commands

```bash
# from epl-predictor/  (Windows; Git Bash paths shown)
.venv/Scripts/python -m pytest -q        # 83 tests, ~20 s
.venv/Scripts/python src/run_all.py      # rebuild all Layer 1 numbers and tables
```

## Key numbers (walk-forward validation, 1,140 matches, 2021-22 → 2023-24)

| Model | Log loss | Skill vs shares | Accuracy |
|---|---|---|---|
| Historical shares | 1.0582 | 0 | 45.8% |
| Always home | ∞ | – | 45.8% |
| Elo rule (K 50, H 75) | 0.9673 | 8.6% | 54.8% |
| LR, Elo + home | 0.9621 | 9.1% | 55.4% |
| **LR, Elo + form + context (N = 10)** | **0.9514** | **10.1%** | 55.8% |
| Pinnacle closing (benchmark) | 0.9328 | 11.9% | 57.6% |

Paired bootstrap (95% CI): + form and context vs Elo only −0.0107 [−0.0210, −0.0005] (kept, LOG #21);
best LR vs Elo rule −0.0159 [−0.0271, −0.0037]; best LR vs Pinnacle +0.0186 [+0.0068, +0.0298].
Window N = 10 vs 5: 0.0089 better [+0.0008, +0.0170] (LOG #20).
Checks: label shuffle → 1.0583 (≈ shares, no leak); train vs validation gaps −0.040 to +0.006.

## Decisions made in Layer 1 (see LOG.md)

| # | Decision |
|---|---|
| 7 | Agent raises **one decision at a time** (added to `CLAUDE.md`). |
| 8 | Window rule: walk-forward + paired bootstrap; tie → 5. |
| 9, 13 | Plain Elo; K, H grid → **K = 50, H = 75** (grid extended once). |
| 10 | Promoted-team form: padding with earlier promoted teams' average (first N matches). |
| 11 | Docstring skill installed; run module by module after approval. |
| 12 | Always home: accuracy only, log loss ∞. |
| 14 | Rest days capped at 14; openers = 14. |
| 15 | Season progress 0–1. |
| 16 | Form stats: the PLAN list, 6 per team. |
| 17 | Form hand-check: light check of the rule (Burnley 1.216). |
| 18 | History guard (data must start in 2010-11). |
| 19 | Logistic regression: multinomial, standardised, C = 1. |
| 20 | **N = 10.** |
| 21 | Form and context group **kept**. |
| 22 | Early-season test added to the Layer 2 list. |

## Known issues and findings

- **Recent points get a negative weight once Elo is in the model** (alone, positive).
  Confirmed in the raw data: within an Elo band, form above the Elo-typical level
  wins less. Read as K = 50 Elo over-crediting lucky runs. **K was tuned for the
  Elo rule alone**; a lower K may suit Elo as a model input (open question below).
- **Early season:** N = 10 is worse than N = 5 in matches 1–5 on average
  (−0.016, CI includes 0) and better later and for promoted teams (LOG #20).
- **Heavy feature overlap:** points vs GD r = 0.93; Elo vs recent points r = 0.91;
  `EloDiff` is an exact combination of `EloHome`, `EloAway` and H.
- Rest days ignore cup and European matches (limitation); H is constant, so
  2020-21 (no crowds) is over-credited (limitation).
- `choose_window` breaks ties toward the **first** item of `WINDOW_CANDIDATES`
  (must stay `[5, 10]`).
- The "§" in two `run_all.py` headings prints as "�" in the Windows console (cosmetic).
- In the live season (Layer 6), "teams per season" for season progress is
  counted from matches played so far; handle explicitly there.

## Open questions for Layer 2 (raise one at a time)

1. Gradient boosting library: LightGBM or XGBoost (PLAN §13).
2. Neural network: scikit-learn `MLPClassifier` or PyTorch (PLAN §13).
3. Dixon-Coles: implementation (own code vs a package) and its time-weighting / settings.
4. Tuning of boosting and MLP: validation curves on walk-forward (PLAN §8), what grid.
5. **Early-season test** (LOG #22): feature "share of the last N matches played
   this season", judged by the PLAN §6 keep rule.
6. Whether to re-check Elo K inside a model (see known issues), or leave K = 50.
7. Remaining checks: permutation importance (PLAN §6, after all groups are
   chosen, maybe Layer 3), label shuffle per model type (PLAN §8), learning
   curve (PLAN §8), and the `run_all.py` integration test on a two-season
   sample (PLAN §9).

## Housekeeping

- Layer 0 is commit `81745b1` on `master`. Layer 1 is one commit on branch
  `layer-1` (see `git log`), including `outputs/tables/*.csv` (student's
  choice: small, reproducible by `run_all.py`). Local repo, no remote.
  Commit only when the student asks.
- No README yet (Layer 5). Test seasons (2024-25, 2025-26) have never been loaded.

## First steps for Layer 2

1. Read the files above; run `python -m pytest` (expect 83 passed) and
   `python src/run_all.py` (expect the numbers above).
2. Raise the open questions one at a time, starting with the libraries.
3. Add each model as a `predict(train, score)` function in `src/models.py`,
   score it with `walk_forward` on the same features (`ELO + FORM + CONTEXT`,
   N = 10), and add it to `run_all.py` and the results table.
4. Run the overfitting checks (PLAN §8) for each model; record trade-offs.
