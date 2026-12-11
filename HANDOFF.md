# Handoff

Current state of the project, for the agent starting the next chat.
Rewritten at the end of every layer (see `CLAUDE.md`). History is in `LOG.md`.

**Last updated:** 2026-12-10, end of Layer 5 (approved by the student).
**Next:** nothing required. Layer 6 (live page) was **moved to Optional** (LOG #50); the
required work (Layers 0–5) is done. Remaining: the student publishes, checks the URL,
records the hand-check and writes the reflection. Optional: the live page
(`PLAN.md` §6 Optional, "former Layer 6"), and the final docstring pass over `src/` and `tests/`.

Read `CLAUDE.md`, then this file, then `PLAN.md`, then `LOG.md` before starting.
Raise decisions **one at a time**, concisely, in simple language (LOG #32; in Layer 5 the
student repeatedly asked for shorter, simpler option lists).

---

## Status by layer

| Layer | Status |
|---|---|
| 0 — Setup and exploration | Complete. |
| 1 — Backbone | Complete. |
| 2 — More models | Complete. |
| 3 — Team style (Understat) | Skipped → Optional (LOG #37). |
| 4 — Final test and error analysis | Complete. |
| 5 — Webpage, README, deployment | **Complete** (2026-12-10). 137 tests pass; clean rebuild verified. Publishing is the student's step (see below). |
| 6 — Live page | Moved to Optional (LOG #50). Not started. |

## Publishing (student, not the agent)

Committed on branch `layer-5`, merged into `master` (fast-forward). The student then:
pushes to `https://github.com/aidar-abd/epl-predictor` (public, default branch `master`),
turns on **Settings → Pages → Deploy from a branch → `master` / `/docs`**, and checks
`https://aidar-abd.github.io/epl-predictor/` in an incognito window (figures, repo link).
Check whether this has happened before Layer 6 touches `docs/`.

## What exists now

| Path | What it is |
|---|---|
| `src/run_all.py` | **One command** rebuilds every table, figure **and the page** (~8 min). Stops if a grid or rule picks a setting other than `config.py`, if the test changes a pre-test feature, if a model beats a bookmaker on test, or if the page lacks a value. |
| `src/build_site.py` | Fills `site/template.html` (`string.Template`, LOG #45) from `outputs/` → `docs/index.html`, `docs/figures/*.png`, `docs/.nojekyll`. Stops on a missing table/row/figure, a non-finite value, a placeholder with no value, a computed value the template never uses, or a placeholder `REPO_URL`. `python src/build_site.py` rebuilds only the page (seconds). `REPO_URL` is set here (not in `config.py`). |
| `site/template.html` | Report page, 13 sections in PLAN §10 order; all prose drafted by the agent, approved by the student; every number is a `$placeholder`. |
| `src/figures.py` | Static PNGs: learning curve, calibration + spread, error heatmap, and **test results dot plot** (`results_figure`, drawn in `layer4.run_test`; paired CIs in the subtitle, LOG #48). |
| `src/layer4.py`, `src/analysis.py` | Layer 4 test and error analysis (unchanged except the results figure call). |
| `README.md` | Setup, commands, page item → CSV → function map, data and credits, evaluation summary, layout, how AI was used. |
| `docs/` | Generated page (GitHub Pages). Do not edit by hand; rebuild it. |
| `tests/` | 137 tests (~90 s). Layer 5 adds `test_integration.py` (pipeline on 2016-17 → 2019-20, LOG #47) and `test_build_site.py` (8: page builds, numbers match the CSVs, build stops on missing/NaN/unused values, missing table/figure, placeholder URL). |
| `data/raw/football-data/` | 17 season CSVs (2010-11 → 2026-27), `notes.txt`, `manifest.csv`. Committed. |

## Commands

```bash
# from epl-predictor/  (Windows; Git Bash paths shown)
.venv/Scripts/python -m pytest -q        # 137 tests, ~90 s
.venv/Scripts/python src/run_all.py      # every table, figure and the page, ~8 min
.venv/Scripts/python src/build_site.py   # page only, seconds
```

## Key numbers (unchanged since Layer 4; all on the page)

Test (2024-25 + 2025-26, 760 matches): LR **1.0100** (headline), Elo rule 1.0108, MLP 1.0111,
Dixon-Coles 1.0063, boosting 1.0264, historical shares 1.0824, average closing odds **0.9893**.
LR − average odds +0.0208 [+0.0069, +0.0346]; LR − Elo rule −0.0008 [−0.0141, +0.0133] (tie);
average − Pinnacle −0.0012 [−0.0029, +0.0004] (tie, justifies average odds on the live page).
Validation: LR 0.9514, Pinnacle 0.9328. Details: `outputs/tables/`, LOG #40–#44.

## Decisions made in Layer 5 (see LOG.md)

| # | Decision |
|---|---|
| 45 | `string.Template` (no new dependency); GitHub Pages from `docs/` on `master` (replaces Netlify). |
| 46 | Full PLAN §10 page + one new results chart (the student first asked for a short version, then restored the full one after noticing learning vs irreducible error had been cut). |
| 47 | Lean README; integration test = fast pipeline test (not a `--sample` mode in `run_all.py`); `joblib` pinned. |
| 48 | Results chart without a CI whisker on LR (a single-model CI would wrongly overlap the bookmaker); paired CIs in the subtitle. Drawn as a dot plot, not bars (cut axis). |
| 49 | `scipy` pinned too. |

## Checks done in Layer 5

- Clean rebuild: the files that are committed only (no `.venv`, no `outputs/`), fresh venv from
  `requirements.txt` (Python 3.13.15) → `run_all.py`: all 40 tables and 4 figures **byte-identical**
  (SHA-256), page identical, 137 tests pass. Verified on Windows only.
- Page screenshots at desktop and 390 px phone width: text fits, wide tables scroll, figures link to
  full size.
- Planted bug: disabling the not-finite guard in `build_site` fails 2 tests.
- No secrets, absolute paths or email addresses in published files.

## Known issues and open items

- **Student hand-check of a Layer 4 value still not recorded**: Arsenal 0-1 West Ham (2025-02-22),
  `test_worst_lr.csv` loss 2.887. Note: the CSV shows p = 0.056 (rounded); −ln 0.056 = 2.882, the
  2.887 uses the unrounded p ≈ 0.0557.
- Byte-identical rebuild verified on Windows only; other OSes may differ in the last decimal.
- Pinnacle odds stop on 2026-01-17 in football-data's 2025-26 file (LOG #44); the live page uses
  average odds (LOG #5).
- Context features add nothing; LR ≈ Elo rule on test; MLP seed sensitivity; early-season weakness
  of N = 10; xG/style untested (LOG #37). All stated on the page.
- `run_all.py` re-scores the test seasons on every run (no tuning). Never change a setting after
  looking at test results.

## Open questions if the optional live page is ever built (raise one at a time, concisely)

1. **Scope:** the leanest version (e.g. next-gameweek predictions + track record only, no
   running-score chart).
2. **Live model:** LR retrained on all seasons up to 2025-26, then frozen (PLAN Layer 6 step 1).
3. **Fixtures source:** FPL API (no key) vs football-data's `E0_2627.csv` only (results and odds,
   but no future fixtures).
4. **Updating:** by hand (`python src/update_live.py`) vs GitHub Actions.
5. **Backfill** of 2026-27 matches already played (marked "backfilled", PLAN Layer 6 step 5).
6. **Page 2 link** from the report page, and how `build_site.py` builds a second template.

## Housekeeping

- Git: `master` = Layers 0–5 (after the merge); branches `layer-1`, `layer-2`, `layer-4`, `layer-5`.
  History is linear. Commit only when the student asks.
- Pushing and publishing are the student's (CLAUDE.md).
- Test seasons are opened: never tune anything on them.
- Final docstring pass over `src/` and `tests/` (CLAUDE.md) is still to do at the very end; the
  Layer 5 code has had its pass.

## First steps for a next chat (if any)

1. Read the files above; check with the student whether the site is published.
2. Run `python -m pytest` (expect 137 passed).
3. Ask what the student wants: the optional live page, the final docstring pass, or fixes after
   publishing. For the live page, raise the open questions above one at a time.
