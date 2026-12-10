# Handoff

Current state of the project, for the agent starting the next chat.
Rewritten at the end of every layer (see `CLAUDE.md`). History is in `LOG.md`.

**Last updated:** 2026-12-10, end of Layer 0.
**Next:** Layer 1 — Backbone (`PLAN.md` §6).

Read `CLAUDE.md`, then `PLAN.md`, then `LOG.md` before starting.

---

## Status by layer

| Layer | Status |
|---|---|
| 0 — Setup and exploration | **Complete** (exploration Part A). Part B moved to Layer 3 (LOG #4). |
| 1 — Backbone | Not started. **Start here.** |
| 2–6 | Not started. |

## What Layer 0 built

| Path | What it is |
|---|---|
| `.venv/` | Project virtual environment, Python 3.13 (not in Git). |
| `requirements.txt` | Direct dependencies, exact versions. Add packages here as layers need them (e.g. scikit-learn in Layer 1). |
| `.gitignore` | Ignores `.venv/`, caches, notebook checkpoints. |
| `src/config.py` | Settings: `LEAGUE = "E0"`, season splits (`WARMUP_SEASONS`, `TRAIN_SEASONS`, `VALIDATION_SEASONS`, `TEST_SEASONS`, `LIVE_SEASON`), paths, `season_code(2015) -> "1516"`, `season_label(2015) -> "2015-16"`. Seasons are identified by their **start year** everywhere. |
| `src/download_data.py` | Downloads football-data CSVs + `notes.txt`. Finished seasons downloaded once (never overwritten); the current season (2026-27) is re-downloaded on each run. Each download is appended to `manifest.csv`. |
| `src/load_data.py` | **Minimal loader** (Layer 0 version): `load_season(year)`, `load_seasons(years)`. Drops blank rows, parses day-first mixed dates, adds `Season` and `SeasonLabel`, sorts by date. Raises clear errors for a missing or empty file. **Layer 1 must add** the validation checks (row counts, duplicates, `FTR` vs goals, team names). |
| `data/raw/football-data/` | `E0_1011.csv` … `E0_2627.csv` (17 seasons), `notes.txt` (column meanings), `manifest.csv`. **Never edit.** |
| `notebooks/01_exploration.ipynb` | Exploration Part A, sections 1–8, training seasons only, executed with outputs saved. Section 8 lists the findings. Not part of `run_all.py`. Edit the notebook directly (it was generated once by a throwaway script that is not in the repo). |
| `tests/test_load_data.py` | 5 tests, all pass: season codes, mixed dates + blank rows, missing/empty file errors, independent recount from the raw CSV. |
| `LOG.md` | Decisions #1–6. |
| Empty folders | `data/live/`, `outputs/{figures,tables}/`, `site/`, `docs/` (Git ignores empty folders). |

## Commands

```bash
# from epl-predictor/  (Windows; Git Bash paths shown)
.venv/Scripts/python src/download_data.py         # refresh data (only 2026-27 changes)
.venv/Scripts/python -m pytest -q                 # run tests
cd notebooks && ../.venv/Scripts/python -m jupyter nbconvert --to notebook --execute --inplace 01_exploration.ipynb
```

A zmq "Proactor event loop" warning from nbconvert on Windows is harmless.

## Data facts (checked)

- 16 finished seasons × 380 matches; 2026-27 had 140 matches on 2026-12-09.
- 2025-26 download is byte-identical to the student's `../Data/E0.csv`.
- Training seasons (2015-16 → 2022-23): 3,040 matches, 20 teams per season,
  0 duplicate fixtures, `FTR` always agrees with goals, 0 missing values in
  the columns used (`Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, HS, AS, HST, AST, HC, AC, PSCH, PSCD, PSCA`).
- **File quirks:** 2014-15 has a trailing blank row; dates use 2-digit years in
  some seasons and 4-digit in others (handled in the loader). `Time` exists only
  from 2019-20.
- **Pinnacle closing odds** (`PSCH/PSCD/PSCA`): present 2012-13 → 2025-26,
  **missing in 2010-11, 2011-12 and 2026-27**. 2026-27 has `AvgC*` and `B365C*`.
- 32 distinct team names in training seasons. Not yet checked that names stay
  consistent into later seasons (Layer 1 task).

## Key exploration findings (training seasons)

- Results: 44.8% home / 23.4% draw / 31.8% away.
- Bookmakers (Pinnacle closing, margin removed, average margin 2.34%): never
  make the draw the favourite (max draw probability 33.9%); favourite wins
  54.8%; log loss **0.9548** vs 1.0640 for historical shares (in-sample),
  skill score 10.3%. Well calibrated for all three results.
- Home advantage: home win share 37.9% (2020-21, no crowds; home goal difference
  0.01) to 49.2%.
- Promoted teams: ~1.0 points per match all season vs ~1.45 for established
  teams; 10 of 24 finished in the bottom 3.
- Form (last 5) and shot difference show strong, steady signal; rest days look
  weak and confounded (cup/European matches missing). Rest gaps go up to 107
  days (2020 COVID pause), so cap that feature.
- 402 of 3,040 matches (13%) have a team with fewer than 5 earlier matches in
  the same season; all in the first 5 rounds.

## Decisions made (see LOG.md)

| # | Decision |
|---|---|
| 1 | Python 3.13 in `.venv/`. |
| 2 | `requirements.txt` pins direct dependencies only, added per layer. |
| 3 | Finished seasons downloaded once; current season re-downloaded; manifest records each download. |
| 4 | Exploration Part B (Understat) at the start of Layer 3. |
| 5 | Benchmark: Pinnacle closing odds on test seasons; average closing odds (`AvgC*`) on the live season; also score `AvgC*` on the test seasons to show how close it is to Pinnacle. |
| 6 | Rolling form carries over across seasons (team's last N league matches). Promoted teams use the average of past promoted teams until they have N matches. |

## Still open (relevant to Layer 1)

- Rolling window 5 vs 10 (PLAN §13): choose on walk-forward validation.
- Elo settings K and H: tune on walk-forward validation (PLAN Layer 1 step 2).
- Exact promoted-team fallback for form: "average of past promoted teams"
  must use only seasons **before** the match (no leakage). Confirm the details
  with the student when implementing.
- Python docstrings skill not yet installed (`CLAUDE.md` → Docstrings: ask first).

## Not done yet / housekeeping

- **Nothing is committed.** `git init` was run (local repo, no remote, no
  commits). The student decides when to commit; suggest committing Layer 0
  before starting Layer 1.
- No README yet (Layer 5), no `run_all.py` yet.

## First steps for Layer 1

1. Ask the student whether to commit Layer 0 first.
2. Extend `src/load_data.py` with the Layer 1 checks and a team-name
   consistency check across all seasons; add tests.
3. Then follow `PLAN.md` Layer 1 steps 2–7 (Elo, form/context features,
   baselines, logistic regression, evaluation code, first results table).
   Present significant choices to the student in the format in `CLAUDE.md`.
