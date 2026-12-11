# HW4 Plan: Premier League Match Outcome Predictor

15.561 Digital Revolution, Fall 2026 — HW 4: AI-Assisted Machine Learning Project

> This is a living plan. It is updated in place as the project moves forward,
> and its Git history shows how it changed. Decisions are recorded in `LOG.md`.
> The homework brief is in the parent folder:
> `../15.561 FA26 HW 4_ AI-Assisted Machine Learning Project.md`.
> If this plan and the brief disagree, the brief wins.

---

## 1. Goal

Build a machine learning (ML) model that predicts the result of a Premier League
match before kickoff, show whether it does better than simple non-AI rules, and
track its predictions live during the 2026-27 season.

- **Input:** information known before the match (team strength, recent form,
  home advantage, chance quality, playing style).
- **Output:** three probabilities that add up to 100%:
  home win / draw / away win. Example: 68% / 19% / 13%.
- **Label** (the correct answer the model learns from): the actual result,
  the `FTR` column in the data (`H`, `D` or `A`).
- **Who it helps:** a fan, analyst or fantasy player who wants a fair,
  data-based estimate of each result instead of a gut feeling.

This is a **classification** problem (choosing between categories) with
**probability outputs**.

## 2. Why ML is the right tool

- **Non-AI approach (rules + data → answers):** a person picks the rule, for
  example "the home team always wins" or a fixed rating formula.
- **ML approach (data + answers → rules):** the model learns from about 3,000
  past matches how much each signal (strength, form, home advantage, style)
  matters, and turns that into probabilities.
- Nobody can write down the right weights by hand, and nobody can predict
  results with certainty. This is a prediction problem: we only need a good
  forecast, not to change the result.
- **What we test:** whether ML actually beats the non-AI rules, and where it
  still fails.

## 3. Deliverables

| Deliverable | Requirement |
|---|---|
| Webpage (public URL) | Problem, why ML, input/output/labels, data, model choice, evaluation, findings and conclusions, comparison with the non-AI approach, error handling, limitations. (Optional, LOG #50: a "This season" page with upcoming predictions and a live track record.) |
| GitHub repo (public) | Reproducible code, **the evaluation data and test cases**, and a README explaining how to recreate every number and figure on the webpage. No API keys or secrets. |
| Reflection report | 1–2 page Google Doc, written by me without AI. |

The brief asks for **one complete ML solution first**, before extra analyses or
visual polish. Layers 1–5 below are that solution; the optional items (including the
former Layer 6 live page, LOG #50) come after it.

## 4. Roles

**I do:**
- Choose the features, models and metrics, and approve each layer before the next.
- Check key numbers by hand before trusting them.
- Push back when something looks wrong, and log it.
- Write the reflection myself.

**The agent does:**
- Proposes options with short reasons; does not decide for me.
- Writes and debugs the Python code, tests, README and webpage.
- Shows its checks for every key number, and flags anything surprising.
- Never edits raw data, never writes the reflection, and never pushes
  to GitHub or publishes without my go-ahead.

---

## 5. Data

| Source | What it gives | Seasons | Cost |
|---|---|---|---|
| football-data.co.uk (`E0.csv` per season) | Date, teams, result, goals, shots, corners, bookmaker odds | 2010-11 → 2026-27 (current season updated weekly) | Free CSV download |
| Understat (via the `soccerdata` Python package) — **optional, not used** (scrape failed, LOG #37) | Per-match xG, PPDA, deep completions for both teams | 2014-15 → 2026-27 | Free, scraped |
| Fantasy Premier League API (`/api/fixtures/`, `/api/bootstrap-static/`) | Current-season fixtures, kickoff times and final scores | 2026-27 | Free, no key |

**Terms:**
- **xG (expected goals):** the quality of the chances a team created. A shot
  with a 30% chance of scoring adds 0.3 xG.
- **PPDA (passes per defensive action):** how much a team presses. Low PPDA =
  heavy pressing; high PPDA = sitting deep.
- **Deep completions:** passes completed close to the opponent's box, a sign of
  pressure on the opponent.
- **API (application programming interface):** a web address that returns
  data for programs instead of a page for people.

**Data rules:**
- Raw files go in `data/raw/` and are never edited.
- Historical Understat data is scraped once and saved with the download date.
  Understat is credited on the webpage. Before publishing the raw scraped files,
  check Understat's terms of use (see §13: the brief requires the evaluation
  data in the submission).
- Every source is linked on the webpage, as the brief requires.
- Column meanings come from football-data's `notes.txt`, linked on the webpage.

### How the data is split

| Part | Seasons | Used for |
|---|---|---|
| Warm-up | 2010-11 → 2014-15 | Only to give Elo ratings history. Never used as training rows. |
| Training set | 2015-16 → 2022-23 | Fitting the models. |
| Validation set | 2021-22, 2022-23, 2023-24 (walk-forward, see §7) | Choosing features and settings. |
| Test set | 2024-25 and 2025-26 | Final results only. **Opened once, at the end.** These are the "data not used to develop the system" that the brief asks for. |
| Live season | 2026-27 | Optional "This season" page (former Layer 6, LOG #50). A true forward test: these matches had not been played when the model was built. |

The split is by **time, not at random**, so the model never learns from
the future.

### The most important rule: no leakage

**Leakage** means using information the model would not have before kickoff.
It makes results look much better than they really are.

- Every feature for a match uses only matches played **before** that match.
- Columns from the match itself (`HS`, `HST`, `HC`, `HY`, the match's own xG)
  are never used directly, only as averages over earlier matches.
- Bookmaker odds are a **benchmark**, not a feature (see §7).
- Live predictions are saved before kickoff and never changed (optional live page, LOG #50).

---

## 6. Build in layers

Each layer works end to end and is tested before the next one starts.
If time runs out, the project stops at a working layer.

### Initial feature list (how it was built)

The candidate list is built **before** any tuning, using four filters:
1. **What decides a result:** team strength, current form, home advantage,
   chance quality, playing style, and match context. Each becomes a feature group.
2. **Known before kickoff:** only values computable from earlier matches,
   using football-data (`notes.txt`) and Understat columns.
3. **Standard in football models:** Elo, recent form, xG and home advantage are
   widely used, which keeps choices defensible.
4. **Supported by the exploration notebook** (training seasons only).

Size limit: a few dozen features at most for about 3,000 training matches.

| Group | Features (each team, earlier matches only) |
|---|---|
| 1. Strength + home | Elo home, Elo away, Elo difference (with home bonus) |
| 2. Form | Last-5 points per match, goal difference, shots for/against, shots on target for/against |
| 2b. Context | Days since last league match, promoted-team flag, matchweek number |
| 3. Chance quality | Rolling xG for, xG against, xG difference |
| 4. Style | Rolling PPDA, deep completions for/against |
| 5. Matchups (optional) | Home PPDA − away PPDA; home xG for × away xG against |

Design rules:
- All models get both teams' values; the key features (Elo, xG) also as a
  difference (home − away).
- One rolling window for all groups, chosen once on walk-forward
  validation: **10 matches** (LOG #20).
- Known gap: "days since last match" ignores European and cup matches.
- Left out (listed as limitations): injuries and lineups, weather, referees,
  transfer spending, bookmaker odds (kept as the benchmark).

### How features are chosen

1. **Candidate list first** (above). Written in this plan before any tuning,
   so we do not keep trying features until one looks good.
2. **Two checks before testing:**
   - Leakage: the value must be known before kickoff.
   - Sense: there must be a plausible football reason it matters.
3. **Tested in groups** (an **ablation study**: measuring what each part adds):
   Elo + home → + form and context → + xG → + PPDA and deep completions →
   (optional) + style matchups.
4. **Walk-forward validation** (§7): the average log loss over three seasons.
5. **Keep a group only if** it lowers the average log loss, helps in at least
   2 of the 3 seasons, and the bootstrap confidence interval for the improvement
   does not include 0. **When in doubt, leave it out.**
6. **After choosing (checks, not selection):**
   - logistic regression weights and **permutation importance** (how much worse
     the model gets when one feature is shuffled). The most important features
     should make sense: Elo difference near the top, home advantage positive.
     A strange top feature usually means a bug;
   - a **correlation heatmap** of the features, to spot near-duplicates
     (e.g. form overlaps with Elo) and explain why some groups add little.
7. Every keep/drop decision is logged in `LOG.md`. The test set is never used
   for feature decisions.

### Layer 0 — Setup and exploration
- Create the folder structure (§11), `CLAUDE.md`, `PLAN.md` and `LOG.md`.
- Virtual environment (**venv**: an isolated Python install for this project)
  and a pinned `requirements.txt` (exact package versions).
- Download the football-data CSVs into `data/raw/`.
- Exploration notebook, Part A (see below). I review it before confirming the
  feature list.
- Part B (Understat) is **not** part of Layer 0: it runs at the start of
  Layer 3, after the Understat scrape (LOG #4).

**Status (2026-12-10):** complete. See `HANDOFF.md`.

#### Exploration notebook (`notebooks/01_exploration.ipynb`)

Purpose: understand the data before choosing features. No modelling.
Each section: one or two charts and a few lines of notes.
Uses **training seasons only** (2015-16 to 2022-23), so validation and test
seasons stay unseen. Not part of `run_all.py`.

**Part A — football-data (Layer 0)**
1. **Data overview:** seasons loaded, matches per season (should be 380),
   columns used, missing values (especially odds in older seasons),
   team names per season.
2. **Results:** home win / draw / away win shares by season. The draw rate is
   the hardest class to predict.
3. **Home advantage over time:** home win share and goal difference per season,
   with 2020-21 (no crowds) marked.
4. **Goals:** goals per match by season; the distribution of scorelines
   (how often 0-0, 1-0, 1-1 and so on). Relevant to Dixon-Coles.
5. **Team turnover:** promoted and relegated teams each season, and how
   promoted teams perform in their first matches.
6. **Bookmaker benchmark:** how often the bookmakers' favourite wins, and how
   well their probabilities match reality (a first calibration plot).
   This shows how hard the benchmark is.
7. **Signals worth testing:** simple charts of win rate by recent form
   (last 5 matches), by shot difference and by days of rest.
   A first look, not a model.
8. **What stands out:** a short list of observations to guide feature choices.

**Part B — Understat (optional, LOG #37)**
9. **Coverage and join:** matches per season, join success rate, team-name
   mismatches found.
10. **Style landscape:** each team-season plotted by PPDA (pressing) and xG
    for/against, to see whether styles really differ and how stable they are
    from one season to the next.
11. **Style vs. results:** win rate by xG difference, and by pressing level.
    Does style carry any signal beyond strength?

### Layer 1 — Backbone (the simplest complete version)
**Goal:** one simple model and the non-AI baselines, evaluated properly, from start to finish.

1. **Load and clean** all seasons into one table, with checks (row counts,
   no duplicate matches, results match the goals).
2. **Elo ratings:** one number per team for its strength, updated after
   every match. The winner gains points and the loser loses them; an upset
   moves more points. Settings: **K** (how fast ratings react) and **H**
   (home-advantage bonus), tuned on walk-forward validation. Promoted teams
   start at the average rating of the relegated teams. Ratings are pulled
   one-third back toward the average at the start of each season.
3. **Form and context features** (groups 2 and 2b). Rolling windows run
   across season boundaries (a team's last N league matches); promoted teams
   use the average of past promoted teams until they have N matches (LOG #6),
   blended in by padding (LOG #10).
   Days since last match is capped (the 2020 pause gives gaps up to 107 days).
4. **Non-AI baselines** (simple rules, no learning):
   - Historical shares: always predict the training-set share of home wins,
     draws and away wins (~45/25/30).
   - Always home: the home team wins.
   - Elo rule: probabilities from the Elo formula, with the draw chance set
     to the historical draw rate.
5. **First ML model: multinomial logistic regression.** A simple model that
   gives each feature a weight and turns the weighted sum into three
   probabilities. Easy to explain.
6. **Evaluation code**, including walk-forward validation, reused by every
   later model (§7).
7. **First results table:** baselines vs. logistic regression, and the first
   feature-group comparison (Elo + home → + form and context).

**Done when:** all tests pass, and I have checked one Elo update and one
form value by hand.

**Status (2026-12-10):** complete. 83 tests pass; Elo and form hand-checks
done (LOG #13, #17). Elo K = 50, H = 75; window N = 10; form and context
group kept. Walk-forward log loss: historical shares 1.0582, Elo rule 0.9673,
logistic regression (Elo + form + context) 0.9514, Pinnacle 0.9328.
Decisions LOG #7–22. See `HANDOFF.md`.

### Layer 2 — More models
- **Dixon-Coles:** a standard football statistics model. It estimates each
  team's attack and defense strength, predicts the goals each team will score,
  and turns those into win/draw/loss probabilities. Good at draws.
- **Gradient boosting** (scikit-learn `HistGradientBoostingClassifier`, LOG #23): many small decision trees, each
  one fixing the errors of the previous ones. Can learn combinations of features.
- **Small neural network (MLP, multilayer perceptron):** 1–2 small hidden
  layers. Uses **early stopping** (training stops when validation results stop
  improving) to limit overfitting.
- All models use the same features, the same splits and the same evaluation code.
- For each model, record its **trade-offs** (accuracy, interpretability,
  overfitting risk, effort), since the brief asks why we chose our model over
  at least one alternative.

**Done when:** every model has a walk-forward score, and the overfitting checks
(§8) have been run. (Learning curve moved to Layer 4, LOG #39.)

**Status (2026-12-10):** complete. 109 tests pass. Walk-forward log loss: logistic
regression 0.9514 (best), MLP 0.9528 (tie with LR), gradient boosting 0.9616,
Dixon-Coles 0.9616, Elo rule 0.9673, Pinnacle 0.9328; no model beats the
bookmakers. Early-season columns dropped; Elo K = 50 kept. Layer 3 moved to
Optional. Decisions LOG #23–39. See `HANDOFF.md`.

### Layer 3 — Team style (Understat): moved to Optional (LOG #37)
Skipped for now and moved to "Optional" below. On 2026-12-10 the Understat
scrape failed at the source: `soccerdata` 2026.43.0 installs, but Understat's
pages no longer contain the embedded match data it reads. The project goes
from Layer 2 straight to Layers 4 and 5; xG and style are reported as an
untested limitation. Layer numbers are kept so earlier LOG entries still match.

### Layer 4 — Final test and error analysis
- Freeze all choices (log them), then run **once** on the test set.
- Before the test (moved from Layer 2, LOG #39), on walk-forward validation only:
  **learning curve** (§8) and **permutation importance** (§6).
- Learning error vs. irreducible error (§8).
- **Error analysis:**
  - errors by group: season, promoted vs. established teams, big vs. small clubs;
  - the 10 matches each model got most confidently wrong, and what happened
    (red cards, injuries, a manager sacked mid-season).

**Status (2026-12-10):** complete. 128 tests pass. Headline model LR (LOG #40);
walk-forward test protocol (LOG #41); settings frozen in `test_settings.csv`
before the test seasons were opened. Test log loss (760 matches): LR 1.0100,
Elo rule 1.0108 (tie), MLP 1.0111, Dixon-Coles 1.0063, boosting 1.0264,
average closing odds 0.9893 (headline benchmark; Pinnacle missing for 170
matches, scored on the 590 that have it, LOG #44). No model beats the
bookmakers. Learning curve flat for LR after ~4 seasons; Elo carries the
model, context adds ~0. Error analysis by group, 10 worst LR matches (sourced
notes), heatmap, calibration, draw recall 0%. Decisions LOG #40–44. See `HANDOFF.md`.

### Layer 5 — Webpage, README, deployment
- Main report page built from a template (§10), README, clean rebuild, publish,
  and check the URLs in an incognito window.
- `run_all.py` integration test on a small sample (§9), moved from Layer 2
  (LOG #39).
- Inputs ready from Layer 4: `outputs/tables/test_*.csv`, `learning_curve.csv`,
  `permutation_importance.csv`, `error_heatmap_summary.csv`, `big_clubs.csv`, and
  figures `outputs/figures/{learning_curve,calibration_lr,error_heatmap}.png`.

**Status (2026-12-10):** complete (approved by the student); publishing is the
student's step. 137 tests pass. `src/build_site.py` fills `site/template.html`
with `string.Template` and writes `docs/` for GitHub Pages (LOG #45); the build
stops on any missing, non-finite or unused value. Full PLAN §10 page with one
new figure, a test-results dot plot with paired CIs in the subtitle (LOG #46,
#48). `run_all.py` now also builds the page. README written; `joblib` and
`scipy` pinned (LOG #47, #49). Integration test = fast pipeline test on a
4-season sample (LOG #47). Clean rebuild in a fresh venv: all 40 tables and 4
figures byte-identical, page identical, 137 tests pass. See `HANDOFF.md`.

### Layer 6 — "This season" page: moved to Optional (LOG #50)
Moved to "Optional" below on 2026-12-10: the brief requires one webpage, not a
live page, and the student is short on time. The project ends with Layer 5;
the plan is kept below in case there is time. Layer numbers are kept so
earlier LOG entries still match.

### Optional (only if time allows)

#### "This season" live page, former Layer 6 (LOG #50)
**Goal:** show predictions for upcoming matches, and how past predictions this
season compared with the real results.

1. **Choose the live model.** After the test (Layer 4), the chosen model is
   retrained on all seasons up to 2025-26 and then **frozen** for the season:
   its weights do not change. Its inputs (Elo, form, style) keep updating
   as results come in. Logged as a decision.
2. **Fetch current data** (`src/live.py`):
   - fixtures, kickoff times and scores from the FPL API;
   - match statistics and closing odds from football-data's `2627/E0.csv`;
   - style data from Understat (only if the optional style layer is done).
3. **Predict upcoming matches** (the next gameweek) using only matches already played.
4. **Prediction log** (`data/live/predictions_log.csv`): every prediction is
   saved with the time it was made, the model version and the kickoff time.
   **Append-only** (the code only adds rows, never edits old ones), and only
   predictions made before kickoff count.
5. **Backfill the matches already played this season** (August to today):
   predict each one using only data from before its kickoff, and mark it
   "backfilled", separate from "logged live" predictions. This is honest because
   the model was trained only on seasons before 2026-27, but the page says
   which is which.
6. **Season tracker:** for every finished match, show the predicted probabilities,
   the result and whether the favourite won. Running scores over the season:
   log loss for the model vs. the Elo rule vs. the bookmakers, shown as a chart
   by gameweek. With few matches, confidence intervals will be wide; the page
   says so.
7. **Updating the page:** one command, `python src/update_live.py`, fetches data,
   adds new predictions, scores finished matches and rebuilds the site.
   - Simple version: I run it by hand before each gameweek.
   - Optional automation: a **GitHub Actions** workflow (GitHub's free tool for
     running a script on a schedule) runs it daily and commits the result;
     GitHub Pages then republishes the site automatically (LOG #45).
8. **Error handling:**
   - A source is down → keep the last good data, show "last updated" on the page,
     and do not overwrite the log.
   - Unknown team name (e.g. a newly promoted team) → stop with a clear error.
   - Postponed match → marked "postponed"; a new prediction is made before
     the new kickoff, and the old one stays in the log.
   - FPL and football-data disagree on a score → flagged, not silently chosen.

**Done when:** the page shows the next gameweek's predictions and every finished
2026-27 match, and the tests in §9 pass.

#### Other optional items
- **Team style (Understat), former Layer 3** (LOG #37). First step: find a
  working xG source (the `soccerdata` Understat reader failed, 2026-12-10).
  Then, as planned:
  - Scrape Understat once with `soccerdata`; save it to `data/raw/`.
    This is the first step of Layer 3; the exploration notebook Part B follows
    directly after the join (LOG #4).
  - Join it to football-data on date + home team + away team, using a
    team-name mapping table.
    Checks: every match finds exactly one match, and the goals agree.
  - Exploration notebook, Part B.
  - **Rolling style features** (groups 3 and 4), for both teams.
  - Promoted teams (no Understat history) get league-average values until they
    have played 5 matches.
  - **Feature-set comparison** continues: + xG → + PPDA and deep completions.
    This shows whether style adds information, or only xG does.
  - **Style matchups (built in):** each match row holds both teams' style
    features, so gradient boosting and the MLP can learn style interactions on
    their own (an **interaction** is when the effect of one feature depends on
    another, for example pressing matters more against a team that is weak
    under pressure).
  If added after Layer 4, the test seasons have already been opened, so any
  result on them is exploratory, not a clean test (say so on the webpage).
- **Explicit style matchups:** hand-built features that combine both teams,
  for example home PPDA minus away PPDA (difference in pressing), or home xG for
  × away xG against (attack meets defense). Mainly helps logistic regression,
  which cannot learn interactions by itself. Framed as a test: **do style clashes
  matter beyond team strength?** Kept only if they pass the rule in
  "How features are chosen".
- **Style clusters (analysis only, not a model feature):** group team-seasons
  into playing styles with **k-means** (an unsupervised ML method that puts
  similar items into a chosen number of groups, without labels), using
  season-level xG, PPDA and deep completions. Used for the webpage and the
  error analysis: a scatter of teams by style, results by style pairing
  (e.g. high press vs. deep block), and whether the model fails more for some styles.
- Over/under 2.5 goals from Dixon-Coles, compared with bookmaker over/under odds.
- **Other big-five leagues** (La Liga `SP1`, Serie A `I1`, Bundesliga `D1`,
  Ligue 1 `F1`): same pipeline, run per league. Decision needed at that point:
  one pooled model with a league feature vs. a separate model per league.
  Results reported per league. The live page stays Premier League only unless
  a free fixtures source is found for the other leagues. Best done after
  Layers 1–5: more data may show whether boosting and the MLP beat logistic
  regression once they have enough data (links to the learning curve, §8).

---

## 7. Evaluation

### Metrics
| Metric | What it measures | Role |
|---|---|---|
| **Log loss** | How good the probabilities are. Confident wrong predictions are punished heavily. Lower is better. | Main metric. Used for all tuning and feature decisions. |
| **Skill score** | 1 − (model log loss ÷ historical-shares log loss): how much better than knowing nothing about the teams. Usually small for football. | Headline number on the webpage. |
| **Accuracy** | Share of matches where the model's top pick was right. | Secondary only. Easy to understand, but misleading on its own. |
| **Calibration plot** | Groups predictions by size (e.g. all "about 60%" predictions) and checks how often they came true. | Shows whether the probabilities can be trusted. |
| **Prediction spread** | Histogram of predicted probabilities, shown under the calibration plot. | Shows whether the model really uses its features or predicts about 45/25/30 every time. |
| **Confusion matrix + draw recall** | Table of predicted vs. actual results; draw recall = share of real draws the model called. | Shows the draw problem. |

### Comparisons
- **Non-AI baselines:** historical shares, always home, Elo rule.
- **Expert benchmark:** bookmaker closing odds (Pinnacle `PSCH/PSCD/PSCA`),
  with the bookmaker margin removed. The bookmakers use their own models,
  so they are a benchmark to compare with, not a non-AI baseline.
  The 2026-27 file has no Pinnacle odds, so the live season uses average
  closing odds (`AvgCH/AvgCD/AvgCA`); on the test seasons both are scored to
  show how close they are (LOG #5).

### Walk-forward validation
**Walk-forward validation** (also called **time-series cross-validation**) runs
several rounds of "train on the past, score the next season":
- train up to 2020-21 → score 2021-22;
- train up to 2021-22 → score 2022-23;
- train up to 2022-23 → score 2023-24.

The three log losses are averaged. Used for all feature and tuning decisions,
because one season (380 matches) is too noisy on its own.

### Is the difference real or luck?
- **Bootstrap:** resample the test matches many times and recompute the
  difference in log loss between two models. This gives a 95%
  **confidence interval** (the range the true difference probably falls in).
- Used for the key comparisons: best model vs. Elo rule, and best model vs.
  bookmakers.
- If the interval includes 0, the result is "no meaningful difference".

### Rules
- All settings and features are chosen on walk-forward validation.
  The test set is used once.
- The same metric is used for tuning and for reporting (log loss).
- The live season (optional, LOG #50) is reported separately from the test set.

---

## 8. Checking for errors and overfitting

**Overfitting** means the model memorizes the training data and does worse on
new data.

| Check | What it shows |
|---|---|
| **Train vs. validation gap** | Compare training and validation log loss. A large gap means overfitting. |
| **Validation curve** (during tuning, boosting and MLP only) | Validation log loss as the model gets more complex (tree depth, network size). Pick the point before it gets worse. |
| **Learning curve** | Train on 1, 2, 4, 8 seasons. If more data keeps helping, the model is still limited by too little data (**learning error**). If it flattens, the rest is mostly randomness (**irreducible error**). |
| **Error heatmap** (models × test matches) | Each cell is one model's error on one match, with matches sorted from easiest to hardest. Dark columns across every model = upsets no model could predict (irreducible error). Rows that differ = some models learned worse (learning error). |
| **"Too good to be true" rule** | If any model clearly beats the bookmakers, assume leakage or a bug first and check. Written into `CLAUDE.md`. |
| **Label shuffle** | Train on shuffled results (one run per model type). Scores must fall to baseline level; if not, a feature is leaking the answer. |

Related checks done elsewhere:
- Permutation importance and the correlation heatmap: "How features are chosen".
- Errors by group: Layer 4 error analysis.
- Prediction spread: §7, under the calibration plot.

---

## 9. Testing

Tests use **pytest** (a Python tool that runs test functions automatically).

- **Unit tests** (one function, a known answer):
  - an Elo update on a worked example;
  - last-5 form on a small, made-up table;
  - odds → probabilities, adding up to 1.
- **No look-ahead test:** rebuild one match's features using only earlier
  matches and check they are identical; change a future result and check
  earlier features do not change.
- **Independent recomputation:** compute a few key numbers a second way,
  straight from the raw CSV, and compare.
- **Hand checks:** I check one Elo value and one form value in Excel; the test
  file records the value and the date.
- **Join checks:** the Understat join keeps exactly one row per match.
- **Error handling** (required by the brief): unknown team name → clear error;
  promoted team → default rating; missing odds columns → skipped with a warning;
  empty or malformed CSV → clear error; every prediction is between 0 and 1 and
  adds up to 1.
- **Planted bug:** deliberately add a leak (the same match's shots as a
  feature) and confirm the tests catch it.
- **Integration test:** the pipeline (load → Elo → features → walk-forward →
  results → figure) runs end to end on a small sample (2016-17 to 2019-20);
  the full `run_all.py` is covered by the clean rebuild (LOG #47).
- **Live tests** (with saved sample API responses, so tests do not need the internet):
  - the prediction log is append-only: running the update twice does not change
    old rows;
  - a prediction made after kickoff is rejected;
  - a source that fails leaves the log and the last good page unchanged;
  - FPL team IDs map to football-data team names for all 20 teams.
- **Clean rebuild** (reproducibility, required by the brief): a fresh venv with
  only `requirements.txt` reproduces every number. Random **seeds** are fixed
  (a seed makes random steps repeat the same way); numbers are compared within
  a small tolerance.

Priority if time is short: no look-ahead test, planted bug, error-handling
tests, clean rebuild.

---

## 10. Webpage

**Page 1 — Main report:**
1. The problem and who it helps.
2. Why ML: can it be done without AI, and why ML could improve it.
3. What the model takes as input, what it produces, and what labels it learns from.
4. Data: sources with links, seasons, split, how each source was used.
5. Features: the groups, how they were chosen, and what each group added.
6. Models and why: each model, its trade-offs, and why the chosen model was
   picked over the alternatives.
7. Evaluation: metrics table, calibration plot with prediction spread,
   confusion matrix, confidence intervals, all on held-out test seasons.
8. Comparison with the non-AI baselines and the bookmakers.
9. Findings and conclusions.
10. Where it fails: learning vs. irreducible error, draws, promoted teams,
    the most confidently wrong matches.
11. How the code handles errors and unexpected inputs.
12. Limitations.
13. Links to the code and README.

**Page 2 — This season (2026-27), optional (LOG #50):**
1. **Next matches:** each upcoming match with home / draw / away probabilities.
2. **Track record:** every finished match with the prediction, the result and
   whether the favourite won; backfilled vs. logged-live predictions marked.
3. **Running scores:** log loss by gameweek for the model, the Elo rule and the
   bookmakers.
4. **Last updated** date and a short note on how the page is updated.

**Rules:**
- Built by Python from templates, so no number is typed by hand. The build
  stops if a value is missing.
- Readable on a phone; checked with screenshots at desktop and phone width.
- Built with `string.Template` (templates in `site/`, output in `docs/`); hosted
  on GitHub Pages from `docs/` (LOG #45) and tested in an incognito window.

---

## 11. Folder structure

```
epl-predictor/
├── CLAUDE.md            # rules the agent follows
├── PLAN.md              # this file
├── LOG.md               # decision log (with pushback entries)
├── HANDOFF.md           # current state for the next chat; rewritten after each layer
├── README.md            # how to reproduce everything
├── requirements.txt     # pinned packages
├── data/
│   ├── raw/             # downloaded CSVs and scraped Understat data, never edited
│   └── live/
│       └── predictions_log.csv   # append-only log of live predictions
├── notebooks/01_exploration.ipynb
├── src/
│   ├── load_data.py     # load, clean, validate
│   ├── elo.py           # Elo ratings
│   ├── features.py      # form, context and style features (earlier matches only)
│   ├── understat.py     # scrape, join to football-data
│   ├── baselines.py     # historical shares, always home, Elo rule, bookmakers
│   ├── models.py        # logistic regression, Dixon-Coles, boosting, MLP
│   ├── evaluate.py      # metrics, walk-forward, bootstrap, curves, heatmaps
│   ├── predict.py       # predict one match, with input checks
│   ├── live.py          # fetch current-season fixtures, results, odds, style data
│   ├── update_live.py   # predict, log, score and rebuild the live page
│   ├── build_site.py    # fills the webpage templates
│   └── run_all.py       # one command rebuilds the main report
├── site/
│   ├── template.html        # main report
│   └── season_template.html # "This season" page
├── tests/
├── outputs/{figures,tables}/
├── docs/                # generated webpage (index.html, season.html)
└── .github/workflows/update.yml   # optional scheduled update
```

---

## 12. Working practices

- **`LOG.md`:** every decision gets a numbered entry: what, why, who decided,
  and **Pushback** when I corrected or redirected the agent. Committed to Git often.
- **Decisions:** for every significant decision, the agent explains it simply
  and gives the options with the advantages and disadvantages of each
  (see `CLAUDE.md`).
- **Docstrings:** the `python-docstrings` skill from HW3 runs on each module
  after its tests pass, and once more at the end. I review its
  "assumptions to check".
- **Keep it simple:** start with the simplest version; the agent asks before
  adding complexity.
- **League-agnostic code.** The league is a setting (e.g. `LEAGUE = "E0"`),
  not built into the code. No hard-coded team counts, match counts or
  matchweek numbers (20 / 380 / 38): compute them from the data.
  Elo and rolling features are calculated per league. Team-name mappings
  are stored per league. The project runs on the Premier League only,
  but other leagues can be added later without rewriting the code.
- **Git:** commit after each layer, so any step can be undone.
- **Public repo:** no API keys or secrets.

---

## 13. Open decisions (for me)

- [x] Gradient boosting library: scikit-learn `HistGradientBoostingClassifier`
      (no new dependency), LOG #23.
- [x] Neural network library: scikit-learn `MLPClassifier`, LOG #24.
- [x] Dixon-Coles: own code; time weighting ξ tuned on walk-forward, weekly
      refit, promoted teams start at the relegated average, small fixed
      penalty, LOG #25.
- [x] Rolling window for form and style: **10 matches** (LOG #8 rule, LOG #20).
- [x] Early-season test: form × share in LR, **dropped** (LOG #32, #33).
- [x] Elo K re-check inside a model: **K = 50 kept** (LOG #34, #35).
- [x] Layer 3 (Understat): skipped, moved to Optional (LOG #37).
- [ ] (Only if the optional style layer is done, LOG #37.) Understat data in the repo: the brief asks for the evaluation data in the
      submission, so at least the match-level table used for evaluation must be
      included. Decide between the raw scraped files and only the processed
      feature table, after checking Understat's terms of use.
- [ ] (Only if the optional live page is built, LOG #50.) Live page updates: by
      hand, or automated with GitHub Actions (and how often).
- [ ] Which optional extras, if any.
- [x] Live bookmaker benchmark: Pinnacle on the test seasons, average closing
      odds (`AvgC*`) on the live season, plus a test-season check of average
      vs. Pinnacle (LOG #5).
- [x] Early-season matches: rolling form carries over from the previous
      season; promoted teams get the average of past promoted teams until they
      have enough matches (LOG #6).

---

## 14. Submission checklist (Canvas)

- [ ] Public webpage URL, checked in an incognito window
- [ ] Source code and project files (public GitHub repo), including the
      evaluation data, test cases and README with reproduction steps
- [x] `run_all.py` recreates every number and figure in the main report
- [ ] (Only if the optional live page is built, LOG #50.) `update_live.py` runs
      cleanly and the prediction log is append-only
- [x] All tests pass after a clean rebuild
- [x] Test set used once; the result is logged
- [x] No API keys or secrets in the repo
- [ ] Reflection report (1–2 page Google Doc), written by me, with at least
      one evaluation pushback

---

## 15. Homework requirements map

Every requirement in the brief, and where this plan covers it.

| Requirement (brief) | Where it is covered |
|---|---|
| A problem where AI/ML is appropriate; whether it can be done without AI and why ML could improve it | §1, §2; webpage sections 1–2 |
| ML is central to the solution | §1, Layers 1–4 |
| Find, collect or create the data; document sources (with links) and how they were used | §5; webpage section 4 |
| Input, output, and the data/labels the solution relies on | §1; webpage section 3 |
| Model choice and why over at least one alternative, with trade-offs | Layer 2; webpage section 6 |
| Evaluation on data not used to develop the system | §5 split, §7; test set opened once |
| Appropriate measures | §7 |
| Better than a reasonable non-AI approach, and where it still fails | §7 comparisons, Layer 4; webpage sections 8 and 10 |
| How the code handles errors or unexpected inputs | §9 error-handling tests; webpage section 11 |
| One complete solution before extra analyses or polish | §3, layer order |
| Webpage: findings, conclusions, limitations | §10 |
| Public GitHub repo, README to reproduce numbers and figures | §3, §9 clean rebuild, §14 |
| Evaluation data and test cases submitted | §3, §13, §14 |
| No API or secret keys in the repo | §12, §14 |
| Public URL tested in an incognito window | §10, §14 |
| Reflection written without AI, with at least one pushback (especially on evaluation) | §4, §12 (`LOG.md` pushback entries), §14 |
