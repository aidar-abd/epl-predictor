# Decision log

Numbered decisions, newest at the bottom. Past entries are never rewritten;
a reversed decision gets a new entry that points to the old one.
Format: decision · why · options considered · who decided · pushback (if any).

## 2026-12-09

**1. Python 3.13 in a project venv (`.venv/`).**
- Why: newest Python installed on the machine; all Layer 0 packages support it.
- Options: 3.13, 3.12, 3.11 (all installed).
- Who: Agent (mechanical choice), stated in the Layer 0 summary.

**2. `requirements.txt` pins direct dependencies only, added layer by layer.**
- Why: keeps the file readable; the clean rebuild (PLAN §9) will confirm it is enough.
- Options: pin direct dependencies; pin the full `pip freeze` (~100 packages).
- Who: Agent, stated in the Layer 0 summary.

**3. Raw football-data files: completed seasons downloaded once, current season re-downloaded each run.**
- Why: raw data is never edited, but 2026-27 is still being played. Every
  download is recorded in `data/raw/football-data/manifest.csv` (date, URL, SHA-256, rows).
- Who: Agent, stated in the Layer 0 summary.

## 2026-12-10

**4. Exploration notebook Part B (Understat) runs at the start of Layer 3, not in Layer 0.**
- Why: build one complete solution (Layers 1–2) on football-data first, as the
  brief asks; the Understat scrape is the riskiest data step and is only needed
  from Layer 3.
- Options: (a) keep Part B at the start of Layer 3; (b) scrape Understat and do
  Part B now, before Layer 1.
- Who: Agent → Student (chose a).

**5. Bookmaker benchmark: Pinnacle closing odds on the test seasons, average closing odds on the live season.**
- Why: the 2026-27 file has no Pinnacle odds (`PSCH/PSCD/PSCA`); `AvgCH/AvgCD/AvgCA`
  and `B365CH/B365CD/B365CA` exist. Pinnacle is the toughest benchmark, so the
  test seasons keep it.
- Extra check: on the test seasons, also score the average closing odds and
  report how close they are to Pinnacle. If close, the switch for the live page
  does not matter, and the page says so.
- Options: (a) Pinnacle on test, average on live; (b) average closing odds
  everywhere; (c) Bet365 closing odds everywhere.
- Who: Agent → Student (chose a).

**6. Early-season form: carry over from the previous season.**
- Finding: 402 of 3,040 training matches (13%) have a team with fewer than 5
  earlier matches in the same season. All are in the first 5 rounds (about 50
  per season; latest is the 58th match of 380).
- Decision: rolling form uses each team's last N **league** matches, across
  season boundaries. Promoted teams (no Premier League matches last season)
  get a fallback: the average value of promoted teams in earlier seasons, until
  they have N matches of their own.
- Why: the model must predict these matches on the test seasons and the live
  page anyway; dropping them would make the evaluation look better than it is.
  Elo already carries over between seasons in the same way.
- Possible later test: a feature for "how many of the last N matches were this
  season", kept only if it lowers walk-forward log loss.
- Options: (a) drop them from training; (b) league averages until 5 matches;
  (c) carry over from last season, with a promoted-team fallback.
- Who: Agent → Student (chose c).

**7. The agent raises one decision at a time (added to `CLAUDE.md`).**
- Why: several decisions in one message are hard to discuss and follow up.
- Options: (a) one decision per message, wait for the answer; (b) several
  decisions grouped in one message.
- Who: Student.
- Pushback: at the start of Layer 1 the agent presented three decisions
  (rolling window, Elo K/H, promoted-team fallback) in one message; the
  student asked for one at a time.

**8. Rolling window (5 vs 10): choose on walk-forward validation, with the rule fixed in advance.**
- Rule: build form features for N = 5 and N = 10; fit logistic regression
  (Elo + form + context) for each; compare the average log loss over 2021-22,
  2022-23, 2023-24. Paired bootstrap (2,000 resamples of the 1,140 matches,
  fixed seed) gives a 95% interval for the difference. If the interval excludes
  0, keep the better window; if it includes 0, choose 5. The chosen N is used
  for every rolling feature group later (PLAN §6).
- Why: evidence-based, and the tie-break is set before seeing results.
  5 also shortens the promoted-team fallback.
- Options: (a) choose on walk-forward with this rule; (b) fix 5; (c) fix 10.
- Who: Agent → Student (chose a). Applied in Layer 1, Part 5.

**9. Elo: plain (results only), K and H tuned on a 30-point grid.**
- Grid: K ∈ {10, 15, 20, 25, 30, 40} × H ∈ {0, 25, 50, 75, 100}. Score: Elo
  rule log loss (draw chance = training draw rate), averaged over the three
  walk-forward seasons. If the best value is on the edge of the grid, the agent
  stops and proposes widening it.
- Fixed by PLAN (not tuned): start 1500 in 2010-11; one-third pull-back to the
  average each summer; promoted teams start at the relegated teams' average.
- Plain Elo: no form, shots or margin of victory inside the rating. Form and
  other signals stay separate features so the ML model learns their weights
  and the ablation can measure what each adds. Margin of victory is a
  candidate to test later, with the usual keep/drop rule.
- Known limitation: H is constant, so 2020-21 (no crowds) is over-credited.
- Options: (a) 30-point grid; (b) fixed K = 20, H = 65; (c) ~190-point fine grid.
- Who: Agent → Student (chose a, plain Elo for Layer 1).
- Pushback: the student asked why Elo uses only K and H and whether form or
  other variables should go into the rating; the agent explained the
  separation and offered margin of victory as a later test.

**10. Promoted-team fallback for form: padding with the average of earlier promoted teams (refines #6).**
- Promoted team = a team with no Premier League match in the previous season
  (worked out from the files; this always matches reality). Its Premier League
  matches from two or more seasons earlier are ignored.
- Fallback value, for each form stat separately: the per-match average of
  promoted teams over their first N matches, pooled over all **earlier**
  seasons only (from 2011-12, the first season where promotion can be
  identified), recomputed each season.
- Combination (padding): with k own matches (k < N), form = (sum over the k
  real matches + (N − k) × fallback) ÷ N. From match N on, the team's own last N.
- Why: uses real results from the first match, avoids a jump at match N, no
  leakage (current-season promoted teams never enter the average).
- Data (2011-12 → 2022-23): 3 promoted teams per season, ~1.0 points per match
  (first 5, first 10 and whole season alike) vs ~1.45 for established teams;
  17 of 36 had a Premier League spell 2+ seasons earlier.
- Options: (a) padding; (b) switch from fallback to own form at match N;
  (c) Championship (`E1`) form.
- Who: Agent → Student (chose a).
- Pushback: the student questioned "who is promoted" (promotion is a fact,
  not a choice); the agent clarified it meant how the code identifies promoted
  teams, and how to treat their older Premier League matches.

**11. `python-docstrings` skill installed; run module by module.**
- Copied unchanged from HW3 to `.claude/skills/python-docstrings/SKILL.md`
  (will be public with the repo). Runs after each part's module is tested and
  approved; `download_data.py` (no tests) waits for the final pass over
  `src/` and `tests/`. First run: `config.py`, `load_data.py`.
- Why: matches `CLAUDE.md`; small reviews of the "assumptions to check" list.
- Options: (a) module by module; (b) once at the end of Layer 1; (c) no
  skill, agent writes docstrings as it goes.
- Who: Agent → Student (chose a).

**12. "Always home" baseline: pure rule, reported by accuracy only.**
- It gives the home win 100%, so its log loss is infinite (618 of the 1,140
  validation matches were not home wins). Results tables show log loss "∞"
  with a note; accuracy (45.8% on validation, same as historical shares) is
  reported. Used on the webpage to show why probabilities matter more than picks.
- Options: (a) accuracy only, log loss ∞; (b) soften to "home win at p%";
  (c) drop the baseline.
- Who: Agent → Student (chose a).
- Also in Part 2 (mechanical, kept from Layer 0): bookmaker margin removed by
  the proportional method (1/odds divided by their sum).

**13. Elo K grid extended to 50, 60, 80; chosen K = 50, H = 75.**
- On the first grid (LOG #9) the best was K = 40, H = 75 (0.9676), on the edge
  of K. Extended with K ∈ {50, 60, 80} × the same five H (15 more combinations).
- Result (Elo rule, mean walk-forward log loss): K = 50, H = 75 gives 0.9673
  (seasons 0.9803 / 0.9707 / 0.9509); K = 40: 0.9676, K = 60: 0.9682,
  K = 80: 0.9721. Both K and H are now inside the grid. H = 75 is best at
  every K; H = 0 is always worst. The surface is flat near the best
  (K 40–60 within 0.001).
- For scale: historical shares 1.0582, Pinnacle 0.9328.
- Options: (a) add K 50/60/80; (b) keep K = 40; (c) K 40–100 in steps of 5.
- Who: Agent → Student (chose a); K = 50 picked by the pre-set rule (lowest
  log loss).
- Student hand-checked one Elo update (Man City 1–3 Leicester, 6 Feb 2016:
  E = 0.584394, new ratings 1607.9405 / 1682.1702) on 2026-12-10; recorded in
  `tests/test_elo.py`.

**14. Rest days: capped at 14; every season opener set to 14.**
- Feature: days since the team's previous league match, min(days, 14), for
  home and away team. First match of a season (summer gap, or no earlier
  Premier League match for a promoted team) = 14.
- Data (training seasons): median 7 days, 95% ≤ 15; maximum 107 (2020 pause);
  summer gap ~83 days; returning promoted teams up to 1,182. Points per match
  show no fatigue pattern (≤ 3 days: 1.52, others 1.30–1.39), probably
  confounded by big clubs' congested schedules; cup and European matches are
  not in the data (known limitation).
- Why a cap: logistic regression gives one weight per feature, so uncapped
  extremes would dominate the fit. Kept in the feature list; the ablation
  decides whether it stays.
- Options: (a) cap 14; (b) cap 21; (c) leave rest days out; (d) ln(min(days, 14)).
- Who: Agent → Student (chose a).
- Pushback: the student asked why a cap is needed, which features it affects,
  and whether a log would do the job; the agent explained and added (d).

**15. Matchweek feature: season progress from 0 to 1.**
- Feature: average of the two teams' match number this season ÷ matches per
  team per season, computed from the data as 2 × (teams − 1). One value per
  match; league-agnostic, no hard-coded 38.
- Data (training seasons): home wins 41% in matches 1–10 vs ~46% later; draws
  19.4% in matches 30–34 (noisy, ~400 matches per group). The two teams' match
  numbers differ by more than 2 in only 0.5% of matches.
- How it works: in logistic regression it only shifts the baseline (one
  weight per result); "trust form less early" is an interaction that only the
  Layer 2 models (boosting, MLP) can learn by themselves. Expected gain in
  logistic regression is small; the ablation decides.
- Options: (a) progress 0–1; (b) raw match number; (c) (a) + early-season
  flag; (d) leave out.
- Who: Agent → Student (chose a).
- Pushback: the student asked why the feature is needed and how it works; the
  agent corrected its earlier claim that logistic regression could use it to
  "trust form less early" (that needs an interaction term).

**16. Form statistics: the PLAN list, 6 per team.**
- Per team, average per match over the last N league matches (padding for
  promoted teams, LOG #10): points, goal difference, shots for, shots against,
  shots on target for, shots on target against. 12 columns.
- With rest days (2), promoted flag (2) and season progress (1), the form and
  context group has 17 columns; with Elo (3), 20 features in total.
- Why: the list was written before tuning; overlap (points vs goal
  difference, shots vs shots on target) is handled by logistic regression's
  default regularisation and shown in a correlation table in Part 5.
- Options: (a) PLAN list, 12 columns; (b) compact differences, 8 columns;
  (c) PLAN list + goals for/against, 16 columns.
- Who: Agent → Student (chose a).

**17. Form hand-check: a light check of the rule, not of every input.**
- The student checked, on 2026-12-10, Burnley's points form before Chelsea
  3–0 Burnley (27 Aug 2016, N = 5): own matches k = 2 (0 and 3 points);
  promoted teams 2016-17 = Burnley, Hull, Middlesbrough (Burnley's 2014-15
  matches ignored); fallback 77 / 75 = 1.026667; padded form 1.216. All match
  the code. The 15 per-team totals behind the 77 points were taken from the
  agent's table; they are recomputed from the raw CSVs by
  `test_promoted_team_padding_matches_raw_csv`. Recorded in `tests/test_features.py`.
- Why: the hand-check's value is confirming the agent applied the student's
  rule (LOG #10) as intended; the automated tests, written by the agent,
  cannot catch a misunderstanding of the rule.
- Options: (a) 5-minute check of the rule (Burnley's matches, promoted teams,
  formula); (b) drop the form hand-check, rely on automated tests; (c) full
  check of all 75 matches.
- Who: Agent → Student (chose a).
- Pushback: the student asked whether a function could replace the hand-check
  and then proposed dropping it as too slow; the agent explained that a
  function it writes cannot check its own understanding, and offered the
  shorter check with all inputs prepared.

**18. History guard: features and Elo refuse data that does not start in 2010-11.**
- `build_features` and `compute_elo` stop with a clear error unless the data
  starts in `WARMUP_SEASONS[0]` (2010-11). Promotion, the promoted-team
  fallback and Elo all depend on the earliest season given; starting later
  silently changed them (e.g. starting in 2015-16 misses all 2015-16 promoted
  teams). Tests on toy data pass `first_season=None`.
- Why: Layers 2, 4 and 6 call these functions again; a silent change there
  would be hard to spot.
- Who: Agent proposed (docstring "Also noticed"), Student approved.
- Pushback: the student asked what the guard was for before approving.

**19. Logistic regression: multinomial, standardised features, default C = 1.**
- Fixed (standard): one multinomial model for H/D/A; features standardised
  with mean and spread from each round's training seasons only.
- Regularisation: scikit-learn default C = 1 (L2), not tuned, the same for
  every feature set so the ablation is a clean comparison. Results at
  C = 0.1 and C = 10 are reported as a sensitivity check only, not used to choose.
- Library: scikit-learn 1.10.0 added to `requirements.txt` (planned for Layer 1).
- Options: (a) C = 1, no tuning; (b) tune C on {0.01, 0.1, 1, 10} per
  feature set; (c) no regularisation.
- Who: Agent → Student (chose a).
- Note: scikit-learn 1.10 deprecates `C`; the code passes `alpha = 1 / C`
  (identical model). Sensitivity: log loss changes by at most 0.0003 for
  C = 0.1 / 1 / 10.

**20. Rolling window: N = 10 (by the LOG #8 rule).**
- Logistic regression (Elo + form + context), walk-forward mean log loss:
  N = 5: 0.9603; N = 10: 0.9514. Paired bootstrap N = 5 minus N = 10:
  +0.0089, 95% CI [+0.0008, +0.0170]: excludes 0 (just), so N = 10.
- Trade-off check (student asked whether N = 10 hurts early-season and
  promoted-team matches), N = 5 minus N = 10, positive = N = 10 better:
  matches 1–5: −0.0163 [−0.0371, +0.0042] (N = 5 better on average, not
  significant); matches 20–38: +0.0176 [+0.0055, +0.0291]; matches with a
  promoted team: +0.0182 [+0.0034, +0.0326] (N = 10 better). The early-season
  cost is included in the overall result. No hybrid design was made from this
  split (it would be selection on the same validation matches).
- Who: pre-set rule (LOG #8); Student approved.
- Pushback: the student questioned whether the small gain outweighs the cost
  of relying on older matches; the agent split the difference by season stage
  and promoted teams.

**21. Form and context group (groups 2 + 2b): kept.**
- Ablation (logistic regression, N = 10): Elo + home 0.9621 → + form and
  context 0.9514; difference −0.0107, 95% CI [−0.0210, −0.0005], better in
  3 of 3 seasons. Passes the PLAN §6 keep rule.
- First results (walk-forward mean log loss): historical shares 1.0582;
  always home ∞ (accuracy 45.8%); Elo rule 0.9673; LR Elo 0.9621;
  LR Elo + form + context 0.9514; Pinnacle 0.9328. Best LR vs Elo rule
  −0.0159 [−0.0271, −0.0037]; best LR vs Pinnacle +0.0186 [+0.0068, +0.0298]
  (bookmakers still better; no "too good to be true" flag).
- Checks: label shuffle 1.0583 vs shares 1.0540 (no leak); train vs
  validation gap −0.040 to +0.006 (no overfitting); with Elo in the model,
  recent points get a negative weight: checked in the raw data (within each
  Elo band, form above the Elo-typical level wins less), read as Elo with
  K = 50 over-crediting lucky runs, not a bug.
- Who: pre-set rule (PLAN §6); Student approved.

**22. Layer 2 list: early-season test.**
- Candidate feature for Layer 2: share of the last N matches played this
  season (real, not carried over or padded). Lets gradient boosting and the
  MLP discount stale form early in the season (logistic regression would need
  a hand-built interaction). Judged with the PLAN §6 keep rule. Origin: LOG #6
  idea, and the early-season split in #20.
- Who: Agent → Student (added to the list; to be raised as a decision in Layer 2).
