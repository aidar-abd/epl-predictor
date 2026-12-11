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

**23. Gradient boosting: scikit-learn `HistGradientBoostingClassifier`; no XGBoost cross-check.**
- Why: no new dependency (scikit-learn 1.10.0 is already pinned), same fit/predict
  style as logistic regression, multiclass log loss and early stopping built in.
  At ~2,300–3,000 training matches the libraries' speed differences do not
  matter, and the expected score gap between well-tuned libraries (a few
  thousandths) is smaller than our bootstrap interval (~±0.01).
- Note: it grows trees leaf-wise (like LightGBM), so tree size and the minimum
  matches per leaf are controlled in the tuning grid (decision 4).
- Options: (a) LightGBM; (b) XGBoost; (c) scikit-learn `HistGradientBoostingClassifier`
  (not in PLAN); plus an optional one-off XGBoost run as a sensitivity check.
- Who: Agent → Student (chose c, no XGBoost check).
- Pushback: the student asked whether XGBoost would differ much from
  HistGradientBoosting or was worth trying; the agent explained both are the
  same method, the expected gap is within noise, corrected its earlier
  depth-wise vs leaf-wise point, and offered the cross-check (declined).

**24. Neural network: scikit-learn `MLPClassifier`.**
- Why: no new dependency; same fit/predict style as the other models; early
  stopping and an L2 penalty are single settings; reproducible with a fixed seed.
  The network is tiny (20 features, 1–2 small layers, ~3,000 matches), so
  PyTorch's extra control is not needed.
- Limitation (to report): its early stopping holds out a random 10% of the
  training matches, not the most recent ones (no leakage: validation seasons
  are never used). No dropout.
- Options: (a) scikit-learn `MLPClassifier`; (b) PyTorch.
- Who: Agent → Student (chose a).

**25. Dixon-Coles: own code (scipy), with these settings.**
- Model: Poisson goals with team attack/defence, one home advantage, and the
  Dixon-Coles low-score correction ρ (0-0, 1-0, 0-1, 1-1). Scorelines up to
  10–10 summed into H/D/A; rows checked to sum to 1. Uses only past
  scorelines (not the 20 features), all known before kickoff.
- Time weighting: weight = exp(−ξ × days ago); ξ chosen on walk-forward mean
  log loss from {0, 0.001, 0.002, 0.003, 0.005} per day (half-lives ∞ / 693 /
  347 / 231 / 139 days). Best on the grid edge → stop and propose widening.
- Refit weekly, using only matches before that week (no leakage; later
  matches in a week do not see earlier same-week results).
- Data from 2015-16 (training start), as for the other models.
- Promoted teams: earlier Premier League spells ignored (as LOG #10); start at
  last season's relegated teams' average attack/defence (same as Elo). A small
  penalty pulls every team toward its starting value (league average for
  established teams, relegated average for promoted), fixed at about 3
  matches' worth of data, not tuned; sensitivity at half and double reported.
- Why own code: the promoted-team rule and the penalty are not supported by
  the package; transparent and hand-checkable like Elo; no new dependency.
- Options: (a) own code; (b) `penaltyblog` 1.13.2. Simpler variants offered
  and not chosen: fit once per season; no penalty.
- Who: Agent → Student (chose a, settings as proposed).

**26. Tuning of boosting and the MLP: small fixed grids, simplicity tie-break.**
- Boosting (`HistGradientBoostingClassifier`): max depth ∈ {1, 2, 3, 4, 6} ×
  min matches per leaf ∈ {20, 50, 100} (15 combinations). Fixed: learning rate
  0.05, at most 1,000 trees, early stopping (10 rounds without improvement),
  one seed; 3 other seeds reported as a check.
- MLP (`MLPClassifier`): hidden layers ∈ {(4), (8), (16), (32), (16, 16)} ×
  L2 penalty ∈ {0.001, 0.1, 1, 10} (20 combinations). Fixed: standardised
  features, Adam, early stopping (10 epochs without improvement); 5 seeds with
  predictions averaged, in tuning and in the final model.
- Rule (fixed before results): lowest mean walk-forward log loss; if a simpler
  setting (shallower trees, smaller layers, larger penalty) is within 0.001,
  pick the simpler one; best on a grid edge → stop and propose widening once.
- Reported caveat: tuned models' validation scores are slightly optimistic
  (picked on those seasons; LR was not tuned); Layer 4 test is the fair comparison.
- Options: (a) small fixed grids; (b) random search (~60 combinations);
  (c) library defaults.
- Who: Agent → Student (chose a).

**27. Gradient boosting result: depth 1, 50 matches per leaf (by the LOG #26 rule).**
- Validation curve (mean walk-forward log loss): best depth 1 / min leaf 50 =
  0.9616; log loss rises with depth (depth 6: 0.970–0.978). Depth 1 is the grid
  floor (cannot be widened), min leaf 50 is inside the grid. Stumps win: no
  evidence of useful feature interactions.
- Comparisons (paired bootstrap, 95% CI): boosting minus LR +0.0102
  [−0.0001, +0.0208] (LR better in 2 of 3 seasons); minus Elo rule −0.0057
  [−0.0155, +0.0054]; minus Pinnacle +0.0288 [+0.0167, +0.0411] (no "too good
  to be true" flag). Accuracy 56.0%.
- Checks: train vs validation gap +0.019 / +0.017 / −0.008 (mild overfitting;
  LR −0.007 / +0.006 / −0.040); early stopping kept 90–107 rounds; seeds 1–3
  give 0.9630–0.9635 (main seed ~0.0015 optimistic); label shuffle → baseline
  (now a test per model type).
- Trade-offs: below LR; less interpretable (no weights); moderate overfitting
  risk; low effort (no new package).
- Settings stored in `config.py` (`BOOST_DEPTH`, `BOOST_MIN_LEAF`); `run_all.py`
  stops if the rule picks differently. Also: `window_choice.csv` now rounded to
  4 decimals (it drifted in the 16th decimal; values unchanged).
- Who: pre-set rule (LOG #26); Student approved.

**28. MLP early stopping: our own, on holdout log loss (amends LOG #24, #26).**
- Finding: scikit-learn's `MLPClassifier` early stopping monitors holdout
  **accuracy**, not log loss, and keeps the best-accuracy weights. Diagnostic
  (training seasons 2015-16 → 2020-21, internal 10% holdout only): the accuracy
  rule stopped at epochs 6–93, while holdout log loss was lowest at epochs
  22–53 and rose again afterwards (1.00–1.06 by epoch 300). First grid with
  the accuracy rule: jumpy curve (4 units 0.989, 8 units 0.958, 16 units
  0.966), penalty almost irrelevant: under-trained networks.
- Decision: train one epoch at a time on a random, result-stratified 90% of
  the training matches; score log loss on the other 10%; stop after 10
  epochs without improvement; keep the best-epoch weights. Same grid, same
  selection rule, same 5 seeds (each with its own holdout). The grid is
  re-run once; no further variants.
- Options: (a) keep the accuracy rule; (b) own early stopping on log loss,
  random 10% holdout; (c) hold out the last training season, then refit on
  all for the chosen epochs; (d) no early stopping, L2 penalty only.
- Who: Agent → Student (chose b). Found by the agent from the jumpy
  validation curve before Part 2 results were reported.

**29. MLP grid widened once: hidden layers (1) and (2) added.**
- With log-loss early stopping (LOG #28) the first grid's best was (4) units,
  penalty 1 (0.9534), on the edge (smallest layer size). Smaller networks were
  better at every penalty. Added (1) and (2) × the same 4 penalties
  (8 combinations). A network with no hidden layer is the logistic regression
  (0.9514), so (1) is the natural limit; no second widening is possible.
- Options: (a) add (1) and (2); (b) add (2) only; (c) do not widen.
- Who: Agent → Student (chose a).

**30. MLP result: 2 hidden units, L2 penalty 0.1, 5 seeds averaged (by the LOG #26 rule).**
- Validation curve (after LOG #28, #29): lowest (2) / 0.001 = 0.9525; chosen
  the simplest within 0.001: (2) / 0.1 = 0.9528. Not on an edge ((1) is
  worse, best 0.9555). Simplest networks do best, as with boosting.
- Comparisons (paired bootstrap, 95% CI): MLP minus LR +0.0014 [−0.0057,
  +0.0087] (no meaningful difference); minus boosting −0.0088 [−0.0173,
  −0.0005]; minus Elo rule −0.0145 [−0.0231, −0.0055]; minus Pinnacle
  +0.0200 [+0.0096, +0.0302] (no "too good to be true" flag).
- Checks: train vs validation gap −0.001 / +0.004 / −0.043 (no overfitting);
  best epochs mostly 68–185, some seeds 388–749 (flat holdout loss); label
  shuffle → baseline.
- Limitation (to report): seed sensitivity. Other 5-seed sets give 0.9502,
  0.9577, 0.9592 (spread 0.009, vs 0.002 for boosting), larger than most
  gaps in the grid, so the choice among small networks is partly luck. The
  conclusion (MLP ≈ LR) does not depend on it.
- Trade-offs: ties LR; low interpretability; low overfitting risk; poor
  stability; higher effort (own early stopping, ~6 min of tuning).
- Not done: more seeds (e.g. 20) and a re-run of the grid (offered; would be
  re-tuning after seeing results).
- `run_all.py` now takes ~8–14 min; handling raised in Part 5.
- Who: pre-set rule (LOG #26); Student approved.

**31. Dixon-Coles result: ξ = 0.002 per day (half-life 347 days); two setting changes.**
- ξ grid (mean walk-forward log loss): 0 → 0.9672, 0.001 → 0.9624,
  **0.002 → 0.9616**, 0.003 → 0.9620, 0.005 → 0.9640 (interior). Penalty
  sensitivity: 1.5 / 3 / 6 matches' worth → 0.9624 / 0.9616 / 0.9616.
- Comparisons (paired bootstrap, 95% CI): minus LR +0.0102 [−0.0035, +0.0240];
  minus boosting −0.0000 [−0.0148, +0.0149]; minus MLP +0.0088 [−0.0049,
  +0.0223]; minus Elo rule −0.0057 [−0.0193, +0.0087]; minus Pinnacle +0.0288
  [+0.0179, +0.0397] (no "too good to be true" flag). Accuracy 54.8%.
- Checks: fitted home advantage 0.12–0.21 (log scale), ρ −0.04 to +0.03, Man
  City / Arsenal / Liverpool strongest; calibration close to LR; tests for no
  look-ahead, a planted leak, score shuffle, spells and promoted-team starting
  values. 2022-23 is its weak season (1.0074 vs Elo rule 0.9707): the agent
  first suspected the promoted-team rule, but over three seasons DC is slightly
  better than Elo for promoted teams in weeks 1–10 (−0.058 [−0.116, +0.005]);
  the losses come from teams whose level changed (Newcastle, Chelsea,
  Brentford, Leicester, Liverpool): with a ~1-year half-life it reacts slower
  than Elo K = 50.
- Train vs validation (−0.019 / +0.033 / −0.066) is not a clean overfitting
  measure for a time-weighted model (past matches scored with current strengths).
- Setting changes (vs LOG #25): (1) scoreline grid 10–10 → 15–15: the agent's
  claim that mass beyond 10 goals is negligible was wrong (0.06% for ~3.3
  expected goals); now stop if more than 1e-4 lies beyond 15, rows renormalised.
  (2) A fit counts as converged if its largest gradient is below 0.01.
- Trade-offs: ties boosting and the Elo rule, behind LR/MLP on average (not
  significant); most interpretable (attack/defence, home advantage, scores);
  low overfitting risk; uses only scorelines; slow to react to changes in
  level; highest effort.
- Hand-check offered (Burnley v Man City, 11 Aug 2023, `dc_hand_check.csv`);
  the student chose to skip it. The agent verified λ, ν and P(0-0) by hand.
- Who: ξ by the pre-set rule (lowest log loss, LOG #25); setting changes Agent
  → Student; Student approved.

**32. Early-season test (LOG #22): form × share interaction in logistic regression.**
- Share = fraction of a team's last N (= 10) league matches played this season,
  min(match number − 1, N) / N (known before kickoff). Six columns: home and
  away share, and share × points form, share × goal-difference form for each team.
- Why the interaction: the share alone nearly duplicates `SeasonProgress`
  (mean share vs progress capped at match 10: r = 0.996; the two teams' shares
  differ in 1.8% of matches); "trust form less early" needs form × share, which
  logistic regression cannot build itself, and the chosen boosting (depth 1)
  and MLP (2 units) are too simple to learn it.
- Rule: PLAN §6 keep rule on LR (Elo + form + context, N = 10). If kept, the
  columns go into every model and the boosting and MLP grids are re-run; the
  agent stops and reports before re-tuning. If dropped, no variants are tried.
  The test was designed after seeing Layer 1 results (noted as a caution).
- Options: (1) interaction version in LR; (2) share columns alone, as LOG #22
  wrote it; (3) no test, recorded as a limitation.
- Who: Agent → Student (chose 1).
- Pushback: the student asked for a more concise explanation of the decision.

**33. Early-season columns: dropped (by the PLAN §6 keep rule, LOG #32).**
- LR Elo + form + context: 0.9514 (0.9598 / 0.9706 / 0.9239); + 6 early-season
  columns: 0.9525 (0.9577 / 0.9794 / 0.9206). Difference +0.0011 [−0.0028,
  +0.0050], better in 2 of 3 seasons: fails (higher mean, CI includes 0).
  Matches with share < 1 (first 10 matches, 303): +0.0073 [−0.0049, +0.0199],
  so no help even where intended. No variants tried. The early-season weakness
  of N = 10 (LOG #20) stays a limitation.
- Kept in `run_all.py` (`early_season_test.csv`); it stops if the result flips.
- Who: pre-set rule (LOG #32).

**34. Elo K re-check as a model input.**
- Test K ∈ {10, 20, 30, 40, 50} (H = 75) as the input to LR (Elo + form +
  context, N = 10). Switch from K = 50 only if the best K beats it with a
  paired bootstrap interval excluding 0; otherwise keep 50. The Elo-rule
  baseline keeps K = 50 (tuned for the rule). Motivation: with Elo in LR,
  recent points get a negative weight (Layer 1 known issue).
- If K changes, the boosting and MLP inputs change; everything is re-tuned in
  one full `run_all.py` rebuild at the end of Part 5.
- Options: (1) test K 10–50 as the LR input; (2) keep K = 50, note as a limitation.
- Who: Agent → Student (chose 1).
- Pushback: the student asked how many full reruns the Layer 2 decisions
  need; the agent answered one at the end of Part 5 (two if a grid's choice
  changes and `config.py` must be updated).

**35. Elo K as a model input: keep K = 50 (by the LOG #34 rule).**
- LR (Elo + form + context) mean log loss by Elo K: 10 → 0.9545, 20 → 0.9523,
  30 → 0.9513, 40 → 0.9511, 50 → 0.9514. Best K 40 minus K 50: −0.0003
  [−0.0016, +0.0008], includes 0 → keep 50. No re-tuning needed.
- Correction to the Layer 1 reading (LOG #21): the negative weight on home
  points form (H − A) shrinks with lower K (−0.52 at K 50, −0.21 at K 10) but
  stays negative, so Elo over-crediting lucky runs explains it only in part;
  the rest is most likely overlap with goal difference and shots (r = 0.93).
- Kept in `run_all.py` (`elo_k_in_model.csv`); it stops if the result flips.
- Who: pre-set rule (LOG #34); Student approved Part 4.

**36. `run_all.py` runtime: run independent fits in parallel (joblib, 8 cores).**
- ~15 min, of which ~10 min is the MLP grid (28 settings × 5 seeds × 3
  seasons, fitted one after another). Parallel fits keep every seed fixed, so
  numbers must be identical; confirmed by comparing all tables byte for byte
  before the parallel version replaces the serial one.
- Options: (1) accept ~15 min; (2) parallel fits; (3) skip tuning by default
  behind a `--retune` flag (rejected: the default command would no longer
  rebuild every number).
- Who: Agent → Student (chose 2).

**37. Layer 3 (Understat team style) skipped; moved to the Optional section.**
- Risk check (separate scratch environment, project untouched): `soccerdata`
  2026.43.0 installs on Python 3.13 (~3 min), but its Understat reader fails on
  the first request (JSON error). Fetched directly, Understat's league pages
  (`/league/EPL/2023`) return a 27 KB generic page without the embedded match
  data the scraper reads: the site changed how it serves data. Fixing it would
  need reverse-engineering or a headless browser, with no guarantee.
- Why skip: the student has a few hours left; Layers 4–5 are required, Layer 3
  is not (the brief asks for one complete solution first). xG and style become
  an untested limitation on the webpage.
- PLAN updated: Layer 3 text moved to "Optional" (first step there: find a
  working xG source); Understat marked optional in §5, §13 and Layer 6. If
  done after Layer 4, results on the test seasons are exploratory.
- Options: (1) skip Layer 3, go to Layers 4–5; (2) spend ~30 min on another xG
  route first.
- Who: Agent → Student (chose 1, and asked to keep Layer 3 as an optional item).

**38. Parallel `run_all.py` confirmed (LOG #36).**
- Parallelism over grid settings (MLP and Dixon-Coles grids, MLP seed-set
  check); seed-level parallelism was tried first and gave no speed-up (one slow
  seed, 758 epochs, dominates). Full run 7.0 min (was 14.8, measured while
  another download ran); all 23 tables byte-for-byte identical to the serial run.
- Who: Agent (mechanical, within LOG #36).

**39. Layer 2 Part 5 trimmed for time; three checks moved, none dropped.**
- Done in Layer 2: combined results table; docstrings (short report); full
  `run_all.py` rebuild; tests; HANDOFF, PLAN and the Layer 4 starter prompt.
- Moved to Layer 4: learning curve (PLAN §8; it feeds Layer 4's learning vs
  irreducible error) and permutation importance (PLAN §6; feature groups are
  final now that Layer 3 is optional).
- Moved to Layer 5: the `run_all.py` integration test on a small sample
  (PLAN §9), next to the clean rebuild.
- Why: the student has a few hours left; Layers 4–5 are required.
- Options: (1) required items only, move the checks; (2) also learning curve
  and permutation importance now; (3) everything now.
- Who: Agent → Student (chose 1; docstrings kept, with a short report).
- Pushback: the student asked what made the wrap-up item slow and whether to
  skip docstrings; the agent explained that HANDOFF is most of it and the
  docstrings take ~5 min, and suggested the final whole-project docstring
  pass as the item to cut if time runs short.

**40. Headline model: logistic regression (Elo + form + context, N = 10); all models scored on the test set.**
- Why: best walk-forward mean (0.9514), simplest, interpretable, deterministic;
  the MLP is a statistical tie (+0.0014 [−0.0057, +0.0087]), so the simpler model wins.
- Test set: LR is the headline (fixed before opening the test seasons). Also scored,
  for comparison only: MLP, boosting, Dixon-Coles, Elo rule, historical shares,
  always home, Pinnacle closing and average closing odds (LOG #5). Test results
  cannot change the headline model. Bootstrap CIs for LR vs Elo rule, Pinnacle, MLP.
- Options: (A) LR; (B) MLP; (C) LR + MLP average (new, unvalidated).
- Who: Agent → Student (chose A).

**41. Test protocol: walk-forward, same as validation; settings frozen.**
- Train 2015-16 → 2023-24, score 2024-25; train 2015-16 → 2024-25, score 2025-26
  (`walk_forward(score_seasons=TEST_SEASONS)`, no new protocol code).
- Frozen (current `config.py`): Elo K 50 / H 75; N = 10; LR C = 1; boosting depth 1 /
  leaf 50; MLP (2) / L2 0.1 / 5 seeds; Dixon-Coles ξ 0.002; same features, bootstrap
  seed and count. Written to a `test_settings` table before the test seasons are loaded.
- Why: same procedure as validation and as real use (refit each summer); training on
  2024-25 to score 2025-26 is not leakage (all earlier matches).
- Options: (A) walk-forward; (B) one fit on 2015-16 → 2023-24 for both seasons.
- Who: Agent → Student (chose A).

**42. Learning curve (LR and MLP) and permutation importance (LR, by group), validation only.**
- Learning curve: LR and MLP (frozen settings, 5 seeds) trained on the last 1, 2, 4
  and all available seasons (6/7/8, data from 2015-16) before each validation season;
  same three validation seasons, mean log loss. Only training rows change; Elo and
  form keep full history, so features are identical.
- Permutation importance: LR, feature groups shuffled as one block — Elo (3), form (12),
  context (5); 10 repeats per validation season, model trained for that season.
  Groups, not single columns, because form and Elo overlap (r = 0.93).
- Why: feeds the learning vs irreducible error and "which inputs matter" sections;
  the MLP curve shows whether the flexible model is the one short of data.
- Options: (A) LR only, groups; (B) A + MLP learning curve; (C) A + per-column importance.
- Who: Agent → Student (chose B).

**43. Error-analysis scope: lean full (B); big clubs = top 6 by Elo at season start.**
- Core (webpage needs it): test results for all models (log loss per season, skill,
  accuracy); bootstrap CIs for LR vs Elo rule, Pinnacle, MLP; average-odds vs Pinnacle
  (LOG #5); LR calibration plot + prediction spread, confusion matrix + draw recall;
  LR train vs test gap.
- Plus: errors by group (season; promoted vs established; big vs small clubs); the 10
  most confidently wrong matches for LR only, with a one-line "what happened" from a
  quick web check and a source link; error heatmap (models × test matches, easy → hard).
- Big club = one of the 6 highest Elo ratings at the start of the season (computed
  from data, league-agnostic); "big vs small" = exactly one side is big. Promoted =
  existing `HomePromoted`/`AwayPromoted` flag. Fixed before opening the test seasons.
- Options: (A) full PLAN list, 10 worst for every model; (B) lean full; (C) core only.
- Who: Agent → Student (chose B and the big-club definition).

**44. Test-set bookmaker benchmark: average closing odds (headline); Pinnacle on its subset.**
- Found on opening the test seasons (before any result was scored or shown):
  Pinnacle closing (and opening) odds are missing for 170 of 760 test matches, all
  in 2025-26 from 2026-01-17 on (football-data stopped publishing them). Average
  closing odds and all features are complete.
- Decision: average closing odds (`AvgC*`) are the headline benchmark on all 760
  matches (as on the live page, LOG #5). Pinnacle closing is scored, with every model,
  on the 590 matches that have it; the LOG #5 average-vs-Pinnacle check uses those 590.
  "Too good to be true" is checked against both.
- Options: (A) average headline + Pinnacle subset; (B) Pinnacle only, 590 matches;
  (C) Pinnacle filled with average odds where missing.
- Who: Agent → Student (chose A).

**45. Page tool: `string.Template` (standard library); hosting: GitHub Pages from `docs/`.**
- Templates in `site/`, generated page in `docs/` (PLAN §11). `Template.substitute()`
  raises on any missing value, so the build stops; tables via `pandas.to_html`.
  Relative paths; figures copied into `docs/`; `docs/.nojekyll`.
- Hosting: GitHub Pages, default branch, `/docs` folder (Pages can only serve the
  root or `/docs`). `layer-5` must be merged before publishing. Replaces Netlify in
  PLAN §10. The student pushes and publishes.
- Options: template A1 `string.Template` / A2 Jinja2 (new dependency); hosting
  B1 GitHub Pages / B2 Netlify.
- Who: Agent → Student (chose A1 + B1).
- Pushback: the student asked whether GitHub Pages is easy to set up; the agent
  listed the steps (public repo, Settings → Pages → branch + `/docs`).

**46. Main page content: full PLAN §10 order, existing outputs, plus one results chart.**
- Sections 1–13 as in PLAN §10. Tables: `layer2_results` (validation), `test_results`,
  `test_comparisons`, `test_results_pinnacle_subset`, `test_confusion_lr`,
  `permutation_importance`, `test_errors_by_group`, `test_worst_lr` (with the student's
  notes and links). Figures: `calibration_lr`, `learning_curve`, `error_heatmap`, and
  a new results chart (test log loss by model, bookmaker line, LR 95% CI).
  "Always home" shown as ∞ with a footnote. All prose numbers filled by Python.
- Options: A existing figures only; B + results chart; C B + per-season chart.
  A shorter 8-section page was also considered.
- Who: Agent → Student (chose full version with B).
- Pushback: the student asked for a concise version; the agent's short version cut
  learning vs irreducible error to one line. The student asked where it was shown and
  why it was missing (required by the brief, PLAN §10 item 10), then chose the full version.

**47. README (lean), integration test as a fast pipeline test (B1), joblib pinned.**
- README: what it is, page link, setup, commands, page item → CSV/figure → function
  map, data and credits, repo layout, how AI was used. No hand-typed results.
- Integration test: one pytest chaining load → Elo → features → walk-forward LR →
  page build on a few seasons, in a temp folder (seconds). Deviation from PLAN §9's
  wording ("`run_all.py` on a two-season sample"): `run_all.py` stops by design when
  a grid disagrees with `config.py`, which a small sample would trigger. The full
  `run_all.py` is checked by the clean rebuild instead.
- `joblib` pinned in `requirements.txt` (imported directly by `run_all.py`; was only
  installed through scikit-learn).
- Options: B1 pipeline test; B2 `--sample` mode in `run_all.py`; B3 full run as an
  opt-in slow test.
- Who: Agent → Student (chose B1, README and pin).
- Pushback: the student asked what an integration test is and why it is needed, what
  a joblib pin is, and for the options in simpler language.

**48. Results chart: no CI whisker on LR's bar; paired CIs in the subtitle and text.**
- A CI on LR's own mean log loss is wide (shared hard matches) and would overlap the
  bookmaker bar, wrongly suggesting no difference; the paired test shows LR is worse
  than average odds (+0.0208 [+0.0069, +0.0346]). Amends LOG #46.
- Options: A no whiskers, paired CIs in subtitle; B extra panel of paired differences;
  C whisker as planned.
- Who: Agent → Student (chose A).

**49. `scipy` also pinned (same reason as `joblib`, LOG #47).**
- `dixon_coles.py` imports `scipy` directly; it was only installed through scikit-learn.
  Pinned at the venv's versions (`scipy==1.18.1`, `joblib==1.6.0`); no result changes.
- Who: Agent (mechanical, within LOG #47).

**50. Layer 6 ("This season" live page) moved to Optional.**
- The brief requires one webpage (problem, data, model, evaluation, comparison with a non-AI
  approach, limitations), a public repo with README, and the reflection; it does not require a
  live page. Layers 0–5 are the complete solution. The student is short on time.
- PLAN updated as for Layer 3 (LOG #37): the Layer 6 heading stays with a pointer; its plan moves
  under "Optional"; deliverables, data split row, §10 Page 2, §13, §14 checklist and §15 map marked
  optional; CLAUDE.md project goal updated. HANDOFF: next step is publishing, not Layer 6.
- Options: (1) move to Optional; (2) keep Layer 6 as the next layer.
- Who: Student.
