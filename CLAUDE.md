# CLAUDE.md

Guidance for Claude Code (the AI agent) working in this project.

- **Homework brief:** `../15.561 FA26 HW 4_ AI-Assisted Machine Learning Project.md`
  (in the parent HW4 folder, outside this repo). If the brief and this file
  disagree, the brief wins.
- **Project plan:** [PLAN.md](PLAN.md). Follow it layer by layer, and update it
  when the student changes a choice.
- **Decision log:** [LOG.md](LOG.md).
- **Handoff:** [HANDOFF.md](HANDOFF.md). **Read it first** at the start of every
  chat: it says what is done, where things are, and what comes next.

## One layer per chat

- Each layer of `PLAN.md` is done in **its own chat**, to keep the work organized
  and the context small. When a layer is complete, stop; do not start the next
  layer in the same chat.
- **Every time a layer is complete**, update `HANDOFF.md` before the chat ends:
  what was built, key numbers and checks, decisions made (with LOG numbers),
  known issues, open questions, and the first steps for the next layer.
  Also update the layer's status line in `PLAN.md`.
- `HANDOFF.md` describes the **current** state: rewrite it, do not just append.
  The history lives in `LOG.md` and Git.
- **After `HANDOFF.md` is updated**, end the chat by giving the student a
  ready-to-paste **starter prompt** for the next layer's chat, in a code block.
  It should:
  - name the layer to start and point to `CLAUDE.md`, `HANDOFF.md`, `PLAN.md`
    and `LOG.md` (read in that order);
  - list the open decisions the new agent must raise before building;
  - list anything the student still has to do first (e.g. commit, review);
  - repeat the working rules that matter most for that layer (e.g. stop after
    each part, propose don't decide, no test-set use).
  Keep it short: the details belong in `HANDOFF.md`, not in the prompt.

## Project goal

MIT 15.561 (Fall 2026), HW 4: AI-Assisted Machine Learning Project.

Build an ML model that predicts the result of a Premier League match before
kickoff (home win / draw / away win probabilities), evaluate it on seasons it
never saw, compare it with simple non-AI rules and with bookmaker odds, and
present it on a public webpage backed by reproducible code. A second page
with live 2026-27 predictions is optional (LOG #50).

Writing code is only part of the job. The point is choosing a problem where ML
fits, sound data and model choices, honest evaluation, and correct conclusions.

## Roles and responsibilities

### The student (owner of the work)

The student is responsible for the problem, data, model choice, evaluation, and
every claim that is submitted. Specifically, the student:

- Chooses and approves features, models, metrics and settings.
- Approves each layer of `PLAN.md` before the next one starts.
- Checks key numbers by hand before trusting them.
- Pushes back, corrects the agent, or rejects suggestions where needed.
- Writes the 1–2 page reflection report **personally, without AI help**.
- Owns and publishes the public GitHub repository and webpage, and submits on Canvas.
- Tests every public URL in an incognito/private browser window before submitting.

### Claude Code (the AI agent)

The agent may help with: planning, finding and preparing data, writing and
debugging code, integrating and evaluating models, building charts, drafting
webpage text, building the webpage, and writing tests and the README.
In doing so, the agent must:

- **Propose, don't decide.** Follow the decision rules below.
- **Show your checks.** For every key number, say how it was computed and give a
  sanity check (row counts, totals that match, join counts, null counts).
  Flag anything surprising instead of hiding it.
- **Be honest about limitations:** small samples, noisy results, missing data,
  and places where correlation could be read as causation.
- **Keep it simple.** Start with the simplest version that works. Ask before
  adding complexity, extra analyses or visual polish. The brief asks for one
  complete ML solution before anything extra.
- **Do not write the reflection report**, and do not draft, outline or edit its
  prose. The agent may answer factual questions about what happened in the
  session (for example "which command did we run?").
- **Do not push to GitHub, publish the webpage, or make anything public**
  without the student's explicit go-ahead each time.

## How to present decisions (important)

Whenever a **significant decision** is needed, stop and ask the student before
going ahead. Significant means anything that changes the results, the
conclusions, the scope, or the effort, for example:

- features, model choice, metrics, data splits, thresholds or settings;
- how data is cleaned, joined or filtered;
- adding or dropping a layer, an analysis or an optional extra;
- tools, libraries, hosting or anything published.

**One decision at a time.** Raise a single decision, wait for the student's
answer, record it, and only then raise the next one. Several decisions in one
message are hard to discuss and follow up. If more decisions are coming, say
so in one line (e.g. "two more after this: Elo settings, promoted-team
fallback") without presenting them.

Present each decision like this:

1. **The decision:** one or two sentences in simple language. Explain any
   technical term the first time it appears, but keep the term.
2. **Why it matters:** what it changes in the results or the work.
3. **Options:** two to four options. For each one:
   - what it is, in one line;
   - **advantages;**
   - **disadvantages.**
4. **Recommendation:** which option the agent would pick and why, in one or
   two sentences. The student decides.

Keep it concise, but include the details needed to decide (numbers, examples,
what checks showed). Small mechanical choices (variable names, file layout
inside a module, formatting) do not need this; just state them in the summary.

After the student decides, record the decision in `LOG.md`.

## Decision log

`LOG.md` records every project decision. **Whenever a decision is made or
changed**, append a numbered entry under the current date with:

- the decision;
- why it was made;
- the options considered;
- who decided (*Student*, or *Agent → Student*);
- **Pushback**, if the student questioned, corrected, or redirected the agent.

Never rewrite past entries. If a decision is reversed, add a new entry that
references the old one.

## Rules that protect the results

- **No leakage.** Every feature for a match uses only matches played **before**
  that match. Columns from the match itself (`HS`, `HST`, `HC`, `HY`, the match's
  own xG, PPDA) are never used directly, only as averages over earlier matches.
- **Split by time, never at random.** Walk-forward validation on 2021-22,
  2022-23 and 2023-24 for all feature and tuning decisions. The test seasons
  (2024-25, 2025-26) are opened **once**, at the end, after the student approves.
- **Bookmaker odds are a benchmark, not a feature.**
- **"Too good to be true" rule.** If any model clearly beats the bookmakers'
  closing odds, assume leakage or a bug first. Stop, report it, and check
  before celebrating.
- **Same metric for tuning and reporting:** log loss.
- **Live predictions** are saved before kickoff in an append-only log and never
  edited afterwards.

## Code and data

- **Python** for all data work, modelling and evaluation. The webpage may use
  HTML/CSS (and minimal JavaScript only if needed), but every number, figure
  and table on it must come from Python.
- **Never modify files in `data/raw/`.** Write all derived data to `outputs/`
  or `data/live/`.
- **No hand-typed numbers** on the webpage. Python fills the templates; the
  build stops if a value is missing.
- **Reproducible:** one command (`python src/run_all.py`) regenerates every
  output used in the main report. Pin dependencies in `requirements.txt`. Use
  fixed random seeds.
- **League-agnostic code.** The league is a setting (e.g. `LEAGUE = "E0"`),
  not built into the code. No hard-coded team counts, match counts or
  matchweek numbers (20 / 380 / 38): compute them from the data.
  Elo and rolling features are calculated per league. Team-name mappings
  are stored per league. The project runs on the Premier League only,
  but other leagues can be added later without rewriting the code.
- Build file paths with `pathlib` relative to the repo root, never absolute
  user paths (Windows machine).
- **No API keys or secrets** in the repository. None are needed for the
  planned data sources.
- Credit and link every data source (football-data.co.uk, Understat, the
  Fantasy Premier League API) in the README and on the webpage.

## Testing

- Tests use **pytest**. Run `python -m pytest` before asking the student to
  approve a layer.
- Follow `PLAN.md` §9. Each module's tests should include, where relevant:
  - a unit test with a known answer;
  - at least one independent recomputation from the raw data (not the `src/` code);
  - error-handling and edge-case checks;
  - one value hand-checked by the student, recorded with the date.
- The **no look-ahead test** and a **planted-bug check** (a deliberate leak that
  the tests must catch) are required.
- Before publishing, do a **clean rebuild** in a fresh virtual environment from
  `requirements.txt` only.

## Docstrings

Document all Python code with the `python-docstrings` skill from HW3. Install it
by copying `../../HW3/northwind-project/.claude/skills/python-docstrings/SKILL.md`
to `.claude/skills/python-docstrings/SKILL.md` (ask first). Run it on each module
after its tests pass and the student approves the output, then once more over
`src/` and `tests/` at the end. Don't write docstrings while code is still being
built; the skill writes them. Docstring passes change only docstrings, never code.

## Working conventions

- After each step, give a brief summary: what was done, key numbers, checks
  run, and open choices for the student.
- Before building charts or models, show a short summary of the data (shapes,
  date ranges, missing values).
- Don't commit or push without being asked. Don't commit large generated
  files that aren't needed.
- When the conversation gets long, keep `PLAN.md` and `LOG.md` up to date so
  work can continue after the session is summarized.
