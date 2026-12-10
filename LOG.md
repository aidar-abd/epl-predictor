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
