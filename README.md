# Crop Planting Calendar Assistant

> Group 27 · Conversational AI (S1-26_AIMLCZG521) · Assignment 1 / Phase I · submission tag **`assignment-1`**

A task-oriented, rule-based conversational assistant that helps a farmer choose
when to plant. Over one or more turns it collects the **crop**, the **region**
and the **dates the user is available to plant**, then looks these up in a
**sample (synthetic) planting calendar** and replies with the best planting
window (optimal or acceptable), an estimated harvest period and a short note.
If the dates do not fit, it suggests the next window and other crops that do.
The assistant remembers context across turns, asks only for what is missing,
accepts corrections ("actually make it Maharashtra") and recovers from bad
input. Phase I uses no LLM: every decision is a traceable rule.

## Features 

| Rubric behaviour | What the assistant does | Where |
|------------------|-------------------------|-------|
| **Context carry-over** | Crop, region, dates and the last suggestions live in a `DialogueState` that persists between messages, so "when will I harvest?" or "why?" need no repetition. | `src/state.py`, `DialogueManager._answer_followup` |
| **Missing information** | Slot filling in a fixed order (crop → region → dates), including the missing half of a date range; questions reuse known context ("When are you available to plant maize in Karnataka?"). | `DialogueManager._ask_next`, `responses.ask_slot_text` |
| **Corrections** | "actually make it Punjab", "not rice but maize", "sorry, I meant 1 July…" update only that slot, recompute, and the reply states what changed (`Updated region: Punjab → Maharashtra`). | `nlu` correction cues, `DialogueManager._next_step` |
| **Error handling** | Unknown crop/region, crop not grown in a region, typos ("Did you mean wheat?"), impossible / past / reversed / too-long dates, empty, too-long or out-of-scope messages → a specific clarification; other slots are kept and the bot never crashes. | `DialogueManager._handle_info`, `responses.clarify_text` |
| **Actionable outcome** | Numbered season blocks with the best (optimal) and also-acceptable planting dates, estimated harvest, a note, and alternatives when nothing overlaps. | `calendar_engine.suggest_windows`, `nearest_alternatives` |

## Architecture

```mermaid
flowchart LR
    U([User]) --> UI["Streamlit app.py / CLI cli.py"]
    UI --> DM[DialogueManager]
    DM --> NLU["NLU (intent + slots)"]
    DM <--> ST[(DialogueState)]
    DM --> CE["CalendarEngine (CSV)"]
    DM --> R["Responses (templates)"]
    R --> UI
    DM --> L[(Logger: logs/session.jsonl)]
```

Each message runs through one pipeline: **NLU** extracts the intent, crop,
region and dates (keywords, synonyms, fuzzy matching, date patterns) → the
**DialogueManager** applies a prioritised if/elif policy, updates the
**DialogueState** and calls the pure, deterministic **CalendarEngine** → the
**Responses** module turns the chosen action into text → the turn is logged
as one JSON line (no raw user text).

## Project structure

```text
.
├── app.py                    # Streamlit chat UI (context sidebar, debug view, transcript download)
├── cli.py                    # Terminal chat (python cli.py [--debug])
├── data/planting_calendar.csv  # SAMPLE calendar: 8 crops × 5 regions × Kharif/Rabi/Zaid
├── src/
│   ├── calendar_engine.py    # Load/validate CSV, suggest windows, alternatives
│   ├── nlu.py                # Rule-based intents, entities, dates, corrections
│   ├── state.py              # DialogueState (slots, pending question, history)
│   ├── dialogue_manager.py   # Policy: decides the next action each turn
│   └── responses.py          # All user-facing text templates
├── scripts/
│   ├── scenarios.json        # 8 scripted conversations (5 use cases, 3 negative)
│   ├── run_scenarios.py      # Runs scenarios → docs/transcripts, docs/test_results.md
│   ├── nlu_eval.json         # 20 labelled utterances for slot accuracy
│   └── evaluate.py           # Metrics → docs/evaluation.md
├── tests/                    # pytest: calendar, NLU, dialogue, scenarios
├── docs/                     # Generated transcripts, test results and evaluation
├── logs/                     # Turn logs (JSONL, git-ignored)
├── requirements.txt          # Pinned: streamlit, pytest
└── pytest.ini
```

## Setup

Requires **Python 3.10+**.

```bash
python -m venv .venv
```

Activate the environment:

| OS | Command |
|----|---------|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (cmd) | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py      # web chat UI (opens http://localhost:8501)
python cli.py             # terminal chat
python cli.py --debug     # terminal chat + NLU result for every turn
```

## Tests

```bash
pytest -v
```

28 tests: calendar engine (8), NLU (10), dialogue manager (9) and one
parametrised end-to-end test over the 8 scenarios. Several tests are
parametrised, so pytest reports more collected cases. Negative/edge cases
include unknown crop/region, invalid CSV rows, impossible/past/reversed dates,
typos, empty and out-of-scope input.

## Scenarios and evaluation

```bash
python scripts/run_scenarios.py   # prints "8/8 scenarios passed"; writes docs/test_results.md + docs/transcripts/
python scripts/evaluate.py        # writes docs/evaluation.md and prints the metrics table
```

"Today" is fixed to **6 Dec 2026** in both scripts so results are reproducible.
The evaluation reports task completion rate, slot extraction accuracy (per
slot and overall), average turns to first suggestion, correction success
rate, graceful handling of negative scenarios and per-turn latency
(mean ± std over 5 runs), all computed from real runs. See
[docs/evaluation.md](docs/evaluation.md) and [docs/test_results.md](docs/test_results.md).

## Example conversation

Real output (with today = 6 Dec 2026, so June dates resolve to 2027):

```text
You: I want to plant soybean
Bot: In which region are you planting soybean? Options: Karnataka, Maharashtra, Punjab, Uttar Pradesh, West Bengal.
You: Maharashtra, from 15 June to 15 July
Bot: Here are the best planting windows for soybean in Maharashtra:
     1. Kharif season
     - Best (optimal): 20 Jun 2027 – 5 Jul 2027 (16 days)
     - Also acceptable: 6 Jul 2027 – 15 Jul 2027 (10 days)
     - Estimated harvest: 28 Sep 2027 – 23 Oct 2027
     - Note: Sow only after 100 mm of rainfall.
You: actually make it Karnataka
Bot: Updated region: Maharashtra → Karnataka. Here are the best planting windows for soybean in Karnataka: ...
You: when will I harvest?
Bot: If you plant soybean in Karnataka between 20 Jun 2027 and 5 Jul 2027, expect to harvest around 23 Sep 2027 to 8 Oct 2027.
```

## Sample data disclaimer

`data/planting_calendar.csv` is **synthetic, illustrative data** created for
this assignment. It is **not agronomic advice**. Always confirm planting
dates with your local agriculture office or extension service.

## Limitations

- **Rule-based NLU:** keyword patterns, synonyms and fuzzy matching only; unusual
  phrasings or complex sentences may be misread.
- **Fixed vocabulary:** only the 8 crops and 5 regions in the CSV are understood.
- **Synthetic data:** windows and harvest durations are illustrative and ignore
  weather, soil, variety and irrigation.
- English only; one conversation per session (state is not stored on disk).

## Phase II ideas

- **LLM fallback for NLU** when the rules are unsure (behind the existing `LLM_ENABLED=false` switch).
- **RAG over agronomy guides** so "why?" answers can cite real crop-management documents.
- **Weather data** (monsoon onset, rainfall forecasts) to adjust the suggested window.

## Team and module ownership

| Member | Name | Modules |
|--------|------|---------|
| Member 1 | Pranav Kale | Project scaffold, `README.md`, `src/state.py`, `src/dialogue_manager.py`, `tests/test_dialogue.py` |
| Member 2 | Avnish Naithani | `src/nlu.py`, `tests/test_nlu.py` |
| Member 3 | Akshay Saxena | `src/calendar_engine.py`, `data/planting_calendar.csv`, `tests/test_calendar.py` |
| Member 4 | Shubham Mittal | `app.py`, `cli.py`, `src/responses.py`, `scripts/*`, `tests/test_scenarios.py` |

## AI-assistance disclosure

GitHub Copilot was used to assist in generating code and tests. All
team members reviewed and tested the code, and each member can
explain the design and implementation of the modules they own.

## Submission

Submitted as the git tag **`assignment-1`**.
