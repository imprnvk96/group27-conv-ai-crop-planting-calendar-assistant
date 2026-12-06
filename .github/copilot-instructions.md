# Copilot Instructions – Crop Planting Calendar Assistant

Course: Conversational AI S1-26_AIMLCZG521 · Group 27 · Assignment 1 / Phase I (10 marks)

## Project goal

A task-oriented conversational assistant that collects **crop**, **region** and
**available planting dates** from the user, then uses a **SAMPLE (synthetic)**
planting calendar (`data/planting_calendar.csv`) to suggest planting windows.
The data is illustrative only and is **not agronomic advice**.

## Rubric-critical behaviours

- Carry context across turns (dialogue state persists between messages).
- Ask for missing information (slot filling: crop, region, dates).
- Apply user corrections (e.g. "actually, make it Punjab").
- Handle invalid / edge input gracefully (unknown crop, bad dates, no data).
- Give an actionable outcome (recommended window, quality, harvest estimate, alternatives).
- At least **5 working use cases**.
- At least **7 verifiable tests**, including **2+ negative/edge** tests.
- Runnable from the README; reproducible (pinned dependencies, deterministic logic).

## Constraints

- Phase I is **rule-based — NO LLM**. (`LLM_ENABLED=false` placeholder reserved for Phase II.)
- Minimal dependencies: **streamlit** and **pytest** only; everything else is
  Python 3.10+ standard library.
- Code must be clean, fully typed, documented with docstrings, and written as
  original, explainable code — each team member must explain their module in a video.
- Engine functions are pure and deterministic (no `date.today()` inside the engine;
  pass dates in).

## Module ownership (keep files cleanly separated; each member commits their own files)

| Member | Files |
|--------|-------|
| Member 1 (Pranav, lead) | project scaffold, `README.md`, `src/state.py`, `src/dialogue_manager.py`, `tests/test_dialogue.py` |
| Member 2 | `src/nlu.py`, `tests/test_nlu.py` |
| Member 3 | `src/calendar_engine.py`, `data/planting_calendar.csv`, `tests/test_calendar.py` |
| Member 4 | `app.py`, `cli.py`, `src/responses.py`, `scripts/*`, `tests/test_scenarios.py` |

Do not mix responsibilities across these files.

## Calendar data (`data/planting_calendar.csv`)

- Columns: `crop,region,season,window_start,window_end,optimal_start,optimal_end,days_to_harvest,notes`
- Dates are `MM-DD` (year-agnostic); the optimal window lies inside the acceptable window.
  A window whose end is earlier than its start wraps into the next year (e.g. `10-25` → `01-10`).
- Crops: rice, wheat, maize, cotton, soybean, groundnut, tomato, onion.
- Regions: Maharashtra, Punjab, Karnataka, Uttar Pradesh, West Bengal.
- Seasons: Kharif, Rabi, Zaid.
- Not every crop–region combination exists (needed for "not available in this region" cases).

## Calendar engine API (`src/calendar_engine.py`)

- Exceptions: `CalendarDataError`, `UnknownCropError`, `UnknownRegionError`,
  `NoCalendarDataError`, `InvalidDateRangeError`.
- `CalendarEntry` (frozen dataclass), `PlantingCalendar.load(path)`, `.crops()`,
  `.regions()`, `.entries_for(crop, region)`, `.crops_in_region(region)`.
- `resolve_window(start_mmdd, end_mmdd, year) -> (date, date)`.
- `Suggestion` dataclass; `suggest_windows(...)` and `nearest_alternatives(...)`.

## Running

```bash
pip install -r requirements.txt
pytest -v
```
