"""Tests for the rule-based NLU (Member 2). "Today" is fixed to 6 Dec 2026."""

from __future__ import annotations

from datetime import date

import pytest

from src.calendar_engine import PlantingCalendar
from src.nlu import EntityMatch, NLUResult, parse, parse_date_range

TODAY = date(2026, 12, 6)
CALENDAR = PlantingCalendar.load()


def nlu(text: str) -> NLUResult:
    """Parse ``text`` with the real calendar vocabulary and the fixed today."""
    return parse(text, CALENDAR.crops(), CALENDAR.regions(), today=TODAY)


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("Hello there", "greet"),
        ("what can you do?", "help"),
        ("let's start over", "reset"),
        ("which crops do you support?", "list_crops"),
        ("what regions are available?", "list_regions"),
        ("when will I harvest?", "ask_harvest"),
        ("why?", "ask_explain"),
        ("yeah that's correct", "affirm"),
        ("nope", "deny"),
        ("tell me a joke", "out_of_scope"),
    ],
)
def test_intents(text: str, intent: str) -> None:
    """Keyword rules map typical phrasings to the right intent."""
    assert nlu(text).intent == intent


def test_full_sentence_extracts_all_slots() -> None:
    """One sentence yields crop, region and both dates with no errors."""
    result = nlu("I want to plant rice in Punjab from 15 June to 30 July")
    assert result.intent == "provide_info"
    assert result.crop is not None and result.crop.value == "rice"
    assert result.region is not None and result.region.value == "Punjab"
    assert (result.start_date, result.end_date) == (date(2027, 6, 15), date(2027, 7, 30))
    assert result.errors == []


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("I grow paddy", "crop", "rice"),
        ("planting corn this season", "crop", "maize"),
        ("I farm in UP", "region", "Uttar Pradesh"),
        ("near Bengaluru", "region", "Karnataka"),
    ],
)
def test_synonyms(text: str, kind: str, value: str) -> None:
    """Local names and abbreviations map to the canonical crop/region without fuzzy matching."""
    match = nlu(text).entities[kind]
    assert match is not None and match.value == value  # type: ignore[union-attr]
    assert not match.fuzzy  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("I want to grow wheet", "crop", "wheat"),
        ("I am in maharastra", "region", "Maharashtra"),
        ("rich soil", "crop", None),
        ("let me set up a plan", "region", None),
    ],
)
def test_typo_fuzzy_match_and_no_false_match(text: str, kind: str, value: str | None) -> None:
    """Typos become "did you mean" suggestions, while ordinary words are never matched."""
    result = nlu(text)
    match = result.entities[kind]
    if value is None:
        assert match is None and result.suggestions == {}
    else:
        assert match is not None and match.fuzzy  # type: ignore[union-attr]
        assert result.suggestions == {kind: value}


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("2027-06-10 to 2027-07-15", date(2027, 6, 10), date(2027, 7, 15)),
        ("10/06/2027 - 15/07/2027", date(2027, 6, 10), date(2027, 7, 15)),
        ("June 15 \u2013 July 30", date(2027, 6, 15), date(2027, 7, 30)),
        ("from 1st June till 20th July", date(2027, 6, 1), date(2027, 7, 20)),
        ("10 to 20 June", date(2027, 6, 10), date(2027, 6, 20)),
        ("next 10 days", date(2026, 12, 6), date(2026, 12, 15)),
        ("from 10 June", date(2027, 6, 10), None),
    ],
)
def test_date_formats(text: str, start: date, end: date | None) -> None:
    """ISO, numeric, written, ordinal, shared-month, relative and open-ended dates all parse."""
    assert parse_date_range(text, TODAY) == (start, end, [])


def test_year_inference_and_december_january_rollover() -> None:
    """Past months move to next year, the current month stays, and Dec→Jan ends next year."""
    assert parse_date_range("plant in June", TODAY)[:2] == (date(2027, 6, 1), date(2027, 6, 30))
    assert parse_date_range("20 December to 31 December", TODAY)[0] == date(2026, 12, 20)
    assert parse_date_range("20 Dec to 10 Jan", TODAY)[:2] == (date(2026, 12, 20), date(2027, 1, 10))


@pytest.mark.parametrize(
    ("text", "slot", "value"),
    [
        ("actually make it Maharashtra", "region", "Maharashtra"),
        ("not wheat but maize", "crop", "maize"),
        ("sorry, I meant 1 July to 20 July", "start_date", date(2027, 7, 1)),
    ],
)
def test_correction(text: str, slot: str, value: object) -> None:
    """Correction cues set the correction flag and keep the NEW value."""
    result = nlu(text)
    assert result.is_correction
    found = result.entities[slot]
    if isinstance(found, EntityMatch):
        found = found.value
    assert found == value


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("31 June to 20 July", "invalid_date"),
        ("15 July 2027 to 10 June 2027", "end_before_start"),
        ("1 Jan 2027 to 31 Mar 2028", "range_too_long"),
        ("1 June 2025 to 30 June 2025", "date_in_past"),
    ],
)
def test_date_errors(text: str, error: str) -> None:
    """Impossible, reversed, too long and past ranges are reported with a specific error code."""
    assert error in parse_date_range(text, TODAY)[2]


def test_unknown_crop() -> None:
    """A crop word outside the calendar is reported instead of being guessed."""
    result = nlu("I want to grow mango")
    assert result.crop is None
    assert "unknown_crop:mango" in result.errors


@pytest.mark.parametrize("text", ["", "   \t "])
def test_empty_input(text: str) -> None:
    """Blank input is classified as empty and carries no entities."""
    result = nlu(text)
    assert result.intent == "empty"
    assert all(value is None for value in result.entities.values())
