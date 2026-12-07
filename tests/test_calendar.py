"""Tests for the planting calendar engine (Member 3)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from src.calendar_engine import (
    REQUIRED_COLUMNS,
    CalendarDataError,
    InvalidDateRangeError,
    NoCalendarDataError,
    PlantingCalendar,
    UnknownCropError,
    UnknownRegionError,
    nearest_alternatives,
    resolve_window,
    suggest_windows,
)


@pytest.fixture(scope="module")
def calendar() -> PlantingCalendar:
    """The real sample calendar shipped with the project."""
    return PlantingCalendar.load()


def test_load_real_calendar(calendar: PlantingCalendar) -> None:
    """The sample CSV loads with all 8 crops and 5 regions, and lookups ignore case."""
    assert calendar.crops() == [
        "cotton", "groundnut", "maize", "onion", "rice", "soybean", "tomato", "wheat",
    ]
    assert calendar.regions() == ["Karnataka", "Maharashtra", "Punjab", "Uttar Pradesh", "West Bengal"]
    assert {e.season for e in calendar.entries_for("  MAIZE ", "karnataka")} == {"Kharif", "Rabi"}


def test_optimal_overlap(calendar: PlantingCalendar) -> None:
    """Dates inside the optimal window give one optimal suggestion, only for the matching season."""
    # maize/Karnataka has Kharif (optimal 06-15..07-10) and Rabi; only Kharif overlaps.
    result = suggest_windows(calendar, "maize", "Karnataka", date(2026, 6, 20), date(2026, 7, 5))
    assert len(result) == 1
    best = result[0]
    assert (best.quality, best.season, best.overlap_days) == ("optimal", "Kharif", 16)
    assert (best.recommended_start, best.recommended_end) == (date(2026, 6, 20), date(2026, 7, 5))


def test_acceptable_only_overlap(calendar: PlantingCalendar) -> None:
    """Dates after the optimal window but inside the acceptable one give an acceptable suggestion."""
    result = suggest_windows(calendar, "maize", "Karnataka", date(2026, 7, 15), date(2026, 7, 25))
    assert [(s.quality, s.overlap_days) for s in result] == [("acceptable", 11)]


def test_no_overlap_gives_next_window_and_other_crops(calendar: PlantingCalendar) -> None:
    """With no overlap the engine offers the next optimal window and other crops in the region."""
    start, end = date(2027, 6, 1), date(2027, 6, 30)
    assert suggest_windows(calendar, "wheat", "Maharashtra", start, end) == []

    alternatives = nearest_alternatives(calendar, "wheat", "Maharashtra", start, end)
    nxt = alternatives["next_window"]
    assert nxt is not None
    assert (nxt["season"], nxt["start"], nxt["end"]) == ("Rabi", date(2027, 11, 1), date(2027, 11, 25))
    others = alternatives["other_crops"]
    assert 1 <= len(others) <= 3
    assert all(s.crop != "wheat" and s.region == "Maharashtra" for s in others)


def test_year_wrap(calendar: PlantingCalendar) -> None:
    """Windows crossing New Year resolve into the next year and match December–January dates."""
    assert resolve_window("10-25", "01-10", 2026) == (date(2026, 10, 25), date(2027, 1, 10))
    # rice/West Bengal/Rabi: window 11-15..01-31, optimal 12-01..12-31.
    result = suggest_windows(calendar, "rice", "West Bengal", date(2026, 12, 20), date(2027, 1, 10))
    assert [(s.quality, s.overlap_days) for s in result] == [("optimal", 12), ("acceptable", 10)]


@pytest.mark.parametrize(
    ("crop", "region", "start", "end", "error"),
    [
        ("banana", "Punjab", date(2027, 6, 1), date(2027, 6, 30), UnknownCropError),
        ("rice", "Atlantis", date(2027, 6, 1), date(2027, 6, 30), UnknownRegionError),
        ("wheat", "Karnataka", date(2027, 11, 1), date(2027, 11, 10), NoCalendarDataError),
        ("rice", "Punjab", date(2027, 7, 1), date(2027, 6, 1), InvalidDateRangeError),
    ],
)
def test_invalid_requests_raise_specific_errors(
    calendar: PlantingCalendar, crop: str, region: str, start: date, end: date, error: type
) -> None:
    """Unknown crop, unknown region, missing combination and reversed dates each raise their own error."""
    with pytest.raises(error):
        suggest_windows(calendar, crop, region, start, end)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("maize,Karnataka,Kharif,13-40,07-31,06-15,07-10,100,x", "invalid date"),
        ("maize,Karnataka,Kharif,06-01,07-31,05-15,07-10,100,x", "not inside"),
        ("maize,Karnataka,Kharif,06-01,07-31,06-15,07-10,-5,x", "must be positive"),
    ],
)
def test_invalid_csv_row_raises_with_row_number(tmp_path: Path, row: str, message: str) -> None:
    """A bad CSV row is rejected with its line number and the reason."""
    path = tmp_path / "calendar.csv"
    path.write_text(f"{','.join(REQUIRED_COLUMNS)}\n{row}\n", encoding="utf-8")
    with pytest.raises(CalendarDataError, match=rf"Row 2: .*{message}"):
        PlantingCalendar.load(path)


def test_harvest_estimate_adds_days_to_harvest(calendar: PlantingCalendar) -> None:
    """Harvest dates are the planting dates plus the crop's days_to_harvest."""
    days = calendar.entries_for("maize", "Karnataka")[0].days_to_harvest
    for s in suggest_windows(calendar, "maize", "Karnataka", date(2026, 6, 1), date(2026, 7, 31)):
        assert s.est_harvest_start == s.recommended_start + timedelta(days=days)
        assert s.est_harvest_end == s.recommended_end + timedelta(days=days)
