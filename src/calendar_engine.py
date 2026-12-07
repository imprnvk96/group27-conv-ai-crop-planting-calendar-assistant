"""Planting calendar engine: loads the sample calendar and suggests planting windows.

Owner: Member 3.

The calendar stores year-agnostic ``MM-DD`` dates. A window whose end is
earlier than its start (e.g. ``10-25`` -> ``01-10``) wraps into the next year.
All functions are pure and deterministic: callers pass in the dates, the engine
never looks at the system clock.

The data in ``data/planting_calendar.csv`` is SYNTHETIC and for illustration
only; it is not agronomic advice.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Literal, TypedDict

DEFAULT_CALENDAR_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "planting_calendar.csv"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "crop",
    "region",
    "season",
    "window_start",
    "window_end",
    "optimal_start",
    "optimal_end",
    "days_to_harvest",
    "notes",
)
VALID_SEASONS: frozenset[str] = frozenset({"Kharif", "Rabi", "Zaid"})

# A non-leap reference year is used to validate MM-DD strings, so "02-29" is
# rejected: it would not exist in most calendar years.
_REFERENCE_YEAR = 2001
_DAYS_IN_YEAR = 365

Quality = Literal["optimal", "acceptable"]


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
class CalendarError(Exception):
    """Base class for all calendar engine errors."""


class CalendarDataError(CalendarError):
    """The calendar CSV file is missing, malformed or contains invalid values."""


class UnknownCropError(CalendarError):
    """The requested crop does not appear anywhere in the calendar."""

    def __init__(self, crop: str, known_crops: list[str]) -> None:
        self.crop = crop
        self.known_crops = known_crops
        super().__init__(f"Unknown crop '{crop}'. Known crops: {', '.join(known_crops)}")


class UnknownRegionError(CalendarError):
    """The requested region does not appear anywhere in the calendar."""

    def __init__(self, region: str, known_regions: list[str]) -> None:
        self.region = region
        self.known_regions = known_regions
        super().__init__(f"Unknown region '{region}'. Known regions: {', '.join(known_regions)}")


class NoCalendarDataError(CalendarError):
    """Crop and region are both known, but there is no row for the combination."""

    def __init__(self, crop: str, region: str, crops_in_region: list[str]) -> None:
        self.crop = crop
        self.region = region
        self.crops_in_region = crops_in_region
        super().__init__(
            f"No calendar data for '{crop}' in '{region}'. "
            f"Crops available there: {', '.join(crops_in_region)}"
        )


class InvalidDateRangeError(CalendarError, ValueError):
    """The user's start date is after the end date."""


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CalendarEntry:
    """One row of the planting calendar (dates kept as ``MM-DD`` strings)."""

    crop: str
    region: str
    season: str
    window_start: str
    window_end: str
    optimal_start: str
    optimal_end: str
    days_to_harvest: int
    notes: str


@dataclass(frozen=True)
class Suggestion:
    """A concrete, dated planting recommendation derived from a calendar entry."""

    crop: str
    region: str
    season: str
    recommended_start: date
    recommended_end: date
    quality: Quality
    overlap_days: int
    est_harvest_start: date
    est_harvest_end: date
    notes: str


class NextWindow(TypedDict):
    """The next upcoming optimal window after the user's dates."""

    season: str
    start: date
    end: date
    days_from_user_end: int


class Alternatives(TypedDict):
    """Result of :func:`nearest_alternatives`."""

    next_window: NextWindow | None
    other_crops: list[Suggestion]


# --------------------------------------------------------------------------- #
# Date helpers
# --------------------------------------------------------------------------- #
def _parse_mmdd(value: str) -> tuple[int, int]:
    """Parse an ``MM-DD`` string into ``(month, day)``.

    Raises:
        ValueError: if the string is not a valid month-day (``02-29`` is rejected).
    """
    parts = value.strip().split("-")
    if len(parts) != 2 or not all(p.isdigit() and len(p) == 2 for p in parts):
        raise ValueError(f"'{value}' is not in MM-DD format")
    month, day = int(parts[0]), int(parts[1])
    date(_REFERENCE_YEAR, month, day)  # raises ValueError for impossible dates
    return month, day


def _day_of_year(mmdd: str) -> int:
    """Return the 1-based day of year of ``mmdd`` in a non-leap year."""
    month, day = _parse_mmdd(mmdd)
    return date(_REFERENCE_YEAR, month, day).timetuple().tm_yday


def _offset_from(start_mmdd: str, mmdd: str) -> int:
    """Days from ``start_mmdd`` forward to ``mmdd``, wrapping across New Year."""
    return (_day_of_year(mmdd) - _day_of_year(start_mmdd)) % _DAYS_IN_YEAR


def _on_or_after(mmdd: str, earliest: date) -> date:
    """Return the first date with month-day ``mmdd`` that is on or after ``earliest``."""
    month, day = _parse_mmdd(mmdd)
    candidate = date(earliest.year, month, day)
    return candidate if candidate >= earliest else date(earliest.year + 1, month, day)


def resolve_window(start_mmdd: str, end_mmdd: str, year: int) -> tuple[date, date]:
    """Turn a year-agnostic ``MM-DD`` window into concrete dates.

    The window starts in ``year``. If ``end_mmdd`` falls before ``start_mmdd``
    the window wraps and ends in ``year + 1``.

    Example:
        >>> resolve_window("10-25", "01-10", 2026)
        (datetime.date(2026, 10, 25), datetime.date(2027, 1, 10))
    """
    s_month, s_day = _parse_mmdd(start_mmdd)
    start = date(year, s_month, s_day)
    return start, _on_or_after(end_mmdd, start)


def _intersect(a_start: date, a_end: date, b_start: date, b_end: date) -> tuple[date, date] | None:
    """Return the inclusive intersection of two date ranges, or ``None``."""
    start, end = max(a_start, b_start), min(a_end, b_end)
    return (start, end) if start <= end else None


def _span_days(start: date, end: date) -> int:
    """Inclusive number of days in ``[start, end]``."""
    return (end - start).days + 1


# --------------------------------------------------------------------------- #
# Calendar
# --------------------------------------------------------------------------- #
def _key(text: str) -> str:
    """Normalise a crop/region name for case-insensitive lookup."""
    return " ".join(text.split()).casefold()


def _validate_row(row: dict[str, str], line: int) -> CalendarEntry:
    """Validate one CSV row and convert it to a :class:`CalendarEntry`.

    Raises:
        CalendarDataError: with the CSV line number if any value is invalid.
    """
    values = {col: (row.get(col) or "").strip() for col in REQUIRED_COLUMNS}

    for col in ("crop", "region", "season"):
        if not values[col]:
            raise CalendarDataError(f"Row {line}: column '{col}' is empty")
    if values["season"] not in VALID_SEASONS:
        raise CalendarDataError(
            f"Row {line}: season '{values['season']}' must be one of {sorted(VALID_SEASONS)}"
        )

    for col in ("window_start", "window_end", "optimal_start", "optimal_end"):
        try:
            _parse_mmdd(values[col])
        except ValueError as exc:
            raise CalendarDataError(f"Row {line}: invalid date in '{col}': {exc}") from exc

    # Measure every date as an offset from the window start so wrapping windows
    # (e.g. Oct -> Jan) are compared correctly.
    ws = values["window_start"]
    opt_start = _offset_from(ws, values["optimal_start"])
    opt_end = _offset_from(ws, values["optimal_end"])
    win_end = _offset_from(ws, values["window_end"])
    if not opt_start <= opt_end <= win_end:
        raise CalendarDataError(
            f"Row {line}: optimal window {values['optimal_start']}..{values['optimal_end']} "
            f"is not inside acceptable window {ws}..{values['window_end']}"
        )

    try:
        days = int(values["days_to_harvest"])
    except ValueError as exc:
        raise CalendarDataError(
            f"Row {line}: days_to_harvest '{values['days_to_harvest']}' is not an integer"
        ) from exc
    if days <= 0:
        raise CalendarDataError(f"Row {line}: days_to_harvest must be positive, got {days}")

    return CalendarEntry(
        crop=values["crop"],
        region=values["region"],
        season=values["season"],
        window_start=values["window_start"],
        window_end=values["window_end"],
        optimal_start=values["optimal_start"],
        optimal_end=values["optimal_end"],
        days_to_harvest=days,
        notes=values["notes"],
    )


class PlantingCalendar:
    """In-memory, validated planting calendar with case-insensitive lookups."""

    def __init__(self, entries: list[CalendarEntry]) -> None:
        """Build the calendar from already-validated entries."""
        self._entries: tuple[CalendarEntry, ...] = tuple(entries)
        self._crop_names: dict[str, str] = {_key(e.crop): e.crop for e in entries}
        self._region_names: dict[str, str] = {_key(e.region): e.region for e in entries}

    @classmethod
    def load(cls, csv_path: str | Path = DEFAULT_CALENDAR_PATH) -> PlantingCalendar:
        """Load and validate a calendar CSV file.

        Raises:
            CalendarDataError: if the file is missing, has missing columns,
                contains an invalid row (reported with its line number),
                duplicates a crop/region/season, or has no data rows.
        """
        path = Path(csv_path)
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
                if missing:
                    raise CalendarDataError(f"{path.name}: missing columns {missing}")

                entries: list[CalendarEntry] = []
                seen: set[tuple[str, str, str]] = set()
                for row in reader:
                    entry = _validate_row(row, reader.line_num)
                    ident = (_key(entry.crop), _key(entry.region), entry.season)
                    if ident in seen:
                        raise CalendarDataError(
                            f"Row {reader.line_num}: duplicate entry for "
                            f"{entry.crop}/{entry.region}/{entry.season}"
                        )
                    seen.add(ident)
                    entries.append(entry)
        except OSError as exc:
            raise CalendarDataError(f"Cannot read calendar file '{path}': {exc}") from exc

        if not entries:
            raise CalendarDataError(f"{path.name}: no calendar rows found")
        return cls(entries)

    @property
    def entries(self) -> tuple[CalendarEntry, ...]:
        """All calendar entries in file order."""
        return self._entries

    def crops(self) -> list[str]:
        """Sorted list of all crop names."""
        return sorted(self._crop_names.values())

    def regions(self) -> list[str]:
        """Sorted list of all region names."""
        return sorted(self._region_names.values())

    def _canonical_crop(self, crop: str) -> str:
        """Return the stored spelling of ``crop`` or raise :class:`UnknownCropError`."""
        try:
            return self._crop_names[_key(crop)]
        except KeyError:
            raise UnknownCropError(crop, self.crops()) from None

    def _canonical_region(self, region: str) -> str:
        """Return the stored spelling of ``region`` or raise :class:`UnknownRegionError`."""
        try:
            return self._region_names[_key(region)]
        except KeyError:
            raise UnknownRegionError(region, self.regions()) from None

    def crops_in_region(self, region: str) -> list[str]:
        """Sorted crops that have at least one entry in ``region``.

        Raises:
            UnknownRegionError: if the region is not in the calendar.
        """
        name = self._canonical_region(region)
        return sorted({e.crop for e in self._entries if e.region == name})

    def entries_for(self, crop: str, region: str) -> list[CalendarEntry]:
        """All entries (one per season) for a crop in a region, case-insensitive.

        Raises:
            UnknownCropError: if the crop is not in the calendar at all.
            UnknownRegionError: if the region is not in the calendar at all.
            NoCalendarDataError: if both exist but not together.
        """
        crop_name = self._canonical_crop(crop)
        region_name = self._canonical_region(region)
        found = [e for e in self._entries if e.crop == crop_name and e.region == region_name]
        if not found:
            raise NoCalendarDataError(crop_name, region_name, self.crops_in_region(region_name))
        return found


# --------------------------------------------------------------------------- #
# Suggestions
# --------------------------------------------------------------------------- #
def _resolved_windows(
    entry: CalendarEntry, year: int
) -> tuple[tuple[date, date], tuple[date, date]]:
    """Resolve the acceptable and optimal windows of ``entry`` starting in ``year``.

    The optimal window is anchored inside the acceptable window, so for a
    wrapping window its dates may fall in ``year + 1``.
    """
    win_start, win_end = resolve_window(entry.window_start, entry.window_end, year)
    opt_start = _on_or_after(entry.optimal_start, win_start)
    opt_end = _on_or_after(entry.optimal_end, opt_start)
    return (win_start, win_end), (opt_start, opt_end)


def _make_suggestion(entry: CalendarEntry, start: date, end: date, quality: Quality) -> Suggestion:
    """Build a :class:`Suggestion` with harvest estimates for a date range."""
    grow = timedelta(days=entry.days_to_harvest)
    return Suggestion(
        crop=entry.crop,
        region=entry.region,
        season=entry.season,
        recommended_start=start,
        recommended_end=end,
        quality=quality,
        overlap_days=_span_days(start, end),
        est_harvest_start=start + grow,
        est_harvest_end=end + grow,
        notes=entry.notes,
    )


def _check_range(user_start: date, user_end: date) -> None:
    """Raise :class:`InvalidDateRangeError` if the user's range is reversed."""
    if user_start > user_end:
        raise InvalidDateRangeError(
            f"Start date {user_start.isoformat()} is after end date {user_end.isoformat()}"
        )


def _sort_key(s: Suggestion) -> tuple[int, int, date]:
    """Optimal first, then longest overlap, then earliest start."""
    return (0 if s.quality == "optimal" else 1, -s.overlap_days, s.recommended_start)


def suggest_windows(
    calendar: PlantingCalendar,
    crop: str,
    region: str,
    user_start: date,
    user_end: date,
) -> list[Suggestion]:
    """Suggest planting windows that overlap the user's available dates.

    For every season of the crop in the region, the window is resolved for each
    year from ``user_start.year - 1`` to ``user_end.year`` (so windows that
    wrap across New Year are found). The overlap with the optimal window gives
    an ``"optimal"`` suggestion; the longest overlap with the acceptable-only
    part (before or after the optimal window) gives an ``"acceptable"`` one.

    Returns:
        Suggestions sorted optimal-first, then by overlap length (descending),
        then by start date. Empty if the dates match no window.

    Raises:
        UnknownCropError, UnknownRegionError, NoCalendarDataError: from
            :meth:`PlantingCalendar.entries_for`.
        InvalidDateRangeError: if ``user_start`` is after ``user_end``.
    """
    _check_range(user_start, user_end)
    entries = calendar.entries_for(crop, region)

    results: set[Suggestion] = set()
    for entry in entries:
        for year in range(user_start.year - 1, user_end.year + 1):
            (win_start, win_end), (opt_start, opt_end) = _resolved_windows(entry, year)

            optimal = _intersect(user_start, user_end, opt_start, opt_end)
            if optimal:
                results.add(_make_suggestion(entry, *optimal, "optimal"))

            segments = [
                _intersect(user_start, user_end, win_start, opt_start - timedelta(days=1)),
                _intersect(user_start, user_end, opt_end + timedelta(days=1), win_end),
            ]
            acceptable = [seg for seg in segments if seg]
            if acceptable:
                longest = max(acceptable, key=lambda seg: _span_days(*seg))
                results.add(_make_suggestion(entry, *longest, "acceptable"))

    return sorted(results, key=_sort_key)


def nearest_alternatives(
    calendar: PlantingCalendar,
    crop: str,
    region: str,
    user_start: date,
    user_end: date,
) -> Alternatives:
    """Find alternatives when the user's dates are a poor or no match.

    Returns:
        A dict with:
        - ``"next_window"``: the earliest optimal window for this crop/region
          that starts after ``user_end`` (season, start, end,
          days_from_user_end), or ``None``.
        - ``"other_crops"``: up to 3 best suggestions for *other* crops in the
          same region whose windows overlap the user's dates.

    Raises:
        UnknownCropError, UnknownRegionError, NoCalendarDataError,
        InvalidDateRangeError: as for :func:`suggest_windows`.
    """
    _check_range(user_start, user_end)
    entries = calendar.entries_for(crop, region)

    next_window: NextWindow | None = None
    for entry in entries:
        for year in range(user_end.year - 1, user_end.year + 2):
            _, (opt_start, opt_end) = _resolved_windows(entry, year)
            if opt_start > user_end and (next_window is None or opt_start < next_window["start"]):
                next_window = {
                    "season": entry.season,
                    "start": opt_start,
                    "end": opt_end,
                    "days_from_user_end": (opt_start - user_end).days,
                }

    crop_name = entries[0].crop
    best_others: list[Suggestion] = []
    for other in calendar.crops_in_region(region):
        if other == crop_name:
            continue
        suggestions = suggest_windows(calendar, other, region, user_start, user_end)
        if suggestions:
            best_others.append(suggestions[0])
    best_others.sort(key=lambda s: (*_sort_key(s), s.crop))

    return {"next_window": next_window, "other_crops": best_others[:3]}
