"""Dialogue state for the Crop Planting Calendar Assistant.

Owner: Member 1 (Pranav).

The state is the bot's "memory" between turns: the slots collected so far
(crop, region, start/end date), what we are waiting for, the last suggestions
and the conversation history. It can be saved as JSON and loaded again.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

from src.calendar_engine import Suggestion

#: The order in which the bot asks for missing information.
SLOT_ORDER: list[str] = ["crop", "region", "dates"]

#: Internal state fields that hold the user's slot values.
SLOT_FIELDS: tuple[str, ...] = ("crop", "region", "start_date", "end_date")

_SUGGESTION_DATE_FIELDS = (
    "recommended_start",
    "recommended_end",
    "est_harvest_start",
    "est_harvest_end",
)


def _to_iso(value: date | None) -> str | None:
    """Date -> ISO string (or None)."""
    return value.isoformat() if value is not None else None


def _from_iso(value: str | None) -> date | None:
    """ISO string -> date (or None)."""
    return date.fromisoformat(value) if value else None


def _suggestion_to_dict(suggestion: Suggestion) -> dict[str, Any]:
    """Make a Suggestion JSON-friendly by turning its dates into ISO strings."""
    data = asdict(suggestion)
    for key in _SUGGESTION_DATE_FIELDS:
        data[key] = data[key].isoformat()
    return data


def _suggestion_from_dict(data: dict[str, Any]) -> Suggestion:
    """Rebuild a Suggestion from :func:`_suggestion_to_dict` output."""
    values = dict(data)
    for key in _SUGGESTION_DATE_FIELDS:
        values[key] = date.fromisoformat(values[key])
    return Suggestion(**values)


@dataclass
class DialogueState:
    """Everything the bot remembers about one conversation."""

    crop: str | None = None
    region: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    pending_slot: str | None = None
    pending_confirmation: dict[str, str] | None = None
    last_suggestions: list[Suggestion] = field(default_factory=list)
    turn_count: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def missing_slots(self) -> list[str]:
        """Slots still needed, in :data:`SLOT_ORDER` order."""
        missing: list[str] = []
        if self.crop is None:
            missing.append("crop")
        if self.region is None:
            missing.append("region")
        if self.start_date is None or self.end_date is None:
            missing.append("dates")
        return missing

    def is_complete(self) -> bool:
        """True when crop, region and both dates are known."""
        return not self.missing_slots()

    def update(self, slot_values: dict[str, Any], is_correction: bool) -> list[tuple[str, Any, Any]]:
        """Store new slot values and return the real changes as ``(slot, old, new)``.

        ``None`` values are ignored, so a message never erases a slot by accident.
        A new start date without an end date normally starts a fresh range, so
        the old end date is dropped. For a correction ("actually start from
        20 June") the existing end date is kept.
        """
        values = {k: v for k, v in slot_values.items() if k in SLOT_FIELDS and v is not None}
        new_start_only = "start_date" in values and "end_date" not in values
        if new_start_only and not is_correction and values["start_date"] != self.start_date:
            values["end_date"] = None

        changes: list[tuple[str, Any, Any]] = []
        for slot, new in values.items():
            old = getattr(self, slot)
            if old != new:
                setattr(self, slot, new)
                changes.append((slot, old, new))
        return changes

    def clear_results(self) -> None:
        """Forget old suggestions (called whenever the inputs change)."""
        self.last_suggestions = []

    def reset(self) -> None:
        """Start a brand-new conversation (history and turn count are cleared too)."""
        fresh = DialogueState()
        for name in fresh.__dataclass_fields__:
            setattr(self, name, getattr(fresh, name))

    def slots(self) -> dict[str, str | None]:
        """Just the slot values, JSON-friendly (used for logging)."""
        return {
            "crop": self.crop,
            "region": self.region,
            "start_date": _to_iso(self.start_date),
            "end_date": _to_iso(self.end_date),
        }

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable snapshot of the whole state (dates as ISO strings)."""
        return {
            **self.slots(),
            "pending_slot": self.pending_slot,
            "pending_confirmation": self.pending_confirmation,
            "last_suggestions": [_suggestion_to_dict(s) for s in self.last_suggestions],
            "turn_count": self.turn_count,
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DialogueState:
        """Rebuild a state saved with :meth:`to_dict`."""
        return cls(
            crop=data.get("crop"),
            region=data.get("region"),
            start_date=_from_iso(data.get("start_date")),
            end_date=_from_iso(data.get("end_date")),
            pending_slot=data.get("pending_slot"),
            pending_confirmation=data.get("pending_confirmation"),
            last_suggestions=[_suggestion_from_dict(s) for s in data.get("last_suggestions", [])],
            turn_count=data.get("turn_count", 0),
            history=list(data.get("history", [])),
        )
