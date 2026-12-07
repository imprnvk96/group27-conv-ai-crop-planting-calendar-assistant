"""Natural language generation: templates that turn bot actions into text.

Owner: Member 4.

Every user-facing sentence lives here, one small function per action. The
dialogue manager decides *what* to say; this module decides *how* to say it.
Phase I is template-based (no LLM). Where two phrasings exist, the variant is
picked from ``state.turn_count`` so replies are varied but fully deterministic.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from src.calendar_engine import Alternatives, Suggestion
from src.state import DialogueState

#: How many seasons (numbered items) are listed in one reply.
MAX_SUGGESTIONS_SHOWN = 3

#: Appended to every suggestion / alternatives reply.
DISCLAIMER = "_Based on a sample calendar – please verify with your local agriculture office._"

DATE_EXAMPLE = "e.g. 15 June to 31 July"


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def fmt_date(value: date | None) -> str:
    """Human-friendly date, e.g. ``15 Jun 2027`` (``?`` when unknown)."""
    return f"{value.day} {value:%b %Y}" if value else "?"


def fmt_value(value: Any) -> str:
    """Format any slot value (dates nicely, everything else with ``str``)."""
    return fmt_date(value) if isinstance(value, date) else str(value)


def quality_label(quality: str) -> str:
    """``optimal`` -> ``Optimal``."""
    return quality.capitalize()


def _days(count: int) -> str:
    """``1 day`` / ``16 days``."""
    return f"{count} day" if count == 1 else f"{count} days"


def _join(items: list[str]) -> str:
    """Comma-separated list."""
    return ", ".join(items)


def _note(text: str) -> str:
    """Calendar note as a sentence (the CSV notes have no final full stop)."""
    return text.rstrip(". ") + "."


def _variant(state: DialogueState, options: tuple[str, str]) -> str:
    """Pick one of two phrasings deterministically from the turn number."""
    return options[state.turn_count % 2]


# --------------------------------------------------------------------------- #
# Greeting and slot questions
# --------------------------------------------------------------------------- #
def greet_text(next_question: str | None = None) -> str:
    """Greeting. With a question, introduce the bot; without one, all slots are filled."""
    if next_question is None:
        return "Hello again! Ask me 'when will I harvest?' or 'why?', or change any detail."
    return f"Hello! I suggest planting windows from a sample crop calendar. {next_question}"


def ask_slot_text(
    slot: str, state: DialogueState, available: list[str] | None = None, after_denial: bool = False
) -> str:
    """Ask for one missing slot, using what we already know as context.

    Args:
        slot: ``crop``, ``region``, ``dates``, ``start_date`` or ``end_date``.
        state: Current dialogue state (crop/region/dates and turn number).
        available: Options to list for ``crop`` / ``region`` (ignored for dates).
        after_denial: True when the user just said "no" to "Did you mean ...?".
    """
    crop, region = state.crop, state.region
    options = f" Options: {_join(available)}." if available else ""
    for_crop = f" {crop}" if crop else ""
    in_region = f" in {region}" if region else ""

    if slot == "crop":
        where = f" in {region}" if region else ""
        question = _variant(state, (
            f"Which crop would you like to plant{where}?",
            f"What would you like to grow{where}?",
        )) + options
    elif slot == "region":
        question = _variant(state, (
            f"Which region will you grow{for_crop or ' your crop'} in?",
            f"In which region are you planting{for_crop}?",
        )) + options
    elif slot == "end_date":
        question = _variant(state, (
            f"You can start on {fmt_date(state.start_date)}. Until when can you plant{for_crop}?",
            f"Starting {fmt_date(state.start_date)} – what is the last day you could plant{for_crop}?",
        ))
    elif slot == "start_date":
        question = _variant(state, (
            f"You can plant until {fmt_date(state.end_date)}. From when can you start?",
            f"Planting until {fmt_date(state.end_date)} – what is the earliest day you could start?",
        ))
    else:
        question = _variant(state, (
            f"When are you available to plant{for_crop}{in_region}? ({DATE_EXAMPLE})",
            f"Which dates could you plant{for_crop}{in_region}? ({DATE_EXAMPLE})",
        ))

    return f"Okay, my mistake. {question}" if after_denial else question


def confirm_text(slot: str, value: str) -> str:
    """Ask the user to confirm a fuzzy match ("Did you mean ...?")."""
    return f"Did you mean **{value}** ({slot})? Please answer yes or no."


# --------------------------------------------------------------------------- #
# Recommendations
# --------------------------------------------------------------------------- #
def group_by_season(suggestions: list[Suggestion]) -> list[list[Suggestion]]:
    """Group suggestions of the same crop/region/season, keeping the ranking order.

    The engine returns the optimal and acceptable segments of one season as
    separate suggestions; showing them together is purely a presentation choice.
    Within a group the optimal segment comes first.
    """
    groups: dict[tuple[str, str, str], list[Suggestion]] = {}
    for s in suggestions:
        groups.setdefault((s.crop, s.region, s.season), []).append(s)
    return [sorted(group, key=lambda s: s.quality != "optimal") for group in groups.values()]


def _segment_label(s: Suggestion, first: bool) -> str:
    """``Best (optimal)`` for the first segment of a season, ``Also acceptable`` after it."""
    if first:
        return f"Best ({s.quality})"
    return f"Also {s.quality}"


def _season_block(index: int, group: list[Suggestion]) -> str:
    """One season (its optimal and/or acceptable segments) as a numbered markdown block."""
    lines = [f"**{index}. {group[0].season} season**"]
    for position, s in enumerate(group):
        lines.append(
            f"- {_segment_label(s, position == 0)}: {fmt_date(s.recommended_start)} – "
            f"{fmt_date(s.recommended_end)} ({_days(s.overlap_days)})"
        )
    harvest_start = min(s.est_harvest_start for s in group)
    harvest_end = max(s.est_harvest_end for s in group)
    lines.append(f"- Estimated harvest: {fmt_date(harvest_start)} – {fmt_date(harvest_end)}")
    lines.append(f"- Note: {_note(group[0].notes)}")
    return "\n".join(lines)


def suggestions_text(suggestions: list[Suggestion], crop: str, region: str) -> str:
    """The recommended planting windows, one numbered item per season (best first)."""
    groups = group_by_season(suggestions)[:MAX_SUGGESTIONS_SHOWN]
    blocks = [_season_block(i, group) for i, group in enumerate(groups, 1)]
    return "\n\n".join([
        f"Here are the best planting windows for **{crop}** in **{region}**:",
        *blocks,
        "Ask 'why?' or 'when will I harvest?', or change any detail.",
        DISCLAIMER,
    ])


def alternatives_text(
    alternatives: Alternatives, crop: str, region: str, start: date, end: date
) -> str:
    """No window matches the dates: offer the next window and other crops."""
    parts = [
        f"Your dates ({fmt_date(start)} to {fmt_date(end)}) do not overlap any "
        f"**{crop}** window in **{region}** in the sample calendar."
    ]
    nxt = alternatives.get("next_window")
    if nxt:
        parts.append(
            f"- **Next optimal window:** {nxt['season']} season, {fmt_date(nxt['start'])} "
            f"to {fmt_date(nxt['end'])} ({_days(nxt['days_from_user_end'])} after your dates)."
        )
    others = alternatives.get("other_crops") or []
    if others:
        lines = [f"- **Other crops that fit your dates in {region}:**"]
        lines += [
            f"  - {s.crop} – {quality_label(s.quality)}, plant {fmt_date(s.recommended_start)} "
            f"to {fmt_date(s.recommended_end)}"
            for s in others
        ]
        parts.append("\n".join(lines))
    if not nxt and not others:
        parts.append("I found no other options for those dates. Try a different date range.")
    parts.append(DISCLAIMER)
    return "\n\n".join(parts)


def harvest_text(suggestions: list[Suggestion]) -> str:
    """Answer "when will I harvest?" for the best suggestion."""
    s = suggestions[0]
    return (
        f"If you plant {s.crop} in {s.region} between {fmt_date(s.recommended_start)} and "
        f"{fmt_date(s.recommended_end)}, expect to harvest around {fmt_date(s.est_harvest_start)} "
        f"to {fmt_date(s.est_harvest_end)}."
    )


def explain_text(suggestions: list[Suggestion]) -> str:
    """Answer "why?": the best window is where the user's dates meet the calendar window."""
    s = suggestions[0]
    planting = f"**{fmt_date(s.recommended_start)} to {fmt_date(s.recommended_end)}**"
    if s.quality == "optimal":
        reason = (
            f"I picked {planting} because that is where your available dates overlap the "
            f"**optimal** {s.season} window for {s.crop} in {s.region} in the sample calendar "
            f"({_days(s.overlap_days)})."
        )
    else:
        reason = (
            f"Your dates do not reach the optimal window for {s.crop} in {s.region}, but "
            f"{planting} overlaps the **acceptable** {s.season} window in the sample calendar "
            f"({_days(s.overlap_days)}), so it is the best fit."
        )
    return f"{reason} Optimal windows are ranked first, then longer overlaps. Note: {_note(s.notes)}"


def change_summary(changes: list[tuple[str, Any, Any]]) -> str:
    """Summarise corrections, e.g. ``Updated region: Punjab → Maharashtra.``"""
    parts = [f"{slot.replace('_', ' ')}: {fmt_value(old)} → {fmt_value(new)}" for slot, old, new in changes]
    return "Updated " + "; ".join(parts) + "."


# --------------------------------------------------------------------------- #
# Problems and clarifications
# --------------------------------------------------------------------------- #
_DATE_REASONS = {
    "invalid_date": "One of those dates does not exist (for example, 31 June).",
    "end_before_start": "The end date is before the start date.",
    "range_too_long": "That range is longer than a year.",
}


def _date_error_text(error: str, today: date) -> str:
    """Explain a specific date problem and re-ask the dates."""
    if error == "date_in_past":
        reason = f"Those dates are in the past (today is {fmt_date(today)})."
    else:
        reason = _DATE_REASONS.get(error, "I could not understand those dates.")
    return f"{reason} Please give your planting dates again, {DATE_EXAMPLE}."


def clarify_text(reason: str, data: dict[str, Any]) -> str:
    """Explain why we cannot continue yet and what the user can do.

    ``reason`` is one of: too_long, empty, unknown_crop, unknown_region,
    crop_not_in_region, region_without_crop, date_error, no_suggestion_yet.
    """
    if reason == "too_long":
        return f"That message is too long (max {data['limit']} characters). Please keep it short."
    if reason == "empty":
        return "I didn't catch that. Tell me a crop, a region or your planting dates."
    if reason == "unknown_crop":
        return (f"Sorry, '{data['crop']}' is not in the sample calendar. "
                f"Available crops: {_join(data['crops'])}.")
    if reason == "unknown_region":
        return (f"Sorry, '{data['region']}' is not in the sample calendar. "
                f"Available regions: {_join(data['regions'])}.")
    if reason == "crop_not_in_region":
        return (f"{data['crop'].capitalize()} is not in the sample calendar for {data['region']}; "
                f"crops available there: {_join(data['options'])}. Which crop would you like?")
    if reason == "region_without_crop":
        return (f"{data['crop'].capitalize()} is not in the sample calendar for {data['region']}; "
                f"it is available in: {_join(data['options'])}. Which region would you like?")
    if reason == "date_error":
        return _date_error_text(data["error"], data["today"])
    if reason == "no_suggestion_yet":
        return "There is no matching window for your dates yet. Try different dates."
    return "Could you rephrase that, please?"


def fallback_text(turn_count: int = 0) -> str:
    """Out-of-scope message; the slots collected so far are kept."""
    options = (
        "Sorry, I can only help with planting dates. Tell me a crop, a region and when you can "
        "plant, e.g. 'rice in Punjab from 15 June to 31 July'. Your details so far are kept.",
        "That's outside what I can do – I only suggest planting windows. Try something like "
        "'wheat in Punjab from 1 November to 30 November'. Your details so far are kept.",
    )
    return options[turn_count % 2]


def error_text() -> str:
    """Shown when something unexpected goes wrong inside the bot."""
    return "Sorry, something went wrong on my side. Please try rephrasing your message."


# --------------------------------------------------------------------------- #
# Information and conversation control
# --------------------------------------------------------------------------- #
def help_text(crops: list[str], regions: list[str]) -> str:
    """What the bot can do, with the available crops and regions."""
    return (
        "I suggest planting windows from a sample crop calendar. Tell me your crop, region and "
        "available dates. You can correct anything ('actually make it Punjab'), ask 'when will I "
        "harvest?' or 'why?', or say 'start over'.\n\n"
        f"- Crops: {_join(crops)}\n- Regions: {_join(regions)}"
    )


def list_text(kind: str, items: list[str]) -> str:
    """List the crops or regions in the calendar (``kind`` is ``crops`` or ``regions``)."""
    return f"{kind.capitalize()} in the sample calendar: {_join(items)}."


def reset_text() -> str:
    """Confirmation that the conversation was cleared."""
    return "Okay, let's start over. Which crop would you like to plant?"


def goodbye_text() -> str:
    """Closing message."""
    return "Goodbye, and happy planting!"
