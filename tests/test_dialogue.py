"""Tests for the dialogue manager (multi-turn behaviour).

Owner: Member 1 (Pranav). "Today" is fixed so all dates are deterministic.
"""

from __future__ import annotations

from datetime import date

import pytest

from src import dialogue_manager as dm
from src import responses
from src.calendar_engine import PlantingCalendar
from src.dialogue_manager import BotTurn, DialogueManager
from src.state import DialogueState

TODAY = date(2026, 12, 6)


@pytest.fixture(scope="module")
def manager() -> DialogueManager:
    """One manager for all tests (it is stateless; each test uses a fresh DialogueState)."""
    return DialogueManager(PlantingCalendar.load(), today=TODAY, log_path=None)


def run(manager: DialogueManager, messages: list[str]) -> tuple[list[BotTurn], DialogueState]:
    """Send messages one by one in a fresh conversation; return all replies and the state."""
    state = DialogueState()
    turns = [manager.handle(message, state) for message in messages]
    return turns, state


def test_one_shot_request_suggests(manager: DialogueManager) -> None:
    """A complete request in one message goes straight to an optimal suggestion."""
    turns, state = run(manager, ["I want to plant rice in Punjab from 15 June to 31 July"])
    assert turns[-1].action == dm.SUGGEST
    best = turns[-1].suggestions[0]
    assert (best.quality, best.recommended_start, best.recommended_end) == (
        "optimal", date(2027, 6, 15), date(2027, 6, 30))
    assert state.is_complete()


def test_slot_filling_across_turns(manager: DialogueManager) -> None:
    """Missing slots are asked one at a time and remembered until the suggestion."""
    turns, state = run(manager, ["I want to plant rice", "Punjab", "15 June to 31 July"])
    assert [t.action for t in turns] == [dm.ASK_SLOT, dm.ASK_SLOT, dm.SUGGEST]
    assert "region" in turns[0].text.lower()
    assert (state.crop, state.region) == ("rice", "Punjab")
    assert (state.start_date, state.end_date) == (date(2027, 6, 15), date(2027, 7, 31))


def test_correction_recomputes_and_mentions_change(manager: DialogueManager) -> None:
    """A correction updates only that slot, recomputes, and tells the user what changed."""
    turns, state = run(manager, ["rice in Punjab from 15 June to 31 July",
                                 "actually make it Maharashtra"])
    assert turns[-1].action == dm.SUGGEST
    assert state.region == "Maharashtra"
    assert "Punjab → Maharashtra" in turns[-1].text
    assert turns[-1].suggestions[0].region == "Maharashtra"


def test_dates_without_overlap_give_alternatives(manager: DialogueManager) -> None:
    """Dates outside every window lead to alternatives with the next window."""
    turns, _ = run(manager, ["rice in Punjab from 1 January to 31 January"])
    assert turns[-1].action == dm.ALTERNATIVES
    assert "10 Jun 2027" in turns[-1].text  # next optimal rice window in Punjab


def test_harvest_followup_uses_context(manager: DialogueManager) -> None:
    """The harvest follow-up is answered from the stored suggestion without repeating details."""
    turns, _ = run(manager, ["rice in Punjab from 15 June to 31 July", "when will I harvest?"])
    best = turns[0].suggestions[0]
    assert turns[-1].action == dm.ANSWER_FOLLOWUP
    assert "rice" in turns[-1].text and "Punjab" in turns[-1].text
    assert responses.fmt_date(best.est_harvest_start) in turns[-1].text


def test_unknown_crop_clarifies_and_keeps_region(manager: DialogueManager) -> None:
    """An unknown crop is explained with the valid options while the region is kept."""
    turns, state = run(manager, ["I want to plant mango in Punjab"])
    assert turns[-1].action == dm.CLARIFY
    assert "mango" in turns[-1].text and "rice" in turns[-1].text
    assert state.region == "Punjab" and state.crop is None


def test_invalid_date_reasks_dates_only(manager: DialogueManager) -> None:
    """An impossible date clears and re-asks only the dates; crop and region stay."""
    turns, state = run(manager, ["rice in Punjab", "31 June to 15 July"])
    assert turns[-1].action == dm.CLARIFY
    assert state.pending_slot == "dates"
    assert (state.crop, state.region) == ("rice", "Punjab")
    assert state.start_date is None and state.end_date is None


def test_fuzzy_region_confirm_then_yes(manager: DialogueManager) -> None:
    """A misspelt region is confirmed with "Did you mean ...?" before it is stored."""
    turns, state = run(manager, ["rice in maharastra", "yes"])
    assert turns[0].action == dm.CONFIRM
    assert "Maharashtra" in turns[0].text
    assert state.region == "Maharashtra" and state.crop == "rice"
    assert state.pending_confirmation is None
    assert turns[1].action == dm.ASK_SLOT and state.pending_slot == "dates"


def test_reset_clears_state(manager: DialogueManager) -> None:
    """Saying 'start over' wipes all slots and suggestions."""
    turns, state = run(manager, ["rice in Punjab from 15 June to 31 July", "start over"])
    assert turns[-1].action == dm.RESET
    assert state.missing_slots() == ["crop", "region", "dates"]
    assert state.last_suggestions == [] and state.pending_slot is None
