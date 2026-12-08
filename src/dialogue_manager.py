"""Dialogue manager: decides the bot's next action from the NLU result and state.

Owner: Member 1 (Pranav).

Each user message goes through a fixed pipeline:

    preprocess -> nlu.parse -> _decide (policy) -> history -> log -> BotTurn

The policy in :meth:`DialogueManager._decide` is a plain if/elif chain, checked
in priority order, so every decision can be traced and explained. The wording
of every reply comes from :mod:`src.responses`.
Phase I is fully rule-based (no LLM).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from src import nlu
from src import responses as r
from src.calendar_engine import (
    InvalidDateRangeError,
    NoCalendarDataError,
    PlantingCalendar,
    Suggestion,
    UnknownCropError,
    UnknownRegionError,
    nearest_alternatives,
    suggest_windows,
)
from src.state import DialogueState

# --------------------------------------------------------------------------- #
# Actions (what the bot decided to do this turn)
# --------------------------------------------------------------------------- #
GREET = "GREET"
ASK_SLOT = "ASK_SLOT"
CONFIRM = "CONFIRM"
SUGGEST = "SUGGEST"
ALTERNATIVES = "ALTERNATIVES"
ANSWER_FOLLOWUP = "ANSWER_FOLLOWUP"
CLARIFY = "CLARIFY"
FALLBACK = "FALLBACK"
RESET = "RESET"
END = "END"
INFO = "INFO"

MAX_INPUT_CHARS = 500
DATE_ERRORS = ("invalid_date", "end_before_start", "range_too_long", "date_in_past")


@dataclass
class BotTurn:
    """The bot's reply for one turn plus the data behind it (for UI and tests)."""

    text: str
    action: str
    suggestions: list[Any] = field(default_factory=list)
    nlu: dict[str, Any] = field(default_factory=dict)
    changes: list[tuple[str, Any, Any]] = field(default_factory=list)


class DialogueManager:
    """Rule-based dialogue manager for the planting calendar assistant."""

    def __init__(
        self,
        calendar: PlantingCalendar,
        today: date | None = None,
        log_path: str | None = "logs/session.jsonl",
    ) -> None:
        """Create a manager.

        Args:
            calendar: The loaded planting calendar.
            today: Fixed "today" for deterministic tests (defaults to the system date).
            log_path: JSONL file for turn logs, or ``None`` to disable logging.
        """
        self.calendar = calendar
        self.today = today
        self.log_path = log_path

    # ------------------------------------------------------------------ #
    # Pipeline
    # ------------------------------------------------------------------ #
    def handle(self, user_text: str, state: DialogueState) -> BotTurn:
        """Process one user message, update ``state`` and return the bot's reply."""
        try:
            state.turn_count += 1
            text = (user_text or "").strip()

            if len(text) > MAX_INPUT_CHARS:
                result = None
                turn = self._reply(CLARIFY, r.clarify_text("too_long", {"limit": MAX_INPUT_CHARS}))
            else:
                result = nlu.parse(text, self.calendar.crops(), self.calendar.regions(), self._today())
                turn = self._decide(result, state)
                turn.nlu = nlu.to_dict(result)

            intent = result.intent if result else "too_long"
            state.history.append({"role": "user", "text": text, "intent": intent, "action": None})
            state.history.append({"role": "bot", "text": turn.text, "intent": intent, "action": turn.action})
            self._log(state, turn)
            return turn
        except Exception:  # never crash the chat on an unexpected bug
            return BotTurn(text=r.error_text(), action=FALLBACK)

    def _today(self) -> date:
        """The reference date used for date parsing."""
        return self.today or date.today()

    # ------------------------------------------------------------------ #
    # Policy
    # ------------------------------------------------------------------ #
    def _decide(self, result: nlu.NLUResult, state: DialogueState) -> BotTurn:
        """Choose the next action. Rules are checked in priority order."""
        intent = result.intent

        # a. The user answers our "Did you mean ...?" question.
        if state.pending_confirmation and intent in ("affirm", "deny"):
            return self._handle_confirmation(result.yes_no == "yes", state)

        # b. Nothing usable in the message.
        if intent == "empty":
            return self._reply(CLARIFY, r.clarify_text("empty", {}))
        if intent == "out_of_scope":
            return self._reply(FALLBACK, r.fallback_text(state.turn_count))

        # c. Simple conversational intents.
        if intent == "greet":
            return self._ask_next(state, greeting=True)
        if intent == "help":
            return self._reply(INFO, r.help_text(self.calendar.crops(), self.calendar.regions()))
        if intent == "list_crops":
            return self._reply(INFO, r.list_text("crops", self.calendar.crops()))
        if intent == "list_regions":
            return self._reply(INFO, r.list_text("regions", self.calendar.regions()))
        if intent == "reset":
            state.reset()
            return self._reply(RESET, r.reset_text())
        if intent == "goodbye":
            return self._reply(END, r.goodbye_text())

        # d. Follow-up questions about the last suggestion.
        if intent in ("ask_harvest", "ask_explain"):
            return self._answer_followup(intent, state)

        # e-j. The user gave (or corrected) crop / region / dates.
        return self._handle_info(result, state)

    def _handle_confirmation(self, said_yes: bool, state: DialogueState) -> BotTurn:
        """Apply or reject the value from a pending "Did you mean ...?" question."""
        slot = state.pending_confirmation["slot"]
        value = state.pending_confirmation["value"]
        state.pending_confirmation = None

        if said_yes:
            changes = state.update({slot: value}, is_correction=False)
            if changes:
                state.clear_results()
            return self._next_step(state, changes, is_correction=False)

        state.pending_slot = slot
        return self._reply(ASK_SLOT, r.ask_slot_text(slot, state, self._slot_options(slot),
                                                     after_denial=True))

    def _handle_info(self, result: nlu.NLUResult, state: DialogueState) -> BotTurn:
        """Rules e-j: save new slot values, report problems, or move the task forward."""
        state.pending_confirmation = None  # a new answer replaces any open question

        slot_values, date_error = self._collect_slot_values(result, state)
        changes = state.update(slot_values, result.is_correction)
        if changes:
            state.clear_results()

        unknown_crop = self._unknown_crop(result.errors)
        if unknown_crop:
            # e. Crop not in the sample calendar: keep the other slots.
            state.crop = None
            state.clear_results()
            state.pending_slot = "crop"
            return self._reply(CLARIFY, r.clarify_text(
                "unknown_crop", {"crop": unknown_crop, "crops": self.calendar.crops()}))
        if date_error:
            # e. Bad dates: explain and re-ask only the dates.
            state.start_date = None
            state.end_date = None
            state.clear_results()
            state.pending_slot = "dates"
            return self._reply(CLARIFY, r.clarify_text(
                "date_error", {"error": date_error, "today": self._today()}))
        if result.suggestions:
            # f. Fuzzy match ("maharastra"): ask before using it.
            slot, value = next(iter(result.suggestions.items()))
            state.pending_confirmation = {"slot": slot, "value": value}
            return self._reply(CONFIRM, r.confirm_text(slot, value))

        # g-j. Ask for what is missing or recommend.
        return self._next_step(state, changes, result.is_correction)

    def _collect_slot_values(
        self, result: nlu.NLUResult, state: DialogueState
    ) -> tuple[dict[str, Any], str | None]:
        """Turn the NLU entities into slot values; also return a date error code if any.

        Fuzzy crop/region matches are left out (they must be confirmed first).
        A single date is used as the end date if we just asked for the end date
        (and as the start date if we asked for the start date).
        """
        values: dict[str, Any] = {}
        for kind in ("crop", "region"):
            match = result.entities.get(kind)
            if isinstance(match, nlu.EntityMatch) and not match.fuzzy:
                values[kind] = match.value

        date_errors = [e for e in result.errors if e in DATE_ERRORS]
        if date_errors:
            return values, date_errors[0]

        start, end = result.start_date, result.end_date
        if start and not end and state.pending_slot == "end_date":
            start, end = None, start
        if end and not start and state.pending_slot == "start_date":
            start, end = end, None

        # Check the combined range when one end comes from an earlier turn.
        combined_start = start or (state.start_date if end else None)
        combined_end = end or (state.end_date if start else None)
        if combined_start and combined_end:
            if combined_end < combined_start:
                return values, "end_before_start"
            if (combined_end - combined_start).days > nlu.MAX_RANGE_DAYS:
                return values, "range_too_long"

        if start:
            values["start_date"] = start
        if end:
            values["end_date"] = end
        if state.pending_slot == "start_date" and start and state.end_date:
            values["end_date"] = state.end_date  # keep the end date we already have
        return values, None

    @staticmethod
    def _unknown_crop(errors: list[str]) -> str | None:
        """Return the crop word from an ``unknown_crop:<word>`` error, if any."""
        for error in errors:
            if error.startswith("unknown_crop:"):
                return error.split(":", 1)[1]
        return None

    def _next_step(self, state: DialogueState, changes: list, is_correction: bool) -> BotTurn:
        """h/i/j: ask for the next missing slot, or recommend when everything is known."""
        if not state.is_complete():
            return self._ask_next(state)

        turn = self._recommend(state, changes)
        replaced = [c for c in changes if c[1] is not None]
        if is_correction and replaced and turn.action in (SUGGEST, ALTERNATIVES):
            # j. Tell the user what changed before showing the new results.
            turn.text = f"{r.change_summary(replaced)}\n\n{turn.text}"
            turn.changes = replaced
        return turn

    def _ask_next(self, state: DialogueState, greeting: bool = False) -> BotTurn:
        """Ask for the first missing slot (or for the missing half of the dates)."""
        missing = state.missing_slots()
        if not missing:
            if greeting:
                return self._reply(GREET, r.greet_text())
            return self._recommend(state, [])

        slot = missing[0]
        if slot == "dates" and state.start_date and not state.end_date:
            slot = "end_date"
        elif slot == "dates" and state.end_date and not state.start_date:
            slot = "start_date"
        state.pending_slot = slot

        question = r.ask_slot_text(slot, state, self._slot_options(slot))
        if greeting:
            return self._reply(GREET, r.greet_text(question))
        return self._reply(ASK_SLOT, question)

    def _slot_options(self, slot: str) -> list[str]:
        """The choices to list when asking for ``slot`` (none for dates)."""
        if slot == "crop":
            return self.calendar.crops()
        if slot == "region":
            return self.calendar.regions()
        return []

    def _recommend(self, state: DialogueState, changes: list) -> BotTurn:
        """Rule i: call the calendar engine and turn the result into SUGGEST/ALTERNATIVES."""
        state.pending_slot = None
        crop, region = state.crop, state.region
        try:
            suggestions = suggest_windows(self.calendar, crop, region, state.start_date, state.end_date)
            if suggestions:
                state.last_suggestions = suggestions
                return self._reply(SUGGEST, r.suggestions_text(suggestions, crop, region),
                                   suggestions=suggestions)

            state.clear_results()
            alternatives = nearest_alternatives(
                self.calendar, crop, region, state.start_date, state.end_date
            )
            text = r.alternatives_text(alternatives, crop, region, state.start_date, state.end_date)
            return self._reply(ALTERNATIVES, text, suggestions=alternatives["other_crops"])
        except UnknownCropError:
            state.crop, state.pending_slot = None, "crop"
            return self._reply(CLARIFY, r.clarify_text(
                "unknown_crop", {"crop": crop, "crops": self.calendar.crops()}))
        except UnknownRegionError:
            state.region, state.pending_slot = None, "region"
            return self._reply(CLARIFY, r.clarify_text(
                "unknown_region", {"region": region, "regions": self.calendar.regions()}))
        except NoCalendarDataError as exc:
            return self._no_data(state, exc, changes)
        except InvalidDateRangeError:
            state.start_date, state.end_date, state.pending_slot = None, None, "dates"
            return self._reply(CLARIFY, r.clarify_text(
                "date_error", {"error": "end_before_start", "today": self._today()}))

    def _no_data(self, state: DialogueState, exc: NoCalendarDataError, changes: list) -> BotTurn:
        """The crop and region exist but not together: clear only the conflicting slot.

        If the user just changed the crop, the crop is the conflict (we list the
        crops grown in that region). Otherwise the region is cleared and we list
        the regions where the crop is available.
        """
        state.clear_results()
        changed = {c[0] for c in changes}
        if "crop" in changed and "region" not in changed:
            state.crop, state.pending_slot = None, "crop"
            return self._reply(CLARIFY, r.clarify_text(
                "crop_not_in_region",
                {"crop": exc.crop, "region": exc.region, "options": exc.crops_in_region}))

        regions = sorted({e.region for e in self.calendar.entries if e.crop == exc.crop})
        state.region, state.pending_slot = None, "region"
        return self._reply(CLARIFY, r.clarify_text(
            "region_without_crop", {"crop": exc.crop, "region": exc.region, "options": regions}))

    def _answer_followup(self, intent: str, state: DialogueState) -> BotTurn:
        """Rule d: answer "when will I harvest?" / "why?" from the last suggestions."""
        if not state.last_suggestions:
            if not state.is_complete():
                return self._ask_next(state)
            return self._reply(CLARIFY, r.clarify_text("no_suggestion_yet", {}))

        best = state.last_suggestions[0]
        if intent == "ask_harvest":
            text = r.harvest_text(state.last_suggestions)
        else:
            text = r.explain_text(state.last_suggestions)
        return self._reply(ANSWER_FOLLOWUP, text, suggestions=[best])

    # ------------------------------------------------------------------ #
    # Output helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _reply(action: str, text: str, suggestions: list | None = None) -> BotTurn:
        """Build a BotTurn; the wording comes from :mod:`src.responses`."""
        return BotTurn(text=text, action=action, suggestions=suggestions or [])

    # ------------------------------------------------------------------ #
    # Logging
    # ------------------------------------------------------------------ #
    def _log(self, state: DialogueState, turn: BotTurn) -> None:
        """Append one JSON line per turn. Raw user text is not logged (no personal data)."""
        if not self.log_path:
            return
        try:
            record = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "turn": state.turn_count,
                "intent": turn.nlu.get("intent"),
                "entities": turn.nlu.get("entities"),
                "slots": state.slots(),
                "action": turn.action,
            }
            path = Path(self.log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        except Exception:  # logging must never break the conversation
            pass
