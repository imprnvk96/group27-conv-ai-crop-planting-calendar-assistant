"""Streamlit web interface for the Crop Planting Calendar Assistant.

Owner: Member 4.

Run with:  streamlit run app.py

All conversation logic lives in ``src.dialogue_manager``; this file only shows
messages, keeps the DialogueState in ``st.session_state`` and draws the sidebar.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src import responses
from src.calendar_engine import CalendarDataError, PlantingCalendar, Suggestion
from src.dialogue_manager import ALTERNATIVES, DialogueManager
from src.state import DialogueState

st.set_page_config(page_title="Crop Planting Calendar Assistant", page_icon="🌱")


# --------------------------------------------------------------------------- #
# Shared resources (created once per server process)
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_calendar() -> PlantingCalendar:
    """Load and validate the sample planting calendar once."""
    return PlantingCalendar.load()


@st.cache_resource
def get_manager() -> DialogueManager:
    """Create the (stateless) dialogue manager once; state is kept per session."""
    return DialogueManager(load_calendar())


# --------------------------------------------------------------------------- #
# Session helpers
# --------------------------------------------------------------------------- #
def greeting_message(state: DialogueState) -> dict[str, Any]:
    """The bot's first message, shown before the user types anything."""
    text = responses.greet_text(responses.ask_slot_text("crop", state, load_calendar().crops()))
    return {"role": "assistant", "text": text, "action": "GREET", "rows": [], "debug": None}


def init_session() -> None:
    """Create the dialogue state and message list on first load."""
    if "dialogue_state" not in st.session_state:
        st.session_state.dialogue_state = DialogueState()
    if "messages" not in st.session_state:
        st.session_state.messages = [greeting_message(st.session_state.dialogue_state)]


def reset_session() -> None:
    """Forget everything and show the greeting again."""
    st.session_state.dialogue_state.reset()
    st.session_state.messages = [greeting_message(st.session_state.dialogue_state)]


def suggestion_rows(suggestions: list[Suggestion], with_crop: bool) -> list[dict[str, Any]]:
    """Table rows for st.dataframe: one row per segment, ordered like the numbered seasons."""
    rows = []
    for group in responses.group_by_season(suggestions):
        for s in group:
            row: dict[str, Any] = {"Season": s.season}
            if with_crop:
                row["Crop"] = s.crop
            row.update({
                "Quality": responses.quality_label(s.quality),
                "Plant from": responses.fmt_date(s.recommended_start),
                "Plant to": responses.fmt_date(s.recommended_end),
                "Overlap days": s.overlap_days,
                "Harvest from": responses.fmt_date(s.est_harvest_start),
                "Harvest to": responses.fmt_date(s.est_harvest_end),
            })
            rows.append(row)
    return rows


def bot_reply(user_text: str) -> dict[str, Any]:
    """Run one turn through the dialogue manager; never raises."""
    try:
        turn = get_manager().handle(user_text, st.session_state.dialogue_state)
        nlu = turn.nlu or {}
        return {
            "role": "assistant",
            "text": turn.text,
            "action": turn.action,
            "rows": suggestion_rows(turn.suggestions, with_crop=turn.action == ALTERNATIVES),
            "debug": {"intent": nlu.get("intent"), "entities": nlu.get("entities"),
                      "action": turn.action},
        }
    except Exception:
        return {"role": "assistant", "text": responses.error_text(), "action": "ERROR",
                "rows": [], "debug": None}


def transcript_markdown(messages: list[dict[str, Any]]) -> str:
    """The conversation as markdown, numbered by user turn."""
    lines = ["# Crop Planting Calendar Assistant – transcript", ""]
    turn = 0
    for message in messages:
        if message["role"] == "user":
            turn += 1
            lines += [f"## Turn {turn}", "", f"**You:** {message['text']}", ""]
        else:
            lines += [f"**Bot ({message['action']}):**", "", message["text"], ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def show_message(message: dict[str, Any], show_debug: bool) -> None:
    """Draw one chat bubble (plus its table and debug info for bot messages)."""
    avatar = "🌱" if message["role"] == "assistant" else None
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["text"])
        if message.get("rows"):
            st.dataframe(message["rows"], hide_index=True, width="stretch")
        if show_debug and message.get("debug"):
            debug = message["debug"]
            with st.expander("Debug info"):
                st.caption(f"intent: {debug['intent']} · action: {debug['action']}")
                st.json(debug["entities"] or {})


def show_sidebar(calendar: PlantingCalendar) -> None:
    """Live context panel, controls and calendar overview."""
    state: DialogueState = st.session_state.dialogue_state
    with st.sidebar:
        st.header("Current context")
        dates = "—"
        if state.start_date or state.end_date:
            dates = f"{responses.fmt_date(state.start_date)} to {responses.fmt_date(state.end_date)}"
        pending = state.pending_confirmation
        confirmation = f"{pending['value']} ({pending['slot']})" if pending else "—"
        st.markdown(
            f"- **Crop:** {state.crop or '—'}\n"
            f"- **Region:** {state.region or '—'}\n"
            f"- **Dates:** {dates}\n"
            f"- **Waiting for:** {state.pending_slot or '—'}\n"
            f"- **Confirmation:** {confirmation}\n"
            f"- **Turn count:** {state.turn_count}"
        )

        if st.button("Reset conversation", width="stretch"):
            reset_session()
            st.rerun()

        st.download_button(
            "Download transcript",
            data=transcript_markdown(st.session_state.messages),
            file_name="transcript.md",
            mime="text/markdown",
            width="stretch",
        )

        with st.expander("Available crops and regions"):
            st.markdown("**Crops:** " + ", ".join(calendar.crops()))
            st.markdown("**Regions:** " + ", ".join(calendar.regions()))

        st.checkbox("Show debug info", key="show_debug")
        st.caption("Phase I – rule-based, sample data")


def main() -> None:
    """Draw the page and handle one user message per rerun."""
    st.title("🌱 Crop Planting Calendar Assistant")
    try:
        calendar = load_calendar()
    except CalendarDataError as exc:
        st.error(f"Could not load the planting calendar: {exc}")
        st.stop()

    init_session()
    # Read the checkbox value early: the sidebar is drawn last so its context is up to date.
    show_debug = st.session_state.get("show_debug", False)

    for message in st.session_state.messages:
        show_message(message, show_debug)

    if user_text := st.chat_input("e.g. rice in Punjab from 15 June to 31 July"):
        user_message = {"role": "user", "text": user_text, "action": None, "rows": [], "debug": None}
        st.session_state.messages.append(user_message)
        show_message(user_message, show_debug)

        reply = bot_reply(user_text)
        st.session_state.messages.append(reply)
        show_message(reply, show_debug)

    show_sidebar(calendar)


main()
