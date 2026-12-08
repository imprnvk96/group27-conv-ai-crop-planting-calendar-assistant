"""Command-line interface for the Crop Planting Calendar Assistant.

Owner: Member 4.

A simple read-eval-print chat loop on top of the same DialogueManager and
DialogueState used by the Streamlit app.

Usage:
    python cli.py            # chat
    python cli.py --debug    # also print the NLU result each turn
"""

from __future__ import annotations

import argparse
import json
import sys

from src import responses
from src.calendar_engine import CalendarDataError, PlantingCalendar
from src.dialogue_manager import END, DialogueManager
from src.state import DialogueState

EXIT_WORDS = {"quit", "exit"}


def main(argv: list[str] | None = None) -> int:
    """Run the chat loop; returns the process exit code."""
    parser = argparse.ArgumentParser(description="Crop Planting Calendar Assistant (CLI)")
    parser.add_argument("--debug", action="store_true", help="print the NLU result each turn")
    args = parser.parse_args(argv)

    # Make sure characters such as "→" and "–" never crash printing on Windows.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        calendar = PlantingCalendar.load()
    except CalendarDataError as exc:
        print(f"Could not load the planting calendar: {exc}")
        return 1

    manager = DialogueManager(calendar)
    state = DialogueState()
    greeting = responses.greet_text(responses.ask_slot_text("crop", state, calendar.crops()))
    print(f"Bot [GREET]: {greeting}")
    print("(Type 'quit' or 'exit' to leave.)")

    while True:
        try:
            text = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print(f"\nBot [{END}]: {responses.goodbye_text()}")
            return 0

        if text.strip().lower() in EXIT_WORDS:
            print(f"Bot [{END}]: {responses.goodbye_text()}")
            return 0

        turn = manager.handle(text, state)
        print(f"Bot [{turn.action}]: {turn.text}")
        if args.debug:
            print("  NLU:", json.dumps(turn.nlu, indent=2, default=str))
        if turn.action == END:
            return 0


if __name__ == "__main__":
    sys.exit(main())
