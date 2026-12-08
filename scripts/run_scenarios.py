"""Run the scripted conversation scenarios and write transcripts and a results table.

Owner: Member 4.

Usage:
    python scripts/run_scenarios.py

Every scenario in ``scripts/scenarios.json`` is played turn by turn against a
fresh :class:`DialogueState` with a fixed "today" (6 Dec 2026), so the output
is fully reproducible. Results are written to ``docs/transcripts/<id>.md`` and
``docs/test_results.md``. ``tests/test_scenarios.py`` reuses :func:`run_scenario`.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow "python scripts/run_scenarios.py" from any folder
    sys.path.insert(0, str(ROOT))

from src import responses  # noqa: E402
from src.calendar_engine import PlantingCalendar  # noqa: E402
from src.dialogue_manager import DialogueManager  # noqa: E402
from src.state import DialogueState  # noqa: E402

TODAY = date(2026, 12, 6)
SCENARIOS_PATH = ROOT / "scripts" / "scenarios.json"
DOCS_DIR = ROOT / "docs"
TRANSCRIPTS_DIR = DOCS_DIR / "transcripts"
RESULTS_PATH = DOCS_DIR / "test_results.md"


@dataclass
class TurnRecord:
    """One user message and the bot's reply."""

    number: int
    user: str
    intent: str | None
    action: str
    reply: str
    latency_ms: float


@dataclass
class ScenarioResult:
    """The outcome of playing one scenario."""

    scenario: dict[str, Any]
    turns: list[TurnRecord]
    final_slots: dict[str, Any]
    failures: list[str]

    @property
    def passed(self) -> bool:
        """True when every expectation was met."""
        return not self.failures

    @property
    def final_action(self) -> str:
        """The bot's action on the last turn."""
        return self.turns[-1].action if self.turns else "-"


def load_scenarios(path: Path = SCENARIOS_PATH) -> list[dict[str, Any]]:
    """Read the scenario definitions."""
    return json.loads(path.read_text(encoding="utf-8"))


def make_manager() -> DialogueManager:
    """A dialogue manager with the fixed date and logging switched off."""
    return DialogueManager(PlantingCalendar.load(), today=TODAY, log_path=None)


def run_scenario(scenario: dict[str, Any], manager: DialogueManager) -> ScenarioResult:
    """Play all turns of ``scenario`` in a fresh conversation and check the expectations."""
    state = DialogueState()
    records: list[TurnRecord] = []
    for number, text in enumerate(scenario["turns"], 1):
        started = perf_counter()
        turn = manager.handle(text, state)
        elapsed_ms = (perf_counter() - started) * 1000
        records.append(TurnRecord(number, text, turn.nlu.get("intent"), turn.action, turn.text, elapsed_ms))
    return ScenarioResult(scenario, records, state.slots(), check(scenario, records, state))


def check(scenario: dict[str, Any], records: list[TurnRecord], state: DialogueState) -> list[str]:
    """Compare a played scenario with its ``expected`` block; return the failure reasons.

    ``must_contain`` keywords are searched in all bot replies of the scenario,
    so a keyword can prove something that happened on an earlier turn.
    """
    expected = scenario["expected"]
    failures: list[str] = []

    actual_action = records[-1].action if records else None
    if actual_action != expected["final_action"]:
        failures.append(f"final action {actual_action} != {expected['final_action']}")

    for slot, value in expected["slots"].items():
        if getattr(state, slot) != value:
            failures.append(f"slot {slot} = {getattr(state, slot)!r}, expected {value!r}")

    replies = "\n".join(r.reply for r in records)
    failures += [f"missing text: {kw!r}" for kw in expected["must_contain"] if kw not in replies]

    if any(r.reply == responses.error_text() for r in records):
        failures.append("the bot hit an internal error")
    return failures


# --------------------------------------------------------------------------- #
# Report writers
# --------------------------------------------------------------------------- #
def write_transcript(result: ScenarioResult, folder: Path = TRANSCRIPTS_DIR) -> Path:
    """Write ``<folder>/<id>.md`` with every turn of the scenario."""
    sc = result.scenario
    lines = [
        f"# {sc['id']} – {sc['title']}",
        "",
        f"- Type: {sc['type']}",
        f"- Fixed today: {TODAY.isoformat()}",
        f"- Result: **{'PASS' if result.passed else 'FAIL'}**",
        "",
    ]
    for t in result.turns:
        lines += [
            f"## Turn {t.number}",
            "",
            f"**User:** {t.user if t.user.strip() else '_(empty message)_'}",
            "",
            f"**Intent:** `{t.intent}` · **Action:** `{t.action}`",
            "",
            "**Bot:**",
            "",
            t.reply,
            "",
        ]
    if result.failures:
        lines += ["## Failures", "", *[f"- {f}" for f in result.failures], ""]

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{sc['id']}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_results(results: list[ScenarioResult], path: Path = RESULTS_PATH) -> Path:
    """Write the summary table of all scenarios."""
    passed = sum(r.passed for r in results)
    lines = [
        "# Scenario test results",
        "",
        f"Generated by `python scripts/run_scenarios.py` (fixed today = {TODAY.isoformat()}).",
        "",
        f"**{passed}/{len(results)} scenarios passed.** Full conversations: [transcripts/](transcripts/).",
        "",
        "| ID | Title | Type | Expected action | Actual action | Result | Turns |",
        "|----|-------|------|-----------------|---------------|--------|-------|",
    ]
    for r in results:
        sc = r.scenario
        lines.append(
            f"| [{sc['id']}](transcripts/{sc['id']}.md) | {sc['title']} | {sc['type']} | "
            f"{sc['expected']['final_action']} | {r.final_action} | "
            f"{'PASS' if r.passed else 'FAIL'} | {len(r.turns)} |"
        )
    failed = [r for r in results if not r.passed]
    if failed:
        lines += ["", "## Failures", ""]
        lines += [f"- **{r.scenario['id']}**: {'; '.join(r.failures)}" for r in failed]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    """Run all scenarios, write the reports and print a summary; exit code 1 on failure."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    manager = make_manager()
    results = [run_scenario(sc, manager) for sc in load_scenarios()]
    for r in results:
        write_transcript(r)
        status = "PASS" if r.passed else "FAIL"
        print(f"{status}  {r.scenario['id']:<4} {r.scenario['title']} "
              f"({len(r.turns)} turns, final action {r.final_action})")
        for failure in r.failures:
            print(f"      - {failure}")
    write_results(results)

    passed = sum(r.passed for r in results)
    print(f"\n{passed}/{len(results)} scenarios passed")
    print(f"Wrote {RESULTS_PATH.relative_to(ROOT).as_posix()} and "
          f"{TRANSCRIPTS_DIR.relative_to(ROOT).as_posix()}/<id>.md")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
