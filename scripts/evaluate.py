"""Evaluate the assistant with metrics computed from real runs (nothing is hard-coded).

Owner: Member 4.

Usage:
    python scripts/evaluate.py

Writes ``docs/evaluation.md`` and prints the same metrics table. "Today" is
fixed (see ``run_scenarios.TODAY``) so every number is reproducible, except
latency, which depends on the machine.
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
from datetime import date
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_scenarios import (  # noqa: E402
    DOCS_DIR,
    TODAY,
    ScenarioResult,
    load_scenarios,
    make_manager,
    run_scenario,
)
from src import dialogue_manager as dm  # noqa: E402
from src import nlu  # noqa: E402
from src.dialogue_manager import DialogueManager  # noqa: E402
from src.state import DialogueState  # noqa: E402

NLU_EVAL_PATH = ROOT / "scripts" / "nlu_eval.json"
EVALUATION_PATH = DOCS_DIR / "evaluation.md"
LATENCY_RUNS = 5
SLOTS = ("crop", "region", "start", "end")
COMPLETION_ACTIONS = (dm.SUGGEST, dm.ALTERNATIVES, dm.ANSWER_FOLLOWUP)
GRACEFUL_ACTIONS = (dm.CLARIFY, dm.FALLBACK, dm.CONFIRM)

#: Each probe: after the base request, send a correction and expect slot -> value.
CORRECTION_BASE = "rice in Punjab from 15 June to 31 July"
CORRECTION_PROBES: list[tuple[str, str, str]] = [
    ("actually make it Maharashtra", "region", "Maharashtra"),
    ("not rice but maize", "crop", "maize"),
    ("sorry, I meant 1 July to 15 July", "start_date", "2027-07-01"),
    ("change Punjab to West Bengal", "region", "West Bengal"),
    ("actually I meant cotton", "crop", "cotton"),
]


def pct(part: int, total: int) -> str:
    """``7/8 (87.5%)``."""
    return f"{part}/{total} ({100 * part / total:.1f}%)" if total else "n/a"


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def task_completion(results: list[ScenarioResult]) -> tuple[int, int]:
    """Use cases whose final action and crop/region slots are as expected."""
    use_cases = [r for r in results if r.scenario["type"] == "use_case"]
    done = 0
    for r in use_cases:
        expected = r.scenario["expected"]
        slots_ok = all(r.final_slots.get(k) == v for k, v in expected["slots"].items())
        action_ok = r.final_action == expected["final_action"] and r.final_action in COMPLETION_ACTIONS
        if action_ok and slots_ok:
            done += 1
    return done, len(use_cases)


def slot_accuracy(path: Path = NLU_EVAL_PATH) -> tuple[dict[str, tuple[int, int]], list[str]]:
    """Per-slot (correct, total) on the labelled utterances, plus a list of misses."""
    items: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    calendar = make_manager().calendar
    scores = {slot: [0, 0] for slot in SLOTS}
    misses: list[str] = []
    for item in items:
        result = nlu.parse(item["text"], calendar.crops(), calendar.regions(), today=TODAY)
        predicted = {
            "crop": result.crop.value if result.crop else None,
            "region": result.region.value if result.region else None,
            "start": result.start_date.isoformat() if result.start_date else None,
            "end": result.end_date.isoformat() if result.end_date else None,
        }
        for slot in SLOTS:
            scores[slot][1] += 1
            if predicted[slot] == item[slot]:
                scores[slot][0] += 1
            else:
                misses.append(f"`{item['text']}` – {slot}: got {predicted[slot]!r}, "
                              f"expected {item[slot]!r}")
    return {slot: (c, t) for slot, (c, t) in scores.items()}, misses


def turns_to_first_suggestion(results: list[ScenarioResult], ids: tuple[str, ...]) -> list[int]:
    """1-based turn number of the first SUGGEST in each listed scenario."""
    turns = []
    for r in results:
        if r.scenario["id"] in ids:
            first = next((t.number for t in r.turns if t.action == dm.SUGGEST), None)
            if first is not None:
                turns.append(first)
    return turns


def correction_success(manager: DialogueManager) -> tuple[int, int]:
    """Corrections that changed the right slot and produced a recomputed recommendation."""
    ok = 0
    for text, slot, value in CORRECTION_PROBES:
        state = DialogueState()
        manager.handle(CORRECTION_BASE, state)
        turn = manager.handle(text, state)
        changed = any(change[0] == slot for change in turn.changes)
        if changed and state.slots()[slot] == value and turn.action in (dm.SUGGEST, dm.ALTERNATIVES):
            ok += 1
    return ok, len(CORRECTION_PROBES)


def graceful_handling(results: list[ScenarioResult]) -> tuple[int, int]:
    """Negative scenarios with no crash, a clarify/fallback/confirm turn, and a correct outcome."""
    negatives = [r for r in results if r.scenario["type"] == "negative"]
    ok = sum(
        r.passed and any(t.action in GRACEFUL_ACTIONS for t in r.turns) for r in negatives
    )
    return ok, len(negatives)


def latency(scenarios: list[dict[str, Any]], runs: int = LATENCY_RUNS) -> tuple[float, float, int]:
    """Mean and standard deviation (ms) of the time per turn over ``runs`` full passes."""
    manager = make_manager()
    samples = [
        t.latency_ms
        for _ in range(runs)
        for sc in scenarios
        for t in run_scenario(sc, manager).turns
    ]
    return statistics.mean(samples), statistics.stdev(samples), len(samples)


def package_version(name: str) -> str:
    """Installed version of a package, or ``not installed``."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def build_rows() -> tuple[list[tuple[str, str, str]], dict[str, Any]]:
    """Run everything and return the metrics table rows plus details for the report."""
    scenarios = load_scenarios()
    manager = make_manager()
    results = [run_scenario(sc, manager) for sc in scenarios]

    done, n_uc = task_completion(results)
    per_slot, misses = slot_accuracy()
    correct = sum(c for c, _ in per_slot.values())
    total = sum(t for _, t in per_slot.values())
    first = turns_to_first_suggestion(results, ("UC1", "UC2"))
    corr_ok, n_corr = correction_success(manager)
    grace_ok, n_neg = graceful_handling(results)
    mean_ms, std_ms, n_samples = latency(scenarios)
    passed = sum(r.passed for r in results)

    slot_detail = ", ".join(f"{s} {100 * c / t:.0f}%" for s, (c, t) in per_slot.items())
    rows = [
        ("Scenario pass rate", pct(passed, len(results)),
         "All scripted use cases and edge cases behave as specified end to end."),
        ("Task completion rate", pct(done, n_uc),
         "The core goal of a task-oriented bot: the user leaves with an actionable answer."),
        ("Slot extraction accuracy (overall)", pct(correct, total),
         "Wrong slots silently produce wrong advice, so NLU precision drives answer quality."),
        ("Slot accuracy per slot", slot_detail,
         "Shows which slot (crop, region or dates) is the weakest link."),
        ("Avg turns to first suggestion (UC1, UC2)",
         f"{statistics.mean(first):.1f} (turns: {', '.join(map(str, first))})" if first else "n/a",
         "Fewer turns means less user effort; slot filling should ask only what is missing."),
        ("Correction success rate", pct(corr_ok, n_corr),
         "Users change their minds; the bot must update the slot and recompute, not restart."),
        ("Graceful handling rate (negative)", pct(grace_ok, n_neg),
         "Bad input must lead to a helpful clarification, never a crash or lost context."),
        ("Response latency per turn",
         f"{mean_ms:.2f} ms ± {std_ms:.2f} ms (n={n_samples}, {LATENCY_RUNS} runs)",
         "Chat must feel instant; rule-based logic should stay far below 100 ms."),
    ]
    environment = {
        "Python": platform.python_version(),
        "streamlit": package_version("streamlit"),
        "pytest": package_version("pytest"),
        "OS": platform.platform(),
        "Fixed today": TODAY.isoformat(),
        "Run on": date.today().isoformat(),
    }
    return rows, {"misses": misses, "environment": environment}


def markdown_table(rows: list[tuple[str, str, str]]) -> str:
    """The metrics as a markdown table."""
    lines = ["| Metric | Result | Why it matters |", "|--------|--------|----------------|"]
    lines += [f"| {m} | {v} | {why} |" for m, v, why in rows]
    return "\n".join(lines)


def write_report(rows: list[tuple[str, str, str]], details: dict[str, Any]) -> None:
    """Write ``docs/evaluation.md``."""
    env = details["environment"]
    lines = [
        "# Evaluation",
        "",
        "Generated by `python scripts/evaluate.py`. All numbers come from real runs of the "
        "dialogue manager on `scripts/scenarios.json` (8 scenarios), `scripts/nlu_eval.json` "
        f"(labelled utterances) and {len(CORRECTION_PROBES)} correction probes.",
        "",
        "## Metrics",
        "",
        markdown_table(rows),
        "",
        "## NLU misses",
        "",
        *([f"- {m}" for m in details["misses"]] or ["None – every labelled slot was extracted correctly."]),
        "",
        "## Correction probes",
        "",
        f"Base request: `{CORRECTION_BASE}`, then:",
        "",
        *[f"- `{text}` → expect {slot} = {value}" for text, slot, value in CORRECTION_PROBES],
        "",
        "## Environment",
        "",
        *[f"- **{k}:** {v}" for k, v in env.items()],
        "",
    ]
    EVALUATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVALUATION_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    """Compute the metrics, write the report and print the table."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    rows, details = build_rows()
    write_report(rows, details)

    print(markdown_table(rows))
    if details["misses"]:
        print("\nNLU misses:")
        for miss in details["misses"]:
            print(f"  - {miss}")
    print("\nEnvironment: " + "; ".join(f"{k} {v}" for k, v in details["environment"].items()))
    print(f"Wrote {EVALUATION_PATH.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
