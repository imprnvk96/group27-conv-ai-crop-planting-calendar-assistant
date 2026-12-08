"""End-to-end scenario tests (Member 4): one case per scenario in scripts/scenarios.json."""

from __future__ import annotations

from typing import Any

import pytest

from scripts.run_scenarios import load_scenarios, make_manager, run_scenario

SCENARIOS = load_scenarios()


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[sc["id"] for sc in SCENARIOS])
def test_scenario(scenario: dict[str, Any]) -> None:
    """The scripted conversation ends with the expected action, slots and reply text."""
    result = run_scenario(scenario, make_manager())
    assert result.passed, "; ".join(result.failures)
