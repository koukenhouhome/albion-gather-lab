"""The mover detector on the independent test set (Issue #208). Skipped without the data (CI).

A guard against getting worse, not a new measurement: the numbers are those of the one evaluation,
docs/trials/2026-12-27-movers.md."""

import os
from pathlib import Path

import pytest

from agl_agent.movers.evaluate import evaluate


def test_it_still_finds_the_creatures_of_the_test_set() -> None:
    root = os.environ.get("AGL_DATA_ROOT")
    dataset = Path(root or "") / "datasets/movers_holdout_v2"
    if not root or not dataset.is_dir():
        pytest.skip("movers_holdout_v2 is not in AGL_DATA_ROOT")
    score = evaluate(dataset)
    found = sum(score.found[light, "creature"] for light in ("day", "night"))
    assert found >= 38
    assert score.false.total() <= 7
    assert not score.unknown
