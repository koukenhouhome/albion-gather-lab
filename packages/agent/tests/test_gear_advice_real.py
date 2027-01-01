"""How often each kind of fight came up in the fight log up to 2027-01-01 (Issue #255): the numbers
in docs/modules/gear-advice.md. Skipped without the log."""

import os
from collections import Counter
from pathlib import Path

import pytest

from agl_agent.gear.advice import Scene, enemies_in, scene_of
from agl_contracts import FightAct, FightDecision, iter_jsonl

ROOT = os.environ.get("AGL_DATA_ROOT")
LOG = Path(ROOT or ".") / "fights"
DAYS = ("20261225", "20261226", "20261227", "20261228", "20261229", "20261231", "20270101")
LAST_RUN = "20270101-163737-e4af"
"""Later runs of that day may still be added to the file."""

pytestmark = pytest.mark.skipif(
    ROOT is None or not all((LOG / f"fights-{day}.jsonl").is_file() for day in DAYS),
    reason="AGL_DATA_ROOT has no fight log",
)


def test_the_kinds_of_fight_in_the_log() -> None:
    fights: dict[tuple[str, int], list[FightDecision | FightAct]] = {}
    for day in DAYS:
        for record in iter_jsonl(LOG / f"fights-{day}.jsonl"):
            if isinstance(record, FightDecision | FightAct) and record.run_id <= LAST_RUN:
                fights.setdefault((record.run_id, record.fight), []).append(record)
    scenes: Counter[Scene | None] = Counter()
    for records in fights.values():
        records.sort(key=lambda record: record.reading.ts.monotonic_ns)
        scenes[scene_of(enemies_in(records))] += 1
    assert scenes == {
        Scene.WEAK_ONE: 143,
        Scene.CASTERS: 57,
        Scene.STRONG_ONE: 9,
        Scene.WEAK_GROUP: 6,
        None: 26,
    }
