"""The fast look at the health bars on real frames (Issues #134 and #135).

`hud_numbers.csv` holds the numbers and levels of 79 frames of `state_obs_tune_v6` read by eye, 302
numbers in all; the glyphs come from other recordings (`agl_agent.state.combat.figures`). The two
fights are `recordings/i106/s24-22` and `s20-04`. This is data the rules were adjusted on, not an
independent test (#142). Skipped where the data is not on disk (CI).
"""

import csv
import os
from datetime import datetime
from pathlib import Path

import pytest

from agl_agent.state import load_frame
from agl_agent.state.combat import CombatWatcher, look_at_hud
from agl_agent.state.combat.gauge import Bar, judge
from agl_contracts import HitEvent, HudReading, Situation, Timestamp

ROOT = os.environ.get("AGL_DATA_ROOT")
DATASET = Path(ROOT or ".") / "datasets" / "state_obs_tune_v6"
RECORDINGS = Path(ROOT or ".") / "recordings" / "i106"

with (Path(__file__).parent / "data" / "hud_numbers.csv").open(encoding="utf-8") as _handle:
    NUMBERS = list(csv.DictReader(_handle))


def test_there_are_enough_numbers() -> None:
    cells = [row[k] for row in NUMBERS for k in ("hp", "mp", "target_hp", "target_mp") if row[k]]
    assert len(cells) >= 200


@pytest.mark.skipif(not (DATASET / "labels.csv").is_file(), reason=f"{DATASET.name} is not there")
@pytest.mark.parametrize("row", NUMBERS, ids=[row["file"].split("-", 2)[-1] for row in NUMBERS])
def test_the_numbers_and_the_level_read_as_by_eye(row: dict[str, str]) -> None:
    sight = look_at_hud(load_frame(DATASET / "images" / row["file"], 1))
    assert sight is not None
    bars = {"hp": sight.hp, "mp": sight.mp}
    assert (sight.target is not None) == bool(row["target_hp"])
    if sight.target is not None:
        bars |= {"target_hp": sight.target.hp, "target_mp": sight.target.mp}
        assert sight.target.level == int(row["level"])
    assert {name: _text(bar) for name, bar in bars.items()} == {name: row[name] for name in bars}


def _text(bar: Bar) -> str:
    gauge = judge(bar)
    return f"{gauge.current}/{gauge.maximum}"


def watch(segment: str, first: int, last: int) -> tuple[list[HudReading], list[HitEvent]]:
    """The segment's frames `first` to `last` (file numbers) through the watcher, 4 a second: every
    reading, and every hit in its last revision."""
    directory = RECORDINGS / segment
    if not ROOT or not (directory / "frames.csv").is_file():
        pytest.skip(f"recordings/i106/{segment} is not in AGL_DATA_ROOT")
    with (directory / "frames.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))[first - 1 : last]
    watcher = CombatWatcher("test")
    readings: list[HudReading] = []
    hits: dict[str, HitEvent] = {}
    for number, row in enumerate(rows, start=first):
        frame = load_frame(directory / row["file"], number)
        captured = Timestamp(
            monotonic_ns=int(row["monotonic_ns"]), session_ns=int(row["session_ns"])
        )
        seen = watcher.look(frame, datetime.fromisoformat(row["captured_local"]), captured)
        readings.append(seen.reading)
        hits.update({hit.hit_id: hit for hit in seen.hits})
    return readings, list(hits.values())


def test_the_five_hits_of_a_fight_and_no_others() -> None:
    first = 110
    readings, hits = watch("s24-22", first, 209)
    assert [(hit.frame.frame_id, hit.hp_after, hit.damage) for hit in hits] == [
        (151, 2278, 29),
        (159, 2249, 29),
        (167, 2220, 29),
        (175, 2191, 29),
        (192, 2162, 29),
    ]
    assert all(hit.flash and hit.target_shown and hit.confidence > 0.9 for hit in hits)
    # The glow is up in files 136 to 195; the second look with it makes it a fight.
    fighting = [r.frame.frame_id for r in readings if r.situation is Situation.FIGHTING]
    assert fighting == list(range(137, 196))
    selected = [r.frame.frame_id for r in readings if r.situation is Situation.SELECTED]
    assert selected == [134, 135, 136]
    known = [r for r in readings[3:] if r.hp is not None and r.hp.known]
    assert len(known) == len(readings) - 3


def test_a_fight_without_a_baseline_still_shows_every_hit() -> None:
    """The attacker strikes in the fourth second, before there were three quiet ones."""
    readings, hits = watch("s20-04", 1, 50)
    assert [(hit.frame.frame_id, hit.damage) for hit in hits] == [
        (15, 33),
        (21, 33),
        (27, 33),
        (33, 33),
        (43, 166),
    ]
    assert all(hit.flash is None for hit in hits)
    # The glow comes a look before the target frame.
    glow = next(r for r in readings if r.glow >= 0.3)
    assert glow.frame.frame_id == 14
    assert glow.target is None
