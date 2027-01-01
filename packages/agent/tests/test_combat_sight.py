"""From a whole drawn frame to readings, and to what the state tree and the rule agent make of it
(Issues #134 and #135). Real frames: `test_combat_real.py`."""

from datetime import UTC, datetime

import numpy as np
import pytest

from agl_agent.policy import GatherMachine
from agl_agent.policy.machine import Note, Rule, Sight
from agl_agent.state import ENGAGED, FIGHTING, GAME_TREE, SELECTED, classify_frame
from agl_agent.state.combat import CombatWatcher, look_at_hud
from agl_agent.state.combat.gauge import MAXIMUM_LOOKS, judge
from agl_agent.state.combat.testing import SAND, draw_hud
from agl_contracts import (
    ClientGeometry,
    DecisionKind,
    ScreenPoint,
    Situation,
    StateSnapshot,
    Timestamp,
)
from agl_io.capture import Frame, Pixels
from agl_io.testing import GEOMETRY, make_frame

WALL = datetime(2026, 12, 25, 1, 0, tzinfo=UTC)
LOOK_NS = 50_000_000


def frame(image: Pixels, number: int = 1) -> Frame:
    return make_frame(number, 1_000_000_000 + number * LOOK_NS, GEOMETRY, image)


def test_everything_is_read_off_one_frame() -> None:
    sight = look_at_hud(frame(draw_hud(hp="2278/2307", glow=True, target_hp="95/171")))
    assert sight is not None
    assert sight.glows
    assert (judge(sight.hp).current, judge(sight.hp).maximum) == (2278, 2307)
    assert (judge(sight.mp).current, judge(sight.mp).maximum) == (352, 352)
    assert sight.target is not None
    assert (judge(sight.target.hp).current, judge(sight.target.hp).maximum) == (95, 171)
    assert judge(sight.target.mp).current == 71
    assert sight.target.level == 3


@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_the_known_levels(level: int) -> None:
    sight = look_at_hud(frame(draw_hud(target_hp="171/171", level=level)))
    assert sight is not None
    assert sight.target is not None
    assert (sight.target.level, sight.target.level_likeness) == (level, 1.0)


def test_an_unknown_numeral_is_no_level() -> None:
    sight = look_at_hud(frame(draw_hud(target_hp="171/171", level=None)))
    assert sight is not None
    assert sight.target is not None
    assert (sight.target.level, sight.target.level_likeness) == (None, 0.0)


def test_without_the_name_plate_or_at_another_size_nothing_is_read() -> None:
    dark = draw_hud()
    dark[..., :3] //= 2  # a map is open: the HUD is dimmed
    assert look_at_hud(frame(dark)) is None
    small = ClientGeometry(origin=ScreenPoint(x=0, y=0), width=1280, height=720)
    pixels = np.zeros((720, 1280, 4), dtype=np.uint8)
    assert look_at_hud(make_frame(1, 1, small, pixels)) is None


def test_sand_where_the_portrait_will_be_does_not_glow() -> None:
    sight = look_at_hud(frame(draw_hud(portrait=False, ground=SAND)))
    assert sight is not None
    assert not sight.glows


def test_the_watcher_follows_a_fight_from_frame_to_frame() -> None:
    watcher = CombatWatcher("run")
    baseline = None
    number = 0
    for _ in range(70):  # three and a half quiet seconds
        number += 1
        seen = watcher.look(frame(draw_hud(), number), WALL)
        baseline = seen.baseline or baseline
        assert not seen.hits
    assert baseline is not None
    assert baseline.new
    assert watcher.avatar is baseline.baseline
    situations: list[Situation | None] = []
    for _ in range(MAXIMUM_LOOKS):
        number += 1
        seen = watcher.look(frame(draw_hud(glow=True, target_hp="171/171"), number), WALL)
        situations.append(seen.reading.situation)
    assert situations[-1] is Situation.FIGHTING
    number += 1
    struck = draw_hud(hp="2278/2307", glow=True, red=True, target_hp="171/171")
    seen = watcher.look(frame(struck, number), WALL)
    (hit,) = seen.hits
    assert (hit.damage, hit.flash, hit.frame.frame_id) == (29, True, number)
    assert seen.reading.read_ms > 0


@pytest.mark.parametrize(
    ("image", "state", "why"),
    [
        (draw_hud(target_hp="171/171"), SELECTED, "a target plate is up without the combat glow"),
        (
            draw_hud(target_hp="171/171", glow=True),
            FIGHTING,
            "the combat glow and a target plate are up",
        ),
        (draw_hud(glow=True), FIGHTING, "the combat glow is up without a target plate"),
    ],
    ids=["selected", "fighting", "fighting-without-target"],
)
def test_the_rule_agent_hands_back_whichever_it_is(image: Pixels, state: str, why: str) -> None:
    """The combat layer below `engaged` changes nothing for v0.2: selected or fighting, the agent
    stops and hands back (Issue #134). The reason says which sign it saw (#139)."""
    seen = frame(image)
    result = classify_frame(seen)
    assert result.states[-2:] == (ENGAGED, state)
    ts = Timestamp(monotonic_ns=2_000_000_000, session_ns=1_000_000_000)
    snapshot = StateSnapshot(
        snapshot_id="run/0",
        run_id="run",
        ts=ts,
        tree_version=GAME_TREE.version,
        frame=seen.meta.ref,
        path=result.path,
        elements=result.elements,
    )
    step = GatherMachine(ts).step(Sight(snapshot, None, True, None))
    assert step.finish
    (note,) = step.decisions
    assert isinstance(note, Note)
    assert note.kind is DecisionKind.HAND_BACK
    assert note.reason.startswith(f"{Rule.ENGAGED}: {why}")
