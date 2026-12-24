"""Which side to go round first, and where to step aside, on real pictures (Issue #113, criteria 5
and 6).

The machine is shown one real frame twice: it clicks a made-up node, does not get anywhere, and
picks a side by what the frame shows. The nodes are made up because the question is the way round,
not the detection, so the detect group is not needed. Skipped where the pictures are not in
`AGL_DATA_ROOT` (CI).

- `STUCK`: where the character really was stuck, with the side that really led round.
- `TUNED` and `HELD_OUT`: frames with an obstacle near the character, labelled by eye before
  their likenesses were computed (docs/trials/2026-12-25-ground-likeness.md has the rules). For
  targets 300 px away, the two detour points are 212 px from the character, 45 degrees to either
  side of the way, so sixteen labelled places a frame cover sixteen directions. The reference
  behind the character was chosen on `TUNED`; `HELD_OUT` was scored after that. The margin went
  from 0.1 to 0.05 later, for `STUCK`'s second frame (0.38 against 0.45).
"""

import math
import os
from collections import Counter
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Final

import pytest

from agl_agent.policy import Click, GatherMachine, Rule, Shift, Side, Sight, Step, likeness
from agl_agent.state import CLIENT_LAYER, GAME_LAYER, IN_GAME, OPERABLE, VISIBLE, WINDOW_LAYER
from agl_agent.state import load_frame as read_frame
from agl_contracts import (
    ClientBox,
    DetectedNode,
    LayerResult,
    NodeObservations,
    StateSnapshot,
    Timestamp,
)
from agl_io.capture import Frame

RUN = "frames/20261224-082518-9ad6"
"""The rule agent's first run in the game (docs/trials/2026-12-24-rule-agent-first-run.md)."""
S11 = "recordings/i60/s11-01/20261220"
S14_01 = "recordings/i60/s14-01/20261221"
S14_04 = "recordings/i60/s14-04/20261221"

STUCK: Final = (
    (f"{RUN}/f31016.png", (1147, 341), Side.RIGHT),
    (f"{RUN}/f31270.png", (1222, 411), Side.RIGHT),
    ("recordings/i46/s4-02/20261220-000500-171-s4-02-0066.png", (652, 648), Side.RIGHT),
)
"""(picture, the target's client position, the side that led round). In the first two, one boulder
on sand, the rule agent was stuck; the targets are worked out from its detour points in the run's
decision log. In the third, a pale rock beside a cliff in another zone, the user got stuck on
purpose and then walked round (that recording's NOTES.md); the target is the node in the picture."""

type Labels = tuple[str, str, tuple[int, ...]]
"""(picture, the sixteen places, the directions in which an obstacle blocks the way). Place k is
22.5 * k degrees clockwise on screen from the right: G at least about 80 % ground, O at most about
half, M in between."""

TUNED: Final[tuple[Labels, ...]] = (
    (f"{RUN}/f31016.png", "GGMGGGMGMMGMOMMO", (12, 13, 14, 15, 0)),
    ("recordings/i106/s20-01/s20-01-00001.png", "GGMOGGGGMOOGGGGG", (7, 8, 9, 10)),
    ("recordings/i106/s24-01/s24-01-00001.png", "MGGGGOOOMMMGGOOO", (13, 14, 15, 0, 5, 6, 7)),
    (
        "recordings/i46/s4-02/20261220-000500-171-s4-02-0066.png",
        "OOOOOOOGGGGGGMMG",
        (0, 1, 2, 3, 4, 5, 6, 7, 8),
    ),
    (f"{S14_01}-224011-373-s14-01-0300.png", "GGGMGGOOOMMGGGGG", (5, 6, 7, 8)),
    (f"{S14_04}-232956-376-s14-04-0240.png", "OOOGGOGGGGGGGGMO", (15, 0, 1, 2)),
    (f"{S11}-170232-223-s11-01-3320.png", "GMOOOOOGGGGGGGGG", (2, 3, 4, 5, 6)),
    (f"{S11}-171112-473-s11-01-5401.png", "GMOOOGGGGMMMOMGG", (2, 3, 4, 12)),
    ("recordings/i106/s24-22/s24-22-00001.png", "GGGGGGOOOOGGGMOO", (14, 15, 6, 7, 8, 9)),
    (f"{S11}-170407-473-s11-01-3701.png", "OMOMGGGGGGGOOMGO", (0, 1, 2, 11, 12, 15)),
    (f"{S11}-170149-723-s11-01-3150.png", "GMOOOOOMGGGMOGGG", (0, 1, 2, 3, 4, 5, 6, 12, 15)),
)
HELD_OUT: Final[tuple[Labels, ...]] = (
    (f"{S14_04}-232938-876-s14-04-0170.png", "GGMOOOOOGGMMMGGM", (3, 4, 5, 6, 7)),
    (f"{S14_04}-233016-377-s14-04-0320.png", "GOOOOOGGMOMGMGGG", (1, 2, 3, 4, 5, 9)),
    (f"{S14_01}-224039-599-s14-01-0500.png", "GOOOOOOGGGGGMGGO", (1, 2, 3, 4, 5, 6)),
    (
        "recordings/i46/s4-01/20261220-000059-346-s4-01-0080.png",
        "GGGGGGGGGGMOOOOO",
        (11, 12, 13, 14, 15),
    ),
    (f"{S14_04}-233036-376-s14-04-0400.png", "GGGGGGOOMGGGGGMM", (6, 7)),
    (
        "recordings/i60/s14-03/20261221-232337-409-s14-03-0720.png",
        "GMOOOOMGGGGGGGGG",
        (1, 2, 3, 4, 5),
    ),
    (f"{S14_04}-233051-377-s14-04-0460.png", "GGGGGMOOMGMOOMOO", (6, 7, 8, 9, 14, 15)),
    (
        "recordings/i46/s8-07/20261220-014926-854-s8-07-0001.png",
        "GGGGOMGOMGGGGGGG",
        (4, 5, 7),
    ),
)
TARGET_PX: Final = 300.0
"""Far enough for the detour points to lie on the labelled ring: 150 px on, 150 px to the side."""


@cache
def frame_at(path: str) -> Frame:
    root = os.environ.get("AGL_DATA_ROOT")
    if not root or not (Path(root) / path).is_file():
        pytest.skip(f"{path} is not in AGL_DATA_ROOT")
    return read_frame(Path(root) / path, 1)


def look(machine: GatherMachine, frame: Frame, at_s: float, *targets: tuple[float, float]) -> Step:
    """One step of the machine on `frame`, with live nodes at `targets`, as the loop does it."""
    layers = ((WINDOW_LAYER, VISIBLE), (CLIENT_LAYER, IN_GAME), (GAME_LAYER, OPERABLE))
    ts = Timestamp(monotonic_ns=round(at_s * 1e9), session_ns=round(at_s * 1e9))
    snapshot = StateSnapshot(
        snapshot_id="real/1",
        run_id="real",
        ts=ts,
        tree_version=9,
        frame=frame.meta.ref,
        path=tuple(LayerResult(layer=n, matched=(s,), state=s, confidence=1.0) for n, s in layers),
        elements=(),
    )
    nodes = NodeObservations(
        ts=ts,
        frame=frame.meta.ref,
        width=1920,
        height=1080,
        model="made_up",
        model_version="1",
        min_confidence=0.25,
        inference_ms=0.0,
        nodes=tuple(
            DetectedNode(
                label="ore_t3_tin_available",
                box=ClientBox(x1=x - 23, y1=y - 27, x2=x + 23, y2=y + 27),
                confidence=0.9,
            )
            for x, y in targets
        ),
    )
    sight = Sight(snapshot, nodes, new_frame=True, shift=Shift(0, 0))
    query = machine.ground_query(sight)
    if query is not None:
        sight = replace(sight, ground=likeness(frame.pixels, query))
    return machine.step(sight)


def first_detour(frame: Frame, target: tuple[float, float]) -> Click:
    """The first detour when the character stands still on `frame` on its way to `target`."""
    machine = GatherMachine(Timestamp(monotonic_ns=0, session_ns=0))
    look(machine, frame, 0, target)
    (decision,) = look(machine, frame, 5, target).decisions
    assert isinstance(decision, Click)
    return decision


def side_of(click: Click) -> Side:
    return Side.RIGHT if click.reason.startswith(f"{Rule.DETOUR_RIGHT}:") else Side.LEFT


@pytest.mark.parametrize(("path", "target", "side"), STUCK)
def test_the_side_that_really_led_round_comes_first(
    path: str, target: tuple[int, int], side: Side
) -> None:
    click = first_detour(frame_at(path), target)
    assert side_of(click) is side
    assert "looks more like ground" in click.reason


@pytest.mark.parametrize(
    ("path", "at"), [(f"{RUN}/f7131.png", (854, 576)), (f"{RUN}/f18917.png", (960, 620))]
)
def test_the_step_aside_goes_to_open_sand(path: str, at: tuple[int, int]) -> None:
    # In both, the name plate hides a node (0.04 and 0.41); a cliff is to the left in the second.
    machine = GatherMachine(Timestamp(monotonic_ns=0, session_ns=0))
    frame = frame_at(path)
    decisions = [d for i in range(4) for d in look(machine, frame, i).decisions]
    assert isinstance(decisions[-1], Click)
    assert decisions[-1].reason.startswith(f"{Rule.STEP_ASIDE}: ")
    assert (decisions[-1].at.x, decisions[-1].at.y) == at


def score(labels: tuple[Labels, ...]) -> Counter[str]:
    """Over the blocked directions with one detour point on ground and the other on something
    else: was the ground side picked (`right`), the other (`wrong`), or neither (`undecided`)?"""
    counts: Counter[str] = Counter()
    for path, places, blocked in labels:
        for k in blocked:
            left, right = places[(k - 2) % 16], places[(k + 2) % 16]
            if {left, right} != {"G", "O"}:
                continue
            angle = math.radians(22.5 * k)
            target = (960 + TARGET_PX * math.cos(angle), 470 + TARGET_PX * math.sin(angle))
            click = first_detour(frame_at(path), target)
            if "look about the same" in click.reason:
                outcome = "undecided"
            else:
                outcome = (
                    "right"
                    if side_of(click) is (Side.LEFT if left == "G" else Side.RIGHT)
                    else "wrong"
                )
            counts[outcome] += 1
    return counts


def test_the_likeness_on_labelled_places() -> None:
    assert score(TUNED) == {"right": 23, "wrong": 4, "undecided": 4}
    assert score(HELD_OUT) == {"right": 16, "wrong": 1, "undecided": 1}
