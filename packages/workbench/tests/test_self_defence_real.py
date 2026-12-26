"""Self-defence on recorded fights (Issue #140): the guard's own watch, and the agent from the first
strike back to gathering. Offline: the keys go to a list. Skipped where the recordings are not in
`AGL_DATA_ROOT` (CI).

The player in the recordings did not follow the rules, so this shows when the guard and the agent
act on real pictures, not how a fight led by them would end (#142).
"""

import csv
import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from agl_agent.nodes.testing import FakeNodeDetector
from agl_agent.policy import (
    Click,
    Clicked,
    DefenceRule,
    DefendingAgent,
    FightRule,
    Look,
    Rule,
    TargetVerdict,
)
from agl_agent.state import ENGAGED, classify_frame, load_frame
from agl_agent.state.chat import ChatLine
from agl_contracts import (
    DecisionKind,
    FightKey,
    FrameRef,
    HudReading,
    SessionClock,
    StateSnapshot,
    TargetStanding,
    Timestamp,
)
from agl_io.capture import Frame
from agl_workbench.self_defence import FightGuard

ROOT = os.environ.get("AGL_DATA_ROOT")


def frames(segment: str, first: int, last: int) -> Iterator[Frame]:
    """The segment's frames by file number, stamped with the time they were captured."""
    directory = Path(ROOT or ".") / "recordings" / segment
    if not ROOT or not (directory / "frames.csv").is_file():
        pytest.skip(f"recordings/{segment} is not in AGL_DATA_ROOT")
    with (directory / "frames.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))[first - 1 : last]
    for number, row in enumerate(rows, start=first):
        frame = load_frame(directory / row["file"], number)
        ts = Timestamp(monotonic_ns=int(row["monotonic_ns"]), session_ns=int(row["session_ns"]))
        yield Frame(meta=frame.meta.model_copy(update={"ts": ts}), pixels=frame.pixels)


def test_the_guard_ends_the_fight_the_player_was_losing() -> None:
    """Several creatures strike and nobody strikes back: from file 2252 the health falls to half in
    16.5 s, and 20 s later the character was dead (docs/trials/2026-12-25-fight-rules.md)."""
    guard = FightGuard()
    began = None
    for frame in frames("i60/s11-01", 2246, 2335):
        engaged = ENGAGED in classify_frame(frame).states
        now = frame.meta.ts.monotonic_ns
        if engaged and began is None:
            began = now
        why = guard.look(frame, engaged, now)
        if why is not None:
            assert why == "health 1137/2305 is below 50%"
            assert began is not None
            assert (now - began) / 1e9 == pytest.approx(16.5, abs=1.0)
            return
    pytest.fail("the guard never ended the fight")


class Recorded:
    """A `DefenceIO` that shows a recording and writes down what the agent wants to do."""

    def __init__(self, shown: Iterator[Frame]) -> None:
        self._shown = shown
        self.log: list[tuple[int, str]] = []
        self._clock = SessionClock(lambda: 0)

    @property
    def clock(self) -> SessionClock:
        return self._clock

    def take_input(self) -> None:
        pass

    def look(self) -> Look:
        frame = next(self._shown)
        seen = classify_frame(frame)
        snapshot = StateSnapshot(
            snapshot_id=f"r/{frame.meta.frame_id}",
            run_id="r",
            ts=frame.meta.ts,
            tree_version=1,
            frame=frame.meta.ref,
            path=seen.path,
            elements=seen.elements,
        )
        return Look(snapshot, frame)

    def _write(self, look: Look, what: str) -> None:
        assert look.frame is not None
        self.log.append((look.frame.meta.frame_id, what))

    def click(self, look: Look, click: Click) -> Clicked:
        self._write(look, f"click {click.reason.split(':')[0]}")
        return Clicked.SENT

    def press(
        self,
        look: Look,
        key: FightKey,
        decision: str,
        reason: str,
        expect: str,
        still: Callable[[Look], str | None],
    ) -> bool:
        if still(look) is not None:
            return False
        self._write(look, f"press {key}")
        return True

    def record(
        self,
        look: Look,
        kind: DecisionKind,
        decision: str,
        reason: str,
        frames: tuple[FrameRef, ...],
        expect: str | None,
    ) -> None:
        self._write(look, reason.split(":")[0])

    def target(self, frame: Frame, reading: HudReading) -> TargetVerdict:
        return TargetVerdict(TargetStanding.CONFIRMED)

    def map_allowed(self) -> bool:
        return True

    def wait(self, seconds: float) -> None:
        pass


def replayed(segment: str, first: int, last: int) -> tuple[list[tuple[int, str]], DefendingAgent]:
    """What the agent wanted to do, by file number; the recorded player's hits stand in for its."""
    io = Recorded(frames(segment, first, last))
    agent = DefendingAgent(FakeNodeDetector(), chat=lambda _: ChatLine.CLOSED)
    with pytest.raises(StopIteration):  # the recording ends, not the run
        agent.run(io)
    assert not [what for _, what in io.log if what.startswith("click")]
    return io.log, agent


def test_the_agent_fights_the_next_creature_in_the_same_fight() -> None:
    """`i60/s14-01`: the player strikes a poacher (files 140 to 179), then an arsonist (from 199).
    Only 1.9 s lie between them, so it is one fight (#139), which counts as two."""
    log, agent = replayed("i60/s14-01", 134, 202)
    starts = [number for number, what in log if what == FightRule.FIGHT_START]
    assert starts == pytest.approx([140, 199], abs=1)
    assert FightRule.FIGHT_OVER not in [what for _, what in log]
    presses = [number for number, what in log if what.startswith("press")]
    assert len([n for n in presses if n < 180]) >= 5
    assert not [n for n in presses if 180 <= n < 199]  # nobody there to strike
    assert [n for n in presses if n >= 199]
    assert DefenceRule.ATTACK_LANDED in [what for _, what in log]
    assert agent.defence.fights == 2


def test_the_agent_goes_back_to_gathering_after_a_fight() -> None:
    """`i60/s14-01`, the fight with the impala (files 243 to 300)."""
    log, agent = replayed("i60/s14-01", 238, 315)
    rules = [what for _, what in log]
    over = rules.index(FightRule.FIGHT_OVER)
    assert log[over][0] == pytest.approx(301, abs=1)
    assert rules[over + 1 : over + 3] == [DefenceRule.RESUME_GATHERING, Rule.WAIT_GATHERING]
    assert not [number for number, what in log if what.startswith("press") and number >= 300]
    assert agent.defence.fights == 1
