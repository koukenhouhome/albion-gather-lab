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
from agl_agent.policy.pointer import Under
from agl_agent.state import ENGAGED, classify_frame, load_frame
from agl_agent.state.chat import ChatLine
from agl_contracts import (
    ClientPoint,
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


def test_a_lost_fight_is_fought_to_the_fall_and_waited_out() -> None:
    """Several creatures strike and nobody strikes back: from file 2252 the health falls, from 2398
    to 2470 the character lies on the ground, then it gets up and the cutthroat strikes again. The
    guard has no reason to end that, and the agent waits."""
    guard = FightGuard()
    whys: list[str] = []

    def watched() -> Iterator[Frame]:
        for frame in frames("i60/s11-01", 2370, 2500):
            engaged = ENGAGED in classify_frame(frame).states
            why = guard.look(frame, engaged, frame.meta.ts.monotonic_ns)
            if why is not None:
                whys.append(why)
            yield frame

    io = Recorded(watched())
    agent = DefendingAgent(FakeNodeDetector(), chat=lambda _: ChatLine.CLOSED)
    with pytest.raises(StopIteration):
        agent.run(io)
    assert whys == []
    assert io.falls == 1
    down = next(n for n, what in io.log if what == DefenceRule.KNOCKED_DOWN)
    assert down == pytest.approx(2397, abs=2)
    presses = [n for n, what in io.log if what.startswith("press")]
    assert not [n for n in presses if down <= n < 2485]
    assert [n for n in presses if n >= 2485], "struck back at after getting up"


class Recorded:
    """A `DefenceIO` that shows a recording and writes down what the agent wants to do."""

    def __init__(self, shown: Iterator[Frame]) -> None:
        self._shown = shown
        self.log: list[tuple[int, str]] = []
        self.falls = 0
        self._clock = SessionClock(lambda: 0)

    @property
    def clock(self) -> SessionClock:
        return self._clock

    def zone(self) -> str | None:
        return None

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

    def walk(
        self,
        look: Look,
        at: ClientPoint,
        decision: str,
        reason: str,
        expect: str,
        key: FightKey | None = None,
    ) -> bool:
        return True

    def press(
        self,
        look: Look,
        key: FightKey,
        decision: str,
        reason: str,
        expect: str,
        still: Callable[[Look], str | None],
        at: ClientPoint | None = None,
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

    def no_players(self) -> bool:
        return False

    def fell(self) -> None:
        self.falls += 1

    def point_at(self, look: Look, at: ClientPoint, reason: str) -> Under:
        raise AssertionError("no players: never said")

    def attack(
        self,
        look: Look,
        at: ClientPoint,
        decision: str,
        reason: str,
        expect: str,
        still: Callable[[Look], str | None],
    ) -> bool:
        raise AssertionError("no players: never said")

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
    assert [n for n in presses if n < 180] == pytest.approx([140], abs=1)  # one is enough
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
