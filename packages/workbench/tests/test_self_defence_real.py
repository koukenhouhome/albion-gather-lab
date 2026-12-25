"""Self-defence on recorded fights (Issue #140): the guard's own watch, and the agent from the first
strike back to gathering. Offline: the keys go to a list. Skipped where the recordings are not in
`AGL_DATA_ROOT` (CI).

The player in the recordings did not follow the rules, so this shows when the guard and the agent
act on real pictures, not how a fight led by them would end (#142).
"""

import csv
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from agl_agent.nodes.testing import FakeNodeDetector
from agl_agent.policy import DefenceRule, DefendingAgent, FightRule, Look, TargetVerdict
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

    def click(self, look: Look, at: ClientPoint, decision: str, reason: str, expect: str) -> bool:
        self._write(look, f"click {reason.split(':')[0]}")
        return True

    def press(self, look: Look, key: FightKey, decision: str, reason: str, expect: str) -> bool:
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


def test_the_agent_fights_goes_back_to_gathering_and_fights_again() -> None:
    """`i60/s14-01`: the player strikes a poacher (files 140 to 190), then an arsonist (199 to 236).
    The recorded player's hits stand in for the agent's."""
    io = Recorded(frames("i60/s14-01", 134, 202))
    agent = DefendingAgent(FakeNodeDetector(), chat=lambda _: ChatLine.CLOSED)
    with pytest.raises(StopIteration):  # the recording ends, not the run
        agent.run(io)

    starts = [number for number, what in io.log if what == FightRule.FIGHT_START]
    assert starts == pytest.approx([140, 199], abs=1)
    over = next(number for number, what in io.log if what == FightRule.FIGHT_OVER)
    assert over == pytest.approx(190, abs=1)
    presses = [number for number, what in io.log if what.startswith("press")]
    assert len([n for n in presses if n < over]) >= 5
    assert not [n for n in presses if over <= n < 199]  # nothing between the fights
    assert [n for n in presses if n >= 199]
    assert DefenceRule.ATTACK_LANDED in [what for _, what in io.log]
    assert not [what for _, what in io.log if what.startswith("click")]
