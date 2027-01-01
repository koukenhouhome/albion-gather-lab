"""Shadow mode of the counterattack rules: what they would do while the player fights (Issue #139).

`FightShadow` runs `agl_agent.policy.FightMachine` on every look of the fast look
(`agl_workbench.combat`), whoever is playing, and writes down what the rules would press and when
they would stop. Next to it, it writes down what the player did, told from the bars alone: energy
that falls is a skill, health the target loses is a strike.

**It cannot send input.** It is given no controller, no lease, no agent port and no workbench, it
imports nothing of `agl_io.input` (checked by import-linter), and a decision here is a line in a
file. Pressing keys is #140 and will not go through this module.

The records go to `<directory>/fights-YYYYMMDD.jsonl` (local date), away from the decision log: they
have no intent, so mixed in they would only confuse `agl_workbench.reconcile`. Writing happens on a
thread of its own with a short queue, so a busy disk never holds up the fast look; what does not fit
is dropped and shows as a problem. `agl_workbench.fight_report` turns the file into a table.

Two questions are answered from outside, and until they are, the answers are the safe ones: no
target is confirmed (#127) and no map is allowed (#92).
"""

import datetime
import queue
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from agl_agent.policy import (
    UNKNOWN_TARGET,
    FightMachine,
    FightMode,
    FightNote,
    FightParams,
    FightRule,
    FightSight,
    MapCheck,
    TargetCheck,
    TargetVerdict,
    aim_at,
    drop_on,
    nothing_confirmed,
    nowhere_allowed,
    target_stands,
)
from agl_agent.state.combat import Skill, SkillBar, SkillBarLook
from agl_contracts import (
    FightAct,
    FightActKind,
    FightDecision,
    FrameRef,
    Gauge,
    HudReading,
    Situation,
    dump_record,
)
from agl_io.capture import Frame, Pixels
from agl_workbench.decisions import check_tail

LEAST_ENERGY: Final = 3
"""Energy that falls by less than this is no skill: the cheapest known one costs 8, and in a fight
about 6 a second come back (`recordings/i60/s14-01`)."""
QUEUE_LENGTH: Final = 200
"""Batches of records waiting to be written; a fight makes two or three a second."""

type FightRecord = FightDecision | FightAct


def path_for(directory: Path, day: datetime.date) -> Path:
    """The file of `day` in `directory`."""
    return directory / f"fights-{day:%Y%m%d}.jsonl"


class FightLog:
    """Appends records to the day's file without making the caller wait."""

    def __init__(self, directory: Path, *, background: bool = True) -> None:
        """Without `background` records are written before `append` returns (tests)."""
        self._directory = directory
        self._background = background
        self._queue: queue.Queue[tuple[FightRecord, ...] | None] = queue.Queue(QUEUE_LENGTH)
        self._thread: threading.Thread | None = None
        self._failure: str | None = None
        """The last failure to write; None once a write works again."""
        self._dropped = 0
        """Records that did not fit into the queue. Only the caller of `append` counts."""

    @property
    def problem(self) -> str | None:
        """Why records are missing. Dropped ones stay missing, so they show until the run ends."""
        if self._failure is None and self._dropped:
            return f"the queue was full: {self._dropped} records were dropped in this run"
        return self._failure

    def append(self, records: Sequence[FightRecord]) -> None:
        """Never waits and never raises."""
        if not self._background:
            self._write(tuple(records))
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="agl-fight-log", daemon=True)
            self._thread.start()
        try:
            self._queue.put_nowait(tuple(records))
        except queue.Full:
            if not self._dropped:
                print(
                    "warning: the queue of fight records is full, records are dropped",
                    file=sys.stderr,
                    flush=True,
                )
            self._dropped += len(records)

    def close(self, timeout_s: float = 5.0) -> None:
        """Write what is waiting, then stop."""
        thread = self._thread
        if thread is None:
            return
        try:
            self._queue.put(None, timeout=timeout_s)
        except queue.Full:
            return  # the disk hangs; the thread is a daemon
        thread.join(timeout=timeout_s)

    def _loop(self) -> None:
        while (records := self._queue.get()) is not None:
            self._write(records)

    def _write(self, records: tuple[FightRecord, ...]) -> None:
        try:
            self._directory.mkdir(parents=True, exist_ok=True)
            for record in records:
                path = path_for(self._directory, record.captured_at.astimezone().date())
                check_tail(path)
                with path.open("ab") as file:
                    file.write((dump_record(record) + "\n").encode("utf-8"))
        except OSError as error:
            self._report(f"the fight records were not written: {error}")
        else:
            self._failure = None

    def _report(self, problem: str) -> None:
        if problem != self._failure:
            print(f"warning: {problem}", file=sys.stderr, flush=True)
        self._failure = problem


@dataclass(frozen=True, slots=True)
class Act:
    kind: FightActKind
    amount: int
    before: FrameRef


class PlayerActs:
    """Tells what the player did from one look to the next."""

    def __init__(self) -> None:
        self._energy: tuple[Gauge, FrameRef] | None = None
        self._target: tuple[Gauge, FrameRef] | None = None

    def look(self, reading: HudReading) -> tuple[Act, ...]:
        acts: list[Act] = []
        spent = _fallen(self._energy, reading.mp)
        if self._energy is not None and spent >= LEAST_ENERGY:
            acts.append(Act(FightActKind.SKILL, spent, self._energy[1]))
        if reading.mp is not None and reading.mp.known:
            self._energy = (reading.mp, reading.frame)
        target = None if reading.target is None else reading.target.hp
        lost = _fallen(self._target, target)
        if self._target is not None and lost > 0:
            acts.append(Act(FightActKind.TARGET_HURT, lost, self._target[1]))
        if target is not None and target.known:
            self._target = (target, reading.frame)
        elif target is None and reading.situation is not Situation.FIGHTING:
            self._target = None  # in a fight the frame may blink; outside one it is another target
        return tuple(acts)


def _fallen(before: tuple[Gauge, FrameRef] | None, now: Gauge | None) -> int:
    """How much a bar lost; 0 when it cannot be told or the maximum changed."""
    if before is None or now is None or before[0].maximum != now.maximum:
        return 0
    if before[0].current is None or now.current is None:
        return 0
    return max(0, before[0].current - now.current)


@dataclass(frozen=True, slots=True)
class ShadowView:
    """For a page."""

    mode: FightMode
    fights: int
    """Since the workbench started."""
    last: FightDecision | None
    problem: str | None
    bar: SkillBarLook = field(default_factory=SkillBarLook)
    """The skill icons at the last look."""


class FightShadow:
    """The rules on every look, and what they and the player did. One thread calls `look`."""

    def __init__(
        self,
        run_id: str,
        log: FightLog | None = None,
        *,
        target: TargetCheck = nothing_confirmed,
        map_allowed: MapCheck = nowhere_allowed,
        no_players: MapCheck = nowhere_allowed,
        params: FightParams | None = None,
        save_frame: Callable[[Frame], None] | None = None,
    ) -> None:
        """`no_players`, whether no player can be attacked here, only decides about W: the target
        has to be a confirmed one all the same. All three answer from memory at once (they are
        asked 20 times a second in a fight). `save_frame` keeps the frames a fight starts and
        stops on; it must not wait either."""
        self._run_id = run_id
        self._log = log
        self._target = target
        self._map_allowed = map_allowed
        self._no_players = no_players
        self._save_frame = save_frame
        self._machine = FightMachine(params)
        self._bar = SkillBar()
        self._acts = PlayerActs()
        self._lock = threading.Lock()
        self._last: FightDecision | None = None
        self._seen = SkillBarLook()
        self._icons: Mapping[Skill, Pixels] = {}
        self._problem: str | None = None

    @property
    def params(self) -> FightParams:
        """The settings the rules run with."""
        return self._machine.params

    @property
    def icons(self) -> Mapping[Skill, Pixels]:
        """The skills at rest as learned so far, for an agent that starts."""
        with self._lock:
            return self._icons

    def look(self, frame: Frame, reading: HudReading, wall: datetime.datetime) -> None:
        """Take in the fast look's newest reading. Never raises: watching must not break the look
        the live page shows."""
        try:
            self.step(frame, reading, wall)
        except Exception as error:
            problem = f"{type(error).__name__}: {error}"
            if problem != self._problem:
                print(f"warning: the fight shadow failed: {problem}", file=sys.stderr, flush=True)
            self._problem = problem
        else:
            self._problem = None

    def step(
        self, frame: Frame, reading: HudReading, wall: datetime.datetime
    ) -> tuple[FightRecord, ...]:
        """One look; returns what was written down."""
        bar = self._bar.look(frame, reading)
        with self._lock:
            self._seen, self._icons = bar, self._bar.rest
        records = self.judge(reading, bar, wall, frame)
        if not records:
            return ()
        if self._log is not None:
            self._log.append(records)
        turns = (r for r in records if isinstance(r, FightDecision))
        if self._save_frame is not None and any(
            r.stops or r.rule == FightRule.FIGHT_START for r in turns
        ):
            self._save_frame(frame)
        return records

    def judge(
        self,
        reading: HudReading,
        bar: SkillBarLook,
        wall: datetime.datetime,
        frame: Frame | None = None,
    ) -> tuple[FightRecord, ...]:
        """The rules and the player's acts on one look; a recorded one may come without `frame`."""
        machine = self._machine
        fighting = machine.mode is not FightMode.IDLE
        acts = self._acts.look(reading)
        for act in acts:
            if act.kind is FightActKind.SKILL:
                machine.attacked()  # the player's attacks stand in for the ones nobody sends
        verdict, allowed = UNKNOWN_TARGET, False
        if fighting or reading.situation is Situation.FIGHTING:
            allowed = self._map_allowed()
            if reading.target is not None:
                verdict = self._target(frame, reading)
        aim = place = None
        if frame is not None and allowed and self._no_players():
            creature = target_stands(frame.pixels, reading, bar, machine.placed)
            aim = None if creature is None else aim_at(creature)
            place = None if creature is None else drop_on(creature)
        notes = machine.step(
            FightSight(reading, verdict, allowed, busy=bar.busy, skills=bar, aim=aim, place=place)
        )
        if not fighting and machine.mode is FightMode.IDLE:
            return ()
        records: list[FightRecord] = [
            FightAct(
                run_id=self._run_id,
                fight=machine.fights,
                captured_at=wall,
                kind=act.kind,
                amount=act.amount,
                before_frame=act.before,
                reading=reading,
            )
            for act in acts
        ]
        decisions = [self._decision(note, reading, verdict, bar, wall) for note in notes]
        if decisions:
            with self._lock:
                self._last = decisions[-1]
        return (*records, *decisions)

    def _decision(
        self,
        note: FightNote,
        reading: HudReading,
        verdict: TargetVerdict,
        bar: SkillBarLook,
        wall: datetime.datetime,
    ) -> FightDecision:
        shown = reading.target is not None
        return FightDecision(
            run_id=self._run_id,
            fight=self._machine.fights,
            captured_at=wall,
            rule=note.rule,
            key=note.key,
            stops=note.stops,
            reason=note.reason,
            standing=verdict.standing if shown else None,
            target_name=verdict.name if shown else None,
            q_ready=bar.q_ready,
            reading=reading,
        )

    def view(self) -> ShadowView:
        with self._lock:
            last, bar = self._last, self._seen
        problem = self._problem or (None if self._log is None else self._log.problem)
        return ShadowView(self._machine.mode, self._machine.fights, last, problem, bar)

    def close(self) -> None:
        """Write what is waiting."""
        if self._log is not None:
            self._log.close()
