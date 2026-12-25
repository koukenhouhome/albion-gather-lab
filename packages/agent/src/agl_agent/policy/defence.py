"""Striking back in the middle of a gathering run, and going back to gathering (Issue #140).

    gather --target frame or glow--> hold --in a fight--> fight --fight_over--> settle --> gather
    hold --`hold_s` without a fight (selected_only)--> hand_back
    fight --a stop condition, blocked, keys refused, too many fights--> hand_back
    settle --the picture does not come to rest (not_settled)--> hand_back

`FightMachine` (#139) says when to strike and when to stop. `Defence` adds what a run needs around
it, as plain logic over looks:

- **Gathering stands still** from the first look with a target frame or a glow until the picture has
  settled after the fight. A click is one short action, so none is left waiting then.
- **What stops a key press**: anything the skill bar reports, a chat line that is not known to be
  closed, a picture the tree does not know, a creature that cannot strike. While one lasts nothing
  is pressed, and after `blocked_s` the agent hands back instead of standing there being hit.
- **A creature that cannot strike**: the target frame does not always show the attacker
  (`recordings/i60/s14-04` files 902 to 914: an arsonist strikes, the frame shows a groundhog for 3
  s). One whose energy has a maximum of 0, so far only the groundhog, is waited out for `harmless_s`
  (user, 2026-12-25). Which of two creatures that both strike is doing it cannot be told: the one in
  the frame is struck.
- **What came of each attack** goes into the decision log.
- **Going back**: at rest, the node that was being gathered comes first if a live one is seen where
  it should be, else the nearest. Clicks go to nodes detected now, never to a remembered place.
  Health is not waited for (user, 2026-12-25).

`DefendingAgent` runs it with the gathering rules. It reads the bars and the skill icons itself, on
the frames it decides on; the workbench's guard reads its own (ADR 0012, decision 3).

Whether any of this may run is not decided here: `agl_workbench.self_defence`.
"""

from __future__ import annotations

import datetime
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Final, Protocol

from agl_agent.nodes import NodeDetector
from agl_agent.policy.fight import (
    UNKNOWN_TARGET,
    Errand,
    FightMachine,
    FightMode,
    FightNote,
    FightParams,
    FightRule,
    FightSight,
    TargetVerdict,
)
from agl_agent.policy.loop import TICK_S, AgentIO, Look, View, gather_step, record
from agl_agent.policy.machine import GatherMachine, GatherParams, Mode, Note, Sight, Step
from agl_agent.policy.motion import Shift, WorldPoint
from agl_agent.state import ENGAGED, GATHERING, OPERABLE
from agl_agent.state.chat import ChatCheck, ChatLine, chat_line
from agl_agent.state.combat import CombatWatcher, SkillBar
from agl_agent.watchdog import transition_cause
from agl_contracts import (
    DecisionKind,
    FightKey,
    Gauge,
    HudReading,
    Situation,
    StateSnapshot,
    Timestamp,
)
from agl_io.capture import Frame

FIGHT_TICK_S: Final = 0.1
"""How often the agent looks while gathering stands still."""


class DefenceRule(StrEnum):
    """The names of the rules added here, which the decision records carry like the others."""

    SELECTED_ONLY = "selected_only"
    FIGHT_BLOCKED = "fight_blocked"
    KEYS_REFUSED = "keys_refused"
    TOO_MANY_FIGHTS = "too_many_fights"
    ATTACK_LANDED = "attack_landed"
    ATTACK_UNSEEN = "attack_unseen"
    RESUME_GATHERING = "resume_gathering"
    NOT_SETTLED = "not_settled"
    CLICK_UNFINISHED_NODE = "click_unfinished_node"


@dataclass(frozen=True, slots=True)
class DefenceParams:
    fight: FightParams = field(default_factory=FightParams)
    hold_s: float = 2.0
    """A target frame without a glow for this long: nobody attacks, so it is not self-defence."""
    blocked_s: float = 2.0
    harmless_s: float = 4.0
    max_fights: int = 10
    """Fights in one run, one more for every further creature in one of them; the next ends it."""
    max_refused_keys: int = 3
    effect_s: float = 1.5
    """An attack shows on the target 0.6 to 1.4 s after the key (docs/game/combat.md)."""
    settle_looks: int = 3
    """This many new frames in a row without movement: the picture is at rest."""
    settle_px: float = 2.0
    settle_timeout_s: float = 10.0

    def __post_init__(self) -> None:
        times = (
            self.hold_s,
            self.blocked_s,
            self.harmless_s,
            self.effect_s,
            self.settle_px,
            self.settle_timeout_s,
        )
        if any(value <= 0 for value in times):
            raise ValueError("times and distances must be positive")
        if min(self.max_fights, self.max_refused_keys, self.settle_looks) < 1:
            raise ValueError("counts must be at least 1")


@dataclass(frozen=True, slots=True)
class Press:
    """Press a key."""

    key: FightKey
    decision: str
    reason: str
    expect: str


@dataclass(frozen=True, slots=True)
class Turn:
    """What one look leads to. While `holds`, gathering does nothing."""

    holds: bool = False
    decisions: tuple[Note | Press, ...] = ()
    """At most one key press, always last."""
    finish: bool = False
    resumes: bool = False
    """Gathering starts again, on this very look."""


@dataclass(frozen=True, slots=True)
class DefenceSight:
    """What one new frame shows. The defaults are what an unanswered question must read as."""

    snapshot: StateSnapshot
    reading: HudReading
    target: TargetVerdict = UNKNOWN_TARGET
    map_allowed: bool = False
    q_ready: bool | None = None
    busy: str | None = None
    """What the skill bar says is in the way of a key press."""
    chat: ChatLine = ChatLine.UNKNOWN
    shift: Shift | None = None
    errand: Errand | None = None


class DefenceMode(StrEnum):
    GATHER = "gather"
    """Gathering's business."""
    HOLD = "hold"
    FIGHT = "fight"
    SETTLE = "settle"
    FINISHED = "finished"


@dataclass(slots=True)
class _Blow:
    """An attack that went out and has not shown yet."""

    key: FightKey
    at_ns: int
    target: Gauge | None
    energy: int | None


class Defence:
    """One step per new frame. Not thread safe: one loop owns it."""

    def __init__(self, params: DefenceParams | None = None) -> None:
        self.params = params or DefenceParams()
        self.fight = FightMachine(self.params.fight)
        self.fights = 0
        """Fights in this run, also those that ended before anything was struck; every further
        creature struck back at within one counts as another. Never goes back."""
        self._struck = False
        """Somebody was struck back at in this fight."""
        self._mode = DefenceMode.GATHER
        self._since_ns = 0
        """When the present mode began."""
        self._held_ns: int | None = None
        """When a target frame without a fight was first seen. A frame that blinks does not start
        it again: only a fight does, or gathering going on."""
        self._blocked_ns = {HARMLESS: 0, KEYS: 0}
        """For how long keys were in vain, by what was in the way. Only a key that goes out, or
        another fight, starts them again; a look without the glow or without the obstacle does
        not."""
        self._blocked_look: tuple[str, int] | None = None
        """What was in the way at the last look, and when that was; None when nothing was."""
        self._blows: list[_Blow] = []
        self._refused = 0
        """Key presses refused in a row, also over several fights: only one sent clears it."""
        self._still = 0
        """New frames at rest in a row; any movement, known or not, starts it again."""
        self.unfinished: WorldPoint | None = None
        """The node gathering was after when it was interrupted."""

    @property
    def mode(self) -> DefenceMode:
        return self._mode

    def key_sent(self, press: Press, sight: DefenceSight) -> None:
        """The last key press went out."""
        self._refused = 0
        self._clear_blocked()
        self.fight.attacked()
        reading = sight.reading
        target = None if reading.target is None else reading.target.hp
        energy = None if reading.mp is None else reading.mp.current
        self._blows.append(_Blow(press.key, reading.ts.monotonic_ns, target, energy))

    def key_refused(self) -> None:
        """The input layer refused the last key press."""
        self._refused += 1

    # --- one look ------------------------------------------------------------------------------

    def step(self, sight: DefenceSight) -> Turn:
        """Take in one new frame. Frames must come in order, and each only once."""
        if self._mode is DefenceMode.FINISHED:
            return Turn(holds=True, finish=True)
        now = sight.reading.ts.monotonic_ns
        engaged = ENGAGED in sight.snapshot.states
        if self._mode in (DefenceMode.GATHER, DefenceMode.SETTLE) and engaged:
            if self._mode is DefenceMode.GATHER:
                self.unfinished = None if sight.errand is None else sight.errand.target
            self._enter(DefenceMode.HOLD, now)
        blocked = self._what_blocks(sight)
        said = self.fight.step(
            FightSight(
                sight.reading,
                sight.target,
                sight.map_allowed,
                sight.q_ready,
                blocked,
                sight.errand,
            )
        )
        if self._mode is DefenceMode.HOLD and self.fight.mode is not FightMode.IDLE:
            self._enter(DefenceMode.FIGHT, now)
            self._held_ns = None
            self._clear_blocked()
            self._struck = False
            self.fights += 1
        match self._mode:
            case DefenceMode.GATHER:
                return Turn()
            case DefenceMode.HOLD:
                return self._hold(sight, engaged, now)
            case DefenceMode.FIGHT:
                return self._fight(sight, said, blocked, now)
            case DefenceMode.SETTLE:
                return self._settle(sight, now)

    def _enter(self, mode: DefenceMode, now: int) -> None:
        self._mode = mode
        self._since_ns = now
        self._still = 0

    def _clear_blocked(self) -> None:
        self._blocked_ns = {HARMLESS: 0, KEYS: 0}
        self._blocked_look = None

    def _what_blocks(self, sight: DefenceSight) -> str | None:
        cause = transition_cause(sight.snapshot)
        if cause is not None:
            return f"the picture is {cause.value}"
        if sight.busy is not None:
            return sight.busy
        if sight.chat is not ChatLine.CLOSED:
            return f"the chat line is not known to be closed ({sight.chat})"
        if _harmless(sight.reading):
            return HARMLESS
        return None

    def _hold(self, sight: DefenceSight, engaged: bool, now: int) -> Turn:
        if self._held_ns is None:
            self._held_ns = now
        # A picture the tree does not know does not show that the target is gone.
        if not engaged and transition_cause(sight.snapshot) is None:
            self._enter(DefenceMode.SETTLE, now)
            return self._settle(sight, now)
        held_s = (now - self._held_ns) / 1e9
        if held_s < self.params.hold_s:
            return Turn(holds=True)
        return self._hand_back(
            DefenceRule.SELECTED_ONLY,
            f"a target frame, on and off, for {held_s:.1f} s and no fight; "
            "the agent only strikes back",
            sight,
        )

    def _fight(
        self, sight: DefenceSight, said: tuple[FightNote, ...], blocked: str | None, now: int
    ) -> Turn:
        decisions: list[Note | Press] = list(self._effects(sight, now))
        for note in said:
            if note.rule is FightRule.FIGHT_START and blocked != HARMLESS:
                self.fights += self._struck
                self._struck = True
        if self.fights > self.params.max_fights:
            stop = self._hand_back(
                DefenceRule.TOO_MANY_FIGHTS,
                f"{self.params.max_fights} fights in this run already",
                sight,
            )
            return replace(stop, decisions=(*decisions, *stop.decisions))
        for note in said:
            if note.stops:
                stop = self._hand_back(note.rule, note.why, sight)
                return replace(stop, decisions=(*decisions, *stop.decisions))
            if note.rule is FightRule.FIGHT_OVER:
                self._blows.clear()
                self._enter(DefenceMode.SETTLE, now)
            if note.rule is not FightRule.WAIT_EFFECT:  # what came of it gets a note of its own
                decisions.append(self._decision(note, sight))
        stop = self._stuck(sight, blocked, now)
        if stop is not None:
            return replace(stop, decisions=(*decisions, *stop.decisions))
        return Turn(holds=True, decisions=tuple(decisions))

    def _stuck(self, sight: DefenceSight, blocked: str | None, now: int) -> Turn | None:
        if self._refused >= self.params.max_refused_keys:
            return self._hand_back(
                DefenceRule.KEYS_REFUSED,
                f"the input layer refused {self._refused} key presses in a row (see the audit log)",
                sight,
            )
        if blocked is None or sight.reading.situation is not Situation.FIGHTING:
            self._blocked_look = None
            return None
        # One wait for everything but the harmless creature: what is in the way may change its
        # name from look to look (a cast bar, then the icons' flash).
        what = HARMLESS if blocked == HARMLESS else KEYS
        if self._blocked_look is not None and self._blocked_look[0] == what:
            self._blocked_ns[what] += now - self._blocked_look[1]
        self._blocked_look = (what, now)
        lasted_s = self._blocked_ns[what] / 1e9
        limit_s = self.params.harmless_s if what == HARMLESS else self.params.blocked_s
        if lasted_s < limit_s:
            return None
        return self._hand_back(
            DefenceRule.FIGHT_BLOCKED,
            f"in a fight and no key could be pressed for {lasted_s:.1f} s: {blocked}",
            sight,
        )

    def _effects(self, sight: DefenceSight, now: int) -> tuple[Note, ...]:
        """What the attacks that went out have done, one note each."""
        reading = sight.reading
        target = None if reading.target is None else reading.target.hp
        energy = None if reading.mp is None else reading.mp.current
        notes: list[Note] = []
        waiting: list[_Blow] = []
        for blow in self._blows:
            after_s = (now - blow.at_ns) / 1e9
            spent = f"energy {_number(blow.energy)} -> {_number(energy)}"
            lost = _lost(blow.target, target)
            if lost > 0 and not notes:  # the oldest gets it; the others wait for the next loss
                notes.append(
                    self._note(
                        sight,
                        "the attack took effect",
                        f"{DefenceRule.ATTACK_LANDED}: {blow.key} after {after_s:.1f} s: the "
                        f"target lost {lost}; {spent}",
                    )
                )
            elif after_s >= self.params.effect_s:
                notes.append(
                    self._note(
                        sight,
                        "no effect of the attack was seen",
                        f"{DefenceRule.ATTACK_UNSEEN}: {blow.key}: "
                        + ("no target frame" if target is None else "the target lost nothing")
                        + f" after {after_s:.1f} s; {spent}",
                    )
                )
            else:
                waiting.append(blow)
        if notes and target is not None and target.known:
            for blow in waiting:
                blow.target = target
        self._blows = waiting
        return tuple(notes)

    def _settle(self, sight: DefenceSight, now: int) -> Turn:
        snapshot, shift = sight.snapshot, sight.shift
        states = snapshot.states
        waited_s = (now - self._since_ns) / 1e9
        if transition_cause(snapshot) is None and (OPERABLE in states or GATHERING in states):
            at_rest = shift is not None and shift.length <= self.params.settle_px
            self._still = self._still + 1 if at_rest else 0
            if self._still < self.params.settle_looks:
                if waited_s < self.params.settle_timeout_s:
                    return Turn(holds=True)
                return self._hand_back(
                    DefenceRule.NOT_SETTLED,
                    f"the picture did not come to rest within {waited_s:.1f} s after the fight",
                    sight,
                )
            why = f"at rest for {self._still} frames"
        else:
            why = f"the picture is {states[-1] if states else 'unknown'}, which gathering handles"
        self._mode = DefenceMode.GATHER
        self._held_ns = None
        note = self._note(
            sight,
            "go back to gathering",
            f"{DefenceRule.RESUME_GATHERING}: {why}, {waited_s:.1f} s after the fight; "
            f"{self.fights} fights so far",
            "a node is detected afresh and clicked",
        )
        return Turn(decisions=(note,), resumes=True)

    # --- helpers -------------------------------------------------------------------------------

    def _decision(self, note: FightNote, sight: DefenceSight) -> Note | Press:
        if note.key is not None:
            return Press(
                note.key,
                f"strike back with {note.key}",
                note.reason,
                "the target loses health within 1.5 s",
            )
        return self._note(sight, "in a fight, no key pressed", note.reason)

    @staticmethod
    def _note(sight: DefenceSight, decision: str, reason: str, expect: str | None = None) -> Note:
        frame = sight.snapshot.frame
        return Note(DecisionKind.WAIT, decision, reason, () if frame is None else (frame,), expect)

    def _hand_back(self, rule: StrEnum, why: str, sight: DefenceSight) -> Turn:
        self._mode = DefenceMode.FINISHED
        frame = sight.snapshot.frame
        note = Note(
            DecisionKind.HAND_BACK,
            "hand back to the user",
            f"{rule}: {why}",
            () if frame is None else (frame,),
            "the user takes over",
        )
        return Turn(holds=True, decisions=(note,), finish=True)


HARMLESS: Final = "the target frame shows a creature that cannot strike"
KEYS: Final = "keys"
"""Anything else that stops a key press."""


def _harmless(reading: HudReading) -> bool:
    return reading.target is not None and reading.target.mp.maximum == 0


def _lost(before: Gauge | None, now: Gauge | None) -> int:
    """How much the same creature lost; 0 when it cannot be told."""
    if before is None or now is None or before.maximum != now.maximum:
        return 0
    if before.current is None or now.current is None:
        return 0
    return max(0, before.current - now.current)


def _number(value: int | None) -> str:
    return "unknown" if value is None else str(value)


class InterruptedGathering(GatherMachine):
    """The gathering rules, able to stand still for a fight and go on after it."""

    def __init__(self, started: Timestamp, params: GatherParams | None = None) -> None:
        super().__init__(started, params)
        self._unfinished: WorldPoint | None = None

    @property
    def errand(self) -> Errand:
        """As in gathering; until it was looked for, the node from before the last interruption."""
        errand = super().errand
        return errand if errand.target is not None else replace(errand, target=self._unfinished)

    def stand_by(self, sight: Sight) -> None:
        """Take in a look without a step: the position and the watchdog go on counting."""
        self._watchdog.observe(sight.snapshot)
        if sight.new_frame and transition_cause(sight.snapshot) is None:
            self._odometer.add(sight.shift)

    def resume(self, unfinished: WorldPoint | None) -> None:
        """Look for nodes afresh; the one at `unfinished` comes first if it is seen there."""
        self._reset(Mode.SEEK)
        self._waiting = None
        self._unfinished = unfinished

    def _seek(self, sight: Sight, now: int) -> Step:
        place = self._unfinished
        if place is None or sight.nodes is None:
            return super()._seek(sight, now)
        self._unfinished = None
        node = self._rematch(sight.nodes, *self._odometer.to_client(place))
        if node is None or self._blacklist.blocks(self._odometer.to_world(node.box.center), now):
            return super()._seek(sight, now)
        # A list of that one node: what a click on a node sets up is the base class's business.
        only = replace(sight, nodes=sight.nodes.model_copy(update={"nodes": (node,)}))
        step = super()._seek(only, now)
        return Step(
            tuple(
                replace(
                    decision,
                    decision="click the unfinished node",
                    reason=f"{DefenceRule.CLICK_UNFINISHED_NODE}: a live node where the one from "
                    f"before the fight was; {decision.reason}",
                )
                for decision in step.decisions
            ),
            step.finish,
        )


class DefenceIO(AgentIO, Protocol):
    """What the workbench gives an agent that may defend itself."""

    def target(self, frame: Frame, reading: HudReading) -> TargetVerdict:
        """What the archive says about the target of `reading`, from memory."""
        ...

    def map_allowed(self) -> bool:
        """Whether the player is known to be where self-defence is allowed."""
        ...

    def press(self, look: Look, key: FightKey, decision: str, reason: str, expect: str) -> bool:
        """Record the decision, then press `key` briefly, based on the look's frame. True when it
        was sent; False when the input layer refused it."""
        ...


class DefendingAgent:
    """Gathers like `GatherAgent`, and strikes back when attacked."""

    def __init__(
        self,
        detector: NodeDetector,
        params: GatherParams | None = None,
        defence: DefenceParams | None = None,
        *,
        tick_s: float = TICK_S,
        fight_tick_s: float = FIGHT_TICK_S,
        chat: ChatCheck = chat_line,
        perf_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        self._detector = detector
        self.params = params or GatherParams()
        self.defence = Defence(defence)
        self._tick_s = tick_s
        self._fight_tick_s = min(tick_s, fight_tick_s)
        self._chat = chat
        self._perf_ns = perf_ns
        self.machine: InterruptedGathering | None = None

    @property
    def mode(self) -> str | None:
        """For the status: the gathering rules' mode, or the defence's while it holds them."""
        if self.defence.mode is not DefenceMode.GATHER:
            return self.defence.mode.value
        return None if self.machine is None else self.machine.mode.value

    def run(self, io: DefenceIO) -> None:
        """Run until handed back; exceptions from `io` end the run."""
        io.take_input()
        look = io.look()
        machine = InterruptedGathering(look.snapshot.ts, self.params)
        self.machine = machine
        view = View(self._detector)
        hud, bar = CombatWatcher("agent"), SkillBar()
        turn = Turn()
        while True:
            started = self._perf_ns()
            new_frame, shift = view.move(look)
            if look.frame is not None and new_frame:
                sight = self._see(io, look, look.frame, shift, hud, bar, machine)
                turn = self.defence.step(sight)
                self._carry_out(io, look, turn, sight)
                if turn.resumes:
                    machine.resume(self.defence.unfinished)
            # On a repeated frame the last turn still holds; without a picture gathering's own
            # rules wait, and the guard takes the lease within a second.
            if turn.holds:
                machine.stand_by(Sight(look.snapshot, None, new_frame, shift))
                finished = turn.finish
            else:
                nodes = view.nodes(io, look)
                finished = gather_step(io, look, machine, nodes, new_frame, shift).finish
            if finished:
                return
            tick_s = self._fight_tick_s if turn.holds else self._tick_s
            elapsed = (self._perf_ns() - started) / 1e9
            io.wait(max(0.0, tick_s - elapsed))
            look = io.look()

    def _see(
        self,
        io: DefenceIO,
        look: Look,
        frame: Frame,
        shift: Shift | None,
        hud: CombatWatcher,
        bar: SkillBar,
        machine: InterruptedGathering,
    ) -> DefenceSight:
        reading = hud.look(frame, datetime.datetime.now().astimezone()).reading
        skills = bar.look(frame, reading)
        # Asked all through a fight, also on a look without the glow: the rules judge those too.
        concerned = ENGAGED in look.snapshot.states or self.defence.mode is not DefenceMode.GATHER
        return DefenceSight(
            snapshot=look.snapshot,
            reading=reading,
            target=(
                io.target(frame, reading)
                if concerned and reading.target is not None
                else UNKNOWN_TARGET
            ),
            map_allowed=concerned and io.map_allowed(),
            q_ready=skills.q_ready,
            busy=skills.busy,
            chat=self._chat(frame),
            shift=shift,
            errand=machine.errand,
        )

    def _carry_out(self, io: DefenceIO, look: Look, turn: Turn, sight: DefenceSight) -> None:
        for decision in turn.decisions:
            match decision:
                case Press():
                    if io.press(
                        look, decision.key, decision.decision, decision.reason, decision.expect
                    ):
                        self.defence.key_sent(decision, sight)
                    else:
                        self.defence.key_refused()
                case Note():
                    record(io, look, decision)
