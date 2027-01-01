"""The rule agent as the workbench's hosted task (Issue #89, ADR 0013).

`RuleAgentTask` is the `AgentTask` the host runs: it loads the node detector, then runs
`agl_agent.policy.GatherAgent` on `WorkbenchIO`, which gives the agent the same things Claude
uses, as issuer `agent`:

- eyes: `Workbench.get_state`, so the agent's snapshots are kept and numbered like Claude's;
- hands: an `ActionIntent` issued by `agent`, based on the snapshot's frame, through the agent's
  `AgentPort` into the one shared `InputController`, after the decision record with the same
  `intent_id` is written (no record, no input; ADR 0012 decision 6);
- decisions without input through `Workbench.agent_decision`, with `decider=agent` and the rule's
  name as the reason;
- the game brought to the foreground when it is behind, as `act` does for Claude (Issue #39);
- before a click on the ground, a move there and a look at the mouse pointer, which says whether
  the click would attack something (Issue #201).

When the lease is taken away (the emergency stop, human input, the guard's `engaged`), the port
raises `AgentLostInput`; the task writes a `hand_back` decision saying why and lets the exception
end the run (ADR 0013 decisions 4 and 7). A crash is recorded the same way, best effort.
"""

from __future__ import annotations

import sys
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from agl_agent.nodes import NodeDetector
from agl_agent.policy import (
    TICK_S,
    Click,
    Clicked,
    DefenceIO,
    DefendingAgent,
    GatherAgent,
    GatherParams,
    Look,
    Rule,
    TargetVerdict,
    Under,
    what_is_under,
)
from agl_agent.state.chat import ChatCheck, chat_line
from agl_agent.terrain import MapKeeper
from agl_contracts import (
    Action,
    ActionIntent,
    ActionSequence,
    AuditOutcome,
    ClientPoint,
    DecisionKind,
    FightKey,
    FrameRef,
    HudReading,
    Issuer,
    Key,
    KeyHold,
    MouseClick,
    MouseMove,
    SessionClock,
    TimedStep,
)
from agl_io.capture import Frame
from agl_io.input import ExecutionResult, Reason
from agl_io.pointer import PointerPicture, read_pointer
from agl_workbench.agent_host import AgentLostInput, AgentPort, AgentStopping
from agl_workbench.keys import key_named
from agl_workbench.self_defence import KEY_FRAME_AGE_S, SelfDefenceRefusedError, locked

if TYPE_CHECKING:
    from agl_workbench.service import Workbench

TASK_NAME: Final = "rule_agent"
FRAMES_KEPT: Final = 64
"""Frames of recent looks kept for citing: about 16 s at the agent's 4 looks a second, more than a
node-done judgement spans (its last gathering frame comes about a second before it)."""

GUARD_WAIT_S: Final = 2.0
"""How long a run with self-defence waits for the guard's first look at its lease."""
QUIET_WAIT_S: Final = 15.0
"""How long a started run waits for the user to let go of the keyboard and mouse (Issue #216)."""
WAITS_FOR_QUIET: Final = "hands_off"
"""The run's mode while it does, for the status."""
WAITS_FOR_REGROWTH: Final = "regrowth"
"""The run's mode while it stands still until a node comes back (Issue #218)."""
MAX_RUN_MINUTES: Final = 480
KEY_MS: Final = 50
"""How long an attack key stays down: always the same (ADR 0001, decision 6)."""
AIM_CLICK_MS: Final = 120
"""The click that aims W comes this long after the key goes down; 100 ms was enough."""
FIGHT_KEYS: Final[Mapping[FightKey, Key]] = {
    FightKey.SPACE: key_named("space"),
    FightKey.SKILL_Q: key_named("q"),
    FightKey.SKILL_W: key_named("w"),
    FightKey.SKILL_E: key_named("e"),
    FightKey.SKILL_R: key_named("r"),
    FightKey.SKILL_D: key_named("d"),
    FightKey.SKILL_F: key_named("f"),
    FightKey.CANCEL: key_named("esc"),
}

WALK_POINTER_S: Final = 0.03
"""The same before a walk out of a skill's area, where every moment counts."""
POINTER_S: Final = 0.05
"""How long the pointer rests on a place before it is looked at: the game changes it within 11 to
17 ms (Issue #201)."""
_NO_POINTER: Final = Reason.CURSOR_MISMATCH

type PointerReader = Callable[[], PointerPicture | None]
type DetectorFactory = Callable[[], NodeDetector]


@dataclass(frozen=True, slots=True)
class AgentProgress:
    """How far a run has come, for the status."""

    mode: str | None = None
    nodes_done: int = 0
    fights: int = 0
    weight: int | None = None
    """The per cent of what the character can carry."""
    ended: str | None = None
    """The reason of the agent's own hand-back, which starts with the rule's name."""


class RuleAgentTask:
    """Loads the detector and runs the rule agent until it finishes or input is lost."""

    def __init__(
        self,
        workbench: Workbench,
        detector: DetectorFactory,
        params: GatherParams | None = None,
        *,
        tick_s: float | None = None,
        quiet_wait_s: float = QUIET_WAIT_S,
        run_minutes: int | None = None,
        self_defence: bool = False,
        fights_only: bool = False,
        chat: ChatCheck = chat_line,
        pointer: PointerReader = read_pointer,
    ) -> None:
        """`self_defence` lets it strike back (Issue #140), and with `fights_only` it looks for
        creatures and gathers nothing (Issue #241); `chat` replaces the look at the chat
        line in tests, `pointer` the one at the mouse pointer."""
        self._workbench = workbench
        self._detector = detector
        self._params = params
        self._tick_s = tick_s
        self._quiet_wait_s = quiet_wait_s
        self.run_minutes = run_minutes
        """How long to go on gathering on the spot; None: until no node is in view."""
        self._waits_for_quiet = False
        self.self_defence = self_defence
        self.fights_only = fights_only
        self._chat = chat
        self._pointer = pointer
        self._agent: GatherAgent | DefendingAgent | None = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return TASK_NAME

    def progress(self) -> AgentProgress:
        with self._lock:
            agent, waits = self._agent, self._waits_for_quiet
        if waits:
            return AgentProgress(WAITS_FOR_QUIET)
        machine = None if agent is None else agent.machine
        if agent is None or machine is None:
            return AgentProgress()
        defence = agent.defence if isinstance(agent, DefendingAgent) else None
        mode = agent.mode if isinstance(agent, DefendingAgent) else machine.mode.value
        return AgentProgress(
            WAITS_FOR_REGROWTH
            if machine.waits_for_regrowth and mode == machine.mode.value
            else mode,
            machine.nodes_done,
            0 if defence is None else defence.fights,
            machine.weight,
            machine.ended,
        )

    @property
    def map(self) -> MapKeeper | None:
        """The obstacle map the running agent plans on, to show it; None when it uses none."""
        with self._lock:
            agent = self._agent
        return None if agent is None else agent.map

    def run(self, port: AgentPort) -> None:
        detector = self._detector()  # seconds for the real model: before the lease is taken
        self._let_go(port)
        tick_s = TICK_S if self._tick_s is None else self._tick_s
        run_s = None if self.run_minutes is None else self.run_minutes * 60.0
        if self.self_defence:
            agent = DefendingAgent(
                detector,
                self._params,
                tick_s=tick_s,
                run_s=run_s,
                chat=self._chat,
                icons=self._workbench.fight_shadow.icons,
                gathers=not self.fights_only,
            )
        else:
            agent = GatherAgent(detector, self._params, tick_s=tick_s, run_s=run_s)
        with self._lock:
            self._agent = agent
        io = WorkbenchIO(
            self._workbench, port, self_defence=self.self_defence, pointer=self._pointer
        )
        try:
            agent.run(io)
        except AgentStopping:
            raise  # the user stopped it: their decision, not the agent's
        except AgentLostInput as lost:
            detail = f": {lost.detail}" if lost.detail else ""
            io.hand_back_quietly(f"lost_input: the lease was taken away ({lost.reason}{detail})")
            raise
        except Exception as error:
            io.hand_back_quietly(f"agent_error: {type(error).__name__}: {error}")
            raise

    def _let_go(self, port: AgentPort) -> None:
        """The click on the start button is human input itself. The first run loads its model for
        longer than the quiet it needs, later ones would always be refused (Issue #216)."""
        with self._lock:
            self._waits_for_quiet = True
        try:
            port.wait_for_quiet(self._workbench.settings.input.human_quiet_s, self._quiet_wait_s)
        finally:
            with self._lock:
                self._waits_for_quiet = False


def _clicked(result: ExecutionResult, under: Under) -> Clicked:
    if result.ok:
        return Clicked.SENT
    if result.reason is not Reason.SITUATION_CHANGED:
        return Clicked.REFUSED
    return Clicked.ENEMY if under is Under.ENEMY else Clicked.TAKEN


class WorkbenchIO(DefenceIO):
    """The agent's eyes, hands and logs, through the workbench and the agent's port."""

    def __init__(
        self,
        workbench: Workbench,
        port: AgentPort,
        *,
        self_defence: bool = False,
        pointer: PointerReader = read_pointer,
    ) -> None:
        self._self_defence = self_defence
        self._pointer = pointer
        self._workbench = workbench
        self._port = port
        self._frames: OrderedDict[int, Frame] = OrderedDict()
        self._last: Look | None = None
        self._under = Under.UNKNOWN
        """What the pointer showed at the last look before a click."""

    @property
    def clock(self) -> SessionClock:
        return self._workbench.clock

    def take_input(self) -> None:
        self._port.take_input()
        lease = self._port.lease
        if self._self_defence and lease is not None:
            # Until this is said the guard keeps to the stricter rules, and takes the lease.
            self._workbench.defend_lease(lease)
        # As `acquire_input` does for Claude: a lease taken while the target plate is up is
        # taken back before any input; the port's next call reports why.
        self._workbench.guard_once()
        self._port.wait(0)
        if self._self_defence and lease is not None:
            # Its first round for a new lease comes a tenth of a second later. Without it no attack
            # key goes out, so wait for it now instead of losing the lease in the first fight.
            waited_s = 0.0
            while not self._workbench.guard_has_seen(lease) and waited_s < GUARD_WAIT_S:
                self._port.wait(0.05)
                waited_s += 0.05
            self._workbench.require_guard(lease)
            self._port.wait(0)
            # Whoever started the run clicked on a page or in Claude, so the game is behind. Attack
            # keys never bring it to the front, and the run may begin in a fight (Issue #224).
            if not self._workbench.game_in_front():
                self._port.focus_game()

    def look(self) -> Look:
        view = self._workbench.get_state()
        look = Look(view.snapshot, view.frame)
        if view.frame is not None:
            self._frames[view.frame.meta.frame_id] = view.frame
            self._frames.move_to_end(view.frame.meta.frame_id)
            while len(self._frames) > FRAMES_KEPT:
                self._frames.popitem(last=False)
        self._last = look
        return look

    def zone(self) -> str | None:
        return self._workbench.zone_name()

    def click(self, look: Look, click: Click) -> Clicked:
        frame = look.frame
        if frame is None or look.snapshot.frame is None:
            return Clicked.REFUSED  # nothing to base input on; the machine looks again
        # Rest the pointer there first: the game changes it over what can be attacked (#201), also
        # where that stands behind the node to click (#203). The move is an action of its own, with
        # a record and every check of the input layer.
        first = replace(
            click,
            decision="rest the pointer there before the click",
            reason=f"{Rule.LOOK_FIRST}: before {click.reason}",
            expect="the pointer shows what lies there",
        )
        if not self._recorded(look, frame, MouseMove(to=click.at), first).ok:
            return Clicked.REFUSED
        self._port.wait(POINTER_S)
        at = MouseClick(at=click.at)
        why_not = self._why_not_bare if click.bare else self._why_not_there
        result = self._recorded(look, frame, at, click, last_look=why_not)
        return _clicked(result, self._under)

    def point_at(
        self, look: Look, at: ClientPoint, reason: str, wait_s: float | None = None
    ) -> Under:
        frame = look.frame
        if frame is None or look.snapshot.frame is None:
            return Under.UNKNOWN
        why = Click(at, "point at what moves there", reason, "the pointer shows what it is")
        if not self._recorded(look, frame, MouseMove(to=at), why).ok:
            return Under.UNKNOWN
        self._port.wait(POINTER_S if wait_s is None else wait_s)
        return what_is_under(self._pointer())

    def attack(
        self,
        look: Look,
        at: ClientPoint,
        decision: str,
        reason: str,
        expect: str,
        still: Callable[[Look], str | None],
    ) -> bool:
        """The same locks as for `press`, and the last look sees the sword under the pointer once
        more. A creature moves, so the click rests on a picture taken after the pointer got there;
        the input layer compares it with the newest one as for every click.

        Fighting must be authorised now: the fight that may go on after the time is up is one that
        was going on by then, not a new one."""
        if (why := locked()) is not None or not self._self_defence:
            raise SelfDefenceRefusedError(why or "this run was started without self-defence")
        self._guard_at_work()
        self._nothing_stuck()
        if not self._workbench.map_allowed():
            return False
        if self.point_at(look, at, reason) is not Under.ENEMY:
            return False
        newest = self.look()
        frame = newest.frame
        if frame is None or newest.snapshot.frame is None:
            return False

        def last_look() -> str | None:
            if (why := self._guard_at_work()) is not None:
                return why
            under = what_is_under(self._pointer())
            if under is not Under.ENEMY:
                return f"the pointer shows {under.value} there, not an enemy"
            if not self._workbench.map_allowed():
                return "the user has not authorised fighting on this map now"
            return still(self.look())

        result = self._recorded(
            newest,
            frame,
            MouseClick(at=at),
            Click(at, decision, reason, expect),
            last_look=last_look,
            max_frame_age_s=KEY_FRAME_AGE_S,
        )
        # A click that breaks off half-way counts no step, though the button may have gone down.
        broke = result.outcome is AuditOutcome.ABORTED and result.reason is not _NO_POINTER
        self._nothing_stuck(result if broke else None)
        return result.ok

    def _recorded(
        self,
        look: Look,
        frame: Frame,
        action: Action,
        why: Click,
        *,
        last_look: Callable[[], str | None] | None = None,
        max_frame_age_s: float | None = None,
    ) -> ExecutionResult:
        """Record the decision, then act. Nothing is decided any more once the run is to end."""
        self._port.wait(0)
        intent_id = f"agent-{uuid.uuid4().hex[:12]}"
        self._workbench.agent_decision(
            DecisionKind.INPUT,
            look.snapshot.snapshot_id,
            why.decision,
            why.reason,
            intent_id=intent_id,
            expect=why.expect,
        )
        if not self._workbench.game_in_front():
            self._port.focus_game()
        return self._execute(
            intent_id, frame, action, last_look=last_look, max_frame_age_s=max_frame_age_s
        )

    def _why_not_there(self) -> str | None:
        """Why not to click where the pointer rests; None over ground, and over an ore: the way to
        one may end on it."""
        self._under = under = what_is_under(self._pointer())
        if under in (Under.GROUND, Under.RESOURCE):
            return None
        return f"the pointer shows {under.value} there, not ground or a node"

    def _why_not_bare(self) -> str | None:
        """The same where nothing but ground will do."""
        self._under = under = what_is_under(self._pointer())
        return None if under is Under.GROUND else f"the pointer shows {under.value}, not ground"

    def target(self, frame: Frame, reading: HudReading) -> TargetVerdict:
        return self._workbench.target_verdict(frame, reading)

    def map_allowed(self) -> bool:
        return self._workbench.may_fight_on()

    def no_players(self) -> bool:
        return self._workbench.no_players()

    def fell(self) -> None:
        self._workbench.authorisations.fell()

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
        """Writing the record may take seconds on a busy disk, so the newest frame is judged once
        more after it, right before the key, and the frame it rests on must be young. The guard
        must be at work for this lease; if it is not, the lease goes. It goes as well when a key
        cannot be released, before the press or by it: no second one goes out on top of it.

        The game is not brought to the front for this: behind another window the input layer
        refuses the key, and after a few of those the agent hands back.

        With `at` the click follows `AIM_CLICK_MS` after the key as one sequence, so nothing else
        comes between them (Issue #231). The input layer compares the picture around `at` as for
        every click."""
        if (why := locked()) is not None or not self._self_defence:
            raise SelfDefenceRefusedError(why or "this run was started without self-defence")
        frame = look.frame
        if frame is None or look.snapshot.frame is None:
            return False
        self._guard_at_work()
        self._nothing_stuck()
        intent_id = f"agent-{uuid.uuid4().hex[:12]}"
        self._workbench.agent_decision(
            DecisionKind.INPUT,
            look.snapshot.snapshot_id,
            decision,
            reason,
            intent_id=intent_id,
            expect=expect,
        )
        scan = FIGHT_KEYS[key]
        hold = KeyHold(scan_code=scan.scan_code, extended=scan.extended, duration_ms=KEY_MS)
        action: Action = hold
        if at is not None:
            click = TimedStep(at_ms=AIM_CLICK_MS, action=MouseClick(at=at))
            action = ActionSequence(steps=(TimedStep(at_ms=0, action=hold), click))
        result = self._execute(
            intent_id,
            frame,
            action,
            max_frame_age_s=KEY_FRAME_AGE_S,
            last_look=lambda: self._guard_at_work() or still(self.look()),
        )
        # Pressed, but not brought to its end, for whatever reason: hand back. Looking for a stuck
        # key is not enough. The input layer may have released it since, because writing the audit
        # record can take longer than its next try.
        # Not so when only the pointer did not get to where W was to be clicked: the key is up by
        # then, and it was sent, so the game waits for the click and the agent cancels that.
        aimless = at is not None and result.steps_done > 0 and result.reason is _NO_POINTER
        broke = result.steps_done > 0 and not result.ok and not aimless
        self._nothing_stuck(result if broke else None)
        return result.ok or aimless

    def walk(
        self,
        look: Look,
        at: ClientPoint,
        decision: str,
        reason: str,
        expect: str,
        key: FightKey | None = None,
    ) -> bool:
        """The locks are those of `attack`, but the pointer has to show ground (Issue #241). Every
        tenth of a second counts, so nothing is looked at twice: that the guard is at work, that
        fighting is allowed and what the pointer shows is asked right before the click."""
        if (why := locked()) is not None or not self._self_defence:
            raise SelfDefenceRefusedError(why or "this run was started without self-defence")
        self._guard_at_work()
        self._nothing_stuck()
        if self.point_at(look, at, reason, WALK_POINTER_S) is not Under.GROUND:
            return False
        newest = self.look()
        frame = newest.frame
        if frame is None or newest.snapshot.frame is None:
            return False

        def last_look() -> str | None:
            if (why := self._guard_at_work()) is not None:
                return why
            under = what_is_under(self._pointer())
            if under is not Under.GROUND:
                return f"the pointer shows {under.value} there, not ground"
            return None if self.map_allowed() else "the user has not authorised fighting now"

        action: Action = MouseClick(at=at)
        if key is not None:
            scan = FIGHT_KEYS[key]
            hold = KeyHold(scan_code=scan.scan_code, extended=scan.extended, duration_ms=KEY_MS)
            click = TimedStep(at_ms=AIM_CLICK_MS, action=action)
            action = ActionSequence(steps=(TimedStep(at_ms=0, action=hold), click))
        result = self._recorded(
            newest,
            frame,
            action,
            Click(at, decision, reason, expect),
            last_look=last_look,
            max_frame_age_s=KEY_FRAME_AGE_S,
        )
        broke = result.outcome is AuditOutcome.ABORTED and result.reason is not _NO_POINTER
        self._nothing_stuck(result if broke else None)
        return result.ok

    def _nothing_stuck(self, broken: ExecutionResult | None = None) -> None:
        """Raises `AgentLostInput` when a key is stuck, when a press broke off (`broken`), or when
        the lease is gone for another reason."""
        lease = self._port.lease
        if lease is not None:
            self._workbench.require_released(lease, broken)
        self._port.wait(0)

    def _guard_at_work(self) -> str | None:
        lease = self._port.lease
        return "no lease" if lease is None else self._workbench.require_guard(lease)

    def _execute(
        self,
        intent_id: str,
        frame: Frame,
        action: Action,
        *,
        max_frame_age_s: float | None = None,
        last_look: Callable[[], str | None] | None = None,
    ) -> ExecutionResult:
        """Send an action whose decision is on record."""
        intent = ActionIntent(
            intent_id=intent_id,
            ts=self.clock.stamp(),
            issuer=Issuer.AGENT,
            based_on=frame.meta.ref,
            action=action,
        )
        result = self._port.execute(intent, max_frame_age_s=max_frame_age_s, last_look=last_look)
        self._workbench.save_agent_frames([frame])  # after the input: no delay before it
        return result

    def record(
        self,
        look: Look,
        kind: DecisionKind,
        decision: str,
        reason: str,
        frames: tuple[FrameRef, ...],
        expect: str | None,
    ) -> None:
        cited = [self._frames[f.frame_id] for f in frames if f.frame_id in self._frames]
        self._workbench.agent_decision(
            kind,
            look.snapshot.snapshot_id,
            decision,
            reason,
            frames=tuple(f.frame_id for f in frames),
            cited=cited,
            expect=expect,
        )

    def wait(self, seconds: float) -> None:
        self._port.wait(seconds)

    def hand_back_quietly(self, reason: str) -> None:
        """Record a hand-back on the last look; report a failure instead of raising it."""
        look = self._last
        if look is None:
            return
        try:
            self._workbench.agent_decision(
                DecisionKind.HAND_BACK,
                look.snapshot.snapshot_id,
                "hand back to the user",
                reason,
                expect="the user takes over",
            )
        except Exception as error:  # the run is ending anyway; say so on the console
            print(f"warning: the agent's hand_back was not recorded: {error}", file=sys.stderr)
