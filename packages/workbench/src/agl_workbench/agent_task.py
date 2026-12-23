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
- the game brought to the foreground when it is behind, as `act` does for Claude (Issue #39).

When the lease is taken away (the emergency stop, human input, the guard's `engaged`), the port
raises `AgentLostInput`; the task writes a `hand_back` decision saying why and lets the exception
end the run (ADR 0013 decisions 4 and 7). A crash is recorded the same way, best effort.
"""

from __future__ import annotations

import sys
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Final

from agl_agent.nodes import NodeDetector
from agl_agent.policy import AgentIO, GatherAgent, GatherParams, Look, Mode
from agl_contracts import (
    ActionIntent,
    AuditOutcome,
    ClientPoint,
    DecisionKind,
    FrameRef,
    Issuer,
    MouseClick,
    SessionClock,
)
from agl_io.capture import Frame
from agl_workbench.agent_host import AgentLostInput, AgentPort, AgentStopping

if TYPE_CHECKING:
    from agl_workbench.service import Workbench

TASK_NAME: Final = "rule_agent"
FRAMES_KEPT: Final = 64
"""Frames of recent looks kept for citing: about 16 s at the agent's 4 looks a second, more than a
node-done judgement spans (its last gathering frame comes about a second before it)."""

type DetectorFactory = Callable[[], NodeDetector]


class RuleAgentTask:
    """Loads the detector and runs the rule agent until it finishes or input is lost."""

    def __init__(
        self,
        workbench: Workbench,
        detector: DetectorFactory,
        params: GatherParams | None = None,
        *,
        tick_s: float | None = None,
    ) -> None:
        self._workbench = workbench
        self._detector = detector
        self._params = params
        self._tick_s = tick_s
        self._agent: GatherAgent | None = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return TASK_NAME

    def progress(self) -> tuple[Mode | None, int]:
        """The state machine's mode and how many nodes it judged used up, for the status."""
        with self._lock:
            agent = self._agent
        machine = None if agent is None else agent.machine
        if machine is None:
            return None, 0
        return machine.mode, machine.nodes_done

    def run(self, port: AgentPort) -> None:
        detector = self._detector()  # seconds for the real model: before the lease is taken
        if self._tick_s is None:
            agent = GatherAgent(detector, self._params)
        else:
            agent = GatherAgent(detector, self._params, tick_s=self._tick_s)
        with self._lock:
            self._agent = agent
        io = WorkbenchIO(self._workbench, port)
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


class WorkbenchIO(AgentIO):
    """The agent's eyes, hands and logs, through the workbench and the agent's port."""

    def __init__(self, workbench: Workbench, port: AgentPort) -> None:
        self._workbench = workbench
        self._port = port
        self._frames: OrderedDict[int, Frame] = OrderedDict()
        self._last: Look | None = None

    @property
    def clock(self) -> SessionClock:
        return self._workbench.clock

    def take_input(self) -> None:
        self._port.take_input()
        # As `acquire_input` does for Claude: a lease taken while the target plate is up is
        # taken back before any input; the port's next call reports why.
        self._workbench.guard_once()
        self._port.wait(0)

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

    def click(self, look: Look, at: ClientPoint, decision: str, reason: str, expect: str) -> bool:
        frame = look.frame
        if frame is None or look.snapshot.frame is None:
            return False  # nothing to base input on; the machine looks again
        intent_id = f"agent-{uuid.uuid4().hex[:12]}"
        self._workbench.agent_decision(
            DecisionKind.INPUT,
            look.snapshot.snapshot_id,
            decision,
            reason,
            intent_id=intent_id,
            expect=expect,
        )
        if not self._workbench.game_in_front():
            self._port.focus_game()
        intent = ActionIntent(
            intent_id=intent_id,
            ts=self.clock.stamp(),
            issuer=Issuer.AGENT,
            based_on=frame.meta.ref,
            action=MouseClick(at=at),
        )
        result = self._port.execute(intent)
        self._workbench.save_agent_frames([frame])  # after the input: no delay before it
        return result.outcome is AuditOutcome.EXECUTED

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
