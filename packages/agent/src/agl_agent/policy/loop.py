"""The rule agent's main loop: look, detect, decide, act or record, wait (Issue #89).

The loop owns no input and no log. It runs on an `AgentIO` the workbench provides (ADR 0013):
`look` runs the state tree on the newest frame, `click` writes the decision record first and then
passes the intent to the shared input controller with the agent's lease, `record` writes the
decisions that send no input, and `wait` keeps the lease. Whatever ends the lease (the emergency
stop, human input, the target check) surfaces as an exception from those calls, which the loop
lets through: the workbench records the hand-back and ends the task (ADR 0013 decision 4).

Only the newest frame is processed: one look per `tick_s`, no queue (CLAUDE.md engineering
rules). The node detector runs once per new frame; a repeat of the same frame reuses its result.
Places the machine asks about are compared with the ground on the same frame (`ground`).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final, Protocol

from agl_agent.nodes import NodeDetector, observe_frame
from agl_agent.policy.ground import likeness
from agl_agent.policy.machine import Click, GatherMachine, GatherParams, Note, Sight, Step
from agl_agent.policy.motion import FRAME_SIZE, PanEstimator
from agl_agent.state.combat import mounted
from agl_agent.watchdog import transition_cause
from agl_contracts import (
    ClientPoint,
    DecisionKind,
    FrameRef,
    NodeObservations,
    SessionClock,
    StateSnapshot,
)
from agl_io.capture import Frame

TICK_S: Final = 0.25
"""How often the agent looks: as often as #88's recordings were taken (4 fps)."""


@dataclass(frozen=True, slots=True)
class Look:
    """One run of the state tree on the newest frame, as the workbench keeps it."""

    snapshot: StateSnapshot
    frame: Frame | None
    """The snapshot's frame with its pixels; None when the window gave no picture."""


class AgentIO(Protocol):
    """What the workbench gives the agent: eyes, its hands as issuer `agent`, and the logs."""

    @property
    def clock(self) -> SessionClock:
        """The workbench's session clock, the one the snapshots carry."""
        ...

    def take_input(self) -> None:
        """Take the input lease for the agent; raises when refused."""
        ...

    def look(self) -> Look:
        """Run the state tree on the newest frame and keep the snapshot."""
        ...

    def click(self, look: Look, at: ClientPoint, decision: str, reason: str, expect: str) -> bool:
        """Record the decision, then click at `at` (client pixels) based on the look's frame.
        True when the click was sent; False when the input layer refused it."""
        ...

    def record(
        self,
        look: Look,
        kind: DecisionKind,
        decision: str,
        reason: str,
        frames: tuple[FrameRef, ...],
        expect: str | None,
    ) -> None:
        """Record a decision that sends no input, citing `frames` of this run."""
        ...

    def wait(self, seconds: float) -> None:
        """Wait, keeping the lease."""
        ...


class GatherAgent:
    """Gathers tin nodes in view until none is left or something needs the user."""

    def __init__(
        self,
        detector: NodeDetector,
        params: GatherParams | None = None,
        *,
        tick_s: float = TICK_S,
        perf_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        self._detector = detector
        self.params = params or GatherParams()
        self._tick_s = tick_s
        self._perf_ns = perf_ns
        self.machine: GatherMachine | None = None

    def run(self, io: AgentIO) -> None:
        """Run until the machine finishes; exceptions from `io` end the run."""
        io.take_input()
        look = io.look()
        machine = GatherMachine(look.snapshot.ts, self.params)
        self.machine = machine
        pan = PanEstimator()
        last_frame: FrameRef | None = None
        nodes: NodeObservations | None = None
        on_mount = False
        while True:
            started = self._perf_ns()
            frame = look.frame
            new_frame = frame is not None and frame.meta.ref != last_frame
            shift = None
            if frame is None:
                nodes = None
            elif new_frame:
                last_frame = frame.meta.ref
                on_mount = frame.pixels.shape[1::-1] == FRAME_SIZE and mounted(frame)
                nodes = observe_frame(self._detector, frame, io.clock)
                if transition_cause(look.snapshot) is None:
                    shift = pan.update(frame.pixels)
                else:
                    pan.reset()
            sight = Sight(look.snapshot, nodes, new_frame, shift, mounted=on_mount)
            query = None if frame is None else machine.ground_query(sight)
            if frame is not None and query is not None:
                sight = replace(sight, ground=likeness(frame.pixels, query))
            step = machine.step(sight)
            self._carry_out(io, look, step, machine)
            if step.finish:
                return
            elapsed = (self._perf_ns() - started) / 1e9
            io.wait(max(0.0, self._tick_s - elapsed))
            look = io.look()

    @staticmethod
    def _carry_out(io: AgentIO, look: Look, step: Step, machine: GatherMachine) -> None:
        for decision in step.decisions:
            match decision:
                case Click(at=at):
                    if io.click(look, at, decision.decision, decision.reason, decision.expect):
                        machine.click_sent()
                    else:
                        machine.click_failed()
                case Note():
                    io.record(
                        look,
                        decision.kind,
                        decision.decision,
                        decision.reason,
                        decision.frames,
                        decision.expect,
                    )
