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

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final, Protocol

from agl_agent.click_area import clickable
from agl_agent.motion import FRAME_SIZE, PanEstimator, Shift
from agl_agent.nodes import NodeDetector, observe_frame
from agl_agent.policy.ground import likeness
from agl_agent.policy.machine import (
    Click,
    GatherMachine,
    GatherParams,
    Note,
    RouteQuery,
    Sight,
    Step,
)
from agl_agent.state.combat import mounted
from agl_agent.state.weight import read_weight
from agl_agent.terrain import MapKeeper, NoRoute, plan_route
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
TERRAIN_VAR: Final = "AGL_TERRAIN_DETOUR"
"""0: do not go round obstacles by the parallax map (#180), only to the left and right. Anything
else, or nothing, leaves it on: 25 of 27 detours led to the node in 30 minutes (#205)."""


@dataclass(frozen=True, slots=True)
class Look:
    """One run of the state tree on the newest frame, as the workbench keeps it."""

    snapshot: StateSnapshot
    frame: Frame | None
    """The snapshot's frame with its pixels; None when the window gave no picture."""


class Clicked(StrEnum):
    """What came of a click."""

    SENT = "sent"
    REFUSED = "refused"
    """By the input layer."""
    TAKEN = "taken"
    """Not sent: something other than ground, or nothing known, lies under the pointer there."""
    ENEMY = "enemy"
    """As `TAKEN`, and it is something a click would attack."""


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

    def zone(self) -> str | None:
        """The name of the map the character is on; None when it is not known."""
        ...

    def click(self, look: Look, click: Click) -> Clicked:
        """Record the decision, then click based on the look's frame. Look at what is under the
        pointer there first (#201), on a node too: an animal may stand behind it (#203)."""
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
        run_s: float | None = None,
        perf_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        self._detector = detector
        self.params = params or GatherParams()
        self._tick_s = tick_s
        self._run_s = run_s
        self._perf_ns = perf_ns
        self._use_terrain = use_terrain()
        self.machine: GatherMachine | None = None
        self.map: MapKeeper | None = None
        """The obstacle map while a run uses one, for the live page (Issue #183)."""

    def run(self, io: AgentIO) -> None:
        """Run until the machine finishes; exceptions from `io` end the run."""
        io.take_input()
        look = io.look()
        machine = GatherMachine(look.snapshot.ts, self.params, run_s=self._run_s)
        self.machine = machine
        ways = Wayfinder() if self._use_terrain else None
        self.map = None if ways is None else ways.map
        try:
            self._gather(io, look, machine, ways)
        finally:
            self.map = None

    def _gather(
        self, io: AgentIO, look: Look, machine: GatherMachine, ways: Wayfinder | None
    ) -> None:
        view = View(self._detector)
        while True:
            started = self._perf_ns()
            new_frame, shift = view.move(look)
            if ways is not None and new_frame:
                ways.see(look, shift)
            nodes = view.nodes(io, look)
            if ways is not None and new_frame:
                ways.note(nodes)
            step = gather_step(io, look, machine, nodes, new_frame, shift, ways)
            if step.finish:
                return
            elapsed = (self._perf_ns() - started) / 1e9
            io.wait(max(0.0, self._tick_s - elapsed))
            look = io.look()


def use_terrain() -> bool:
    return os.environ.get(TERRAIN_VAR) != "0"


class Wayfinder:
    """The obstacle map (`agl_agent.terrain`), kept up to date while the agent walks (#180)."""

    def __init__(self) -> None:
        self.map = MapKeeper()

    def see(self, look: Look, shift: Shift | None) -> None:
        if look.frame is not None:
            self.map.see(look.frame, shift)

    def note(self, nodes: NodeObservations | None) -> None:
        """Mark the nodes of the frame last seen, live or used up: they stop the character, and a
        click on a used one does not walk (`recordings/i183/s31-01`)."""
        if nodes is not None:
            boxes = (node.box for node in nodes.nodes)
            self.map.things([(box.x1, box.y1, box.x2, box.y2) for box in boxes])

    def way(self, query: RouteQuery) -> tuple[tuple[ClientPoint, ...], str]:
        """Client points to click on the way to the goal, now that the character stands still, and
        a note for the decision record."""
        if query.towards is not None:
            self.map.stopped((query.towards.x, query.towards.y))
        chart = self.map.outlined()
        avoid = [chart.to_world((place.x, place.y)) for place in query.avoid]
        route = plan_route(chart, chart.to_world((query.goal.x, query.goal.y)), avoid)
        if isinstance(route, NoRoute):
            return (), f"the obstacle map has no way: {route.reason}"
        clicks = [chart.to_client(place) for place in route.clicks]
        points = tuple(ClientPoint(x=round(x), y=round(y)) for x, y in clicks if clickable(x, y))
        return points, (
            f"way of the obstacle map: {len(points)} clicks, {route.length_px:.0f} px, "
            f"{route.unknown_px:.0f} px of it unknown"
        )


class View:
    """What one look adds to the last: whether it is new, how far the picture moved, the nodes."""

    def __init__(self, detector: NodeDetector) -> None:
        self._detector = detector
        self._pan = PanEstimator()
        self._last: FrameRef | None = None
        self._nodes: NodeObservations | None = None
        self._detected: FrameRef | None = None
        """The frame the detector last ran on."""

    def move(self, look: Look) -> tuple[bool, Shift | None]:
        """Whether the look's frame is a new one, and the picture's shift since the last (None if
        unknown). Once per look, before `nodes`."""
        frame = look.frame
        if frame is None or frame.meta.ref == self._last:
            return False, None
        self._last = frame.meta.ref
        if transition_cause(look.snapshot) is None:
            return True, self._pan.update(frame.pixels)
        self._pan.reset()
        return True, None

    def nodes(self, io: AgentIO, look: Look) -> NodeObservations | None:
        """The nodes in the look's frame; the detector runs once per frame. When the picture was
        gone in between, the same old frame gives None: nothing is clicked before a new one."""
        frame = look.frame
        if frame is None:
            self._nodes = None
        elif self._detected != frame.meta.ref:
            self._detected = frame.meta.ref
            self._nodes = observe_frame(self._detector, frame, io.clock)
        return self._nodes


def gather_step(
    io: AgentIO,
    look: Look,
    machine: GatherMachine,
    nodes: NodeObservations | None,
    new_frame: bool,
    shift: Shift | None,
    ways: Wayfinder | None = None,
    enemy: Callable[[Click], bool] | None = None,
) -> Step:
    """One step of the gathering rules on `look`, carried out. `enemy` is asked about a click that
    was not sent because it would attack: True when it was attacked, and the rules stand still."""
    frame = look.frame
    on_mount = frame is not None and frame.pixels.shape[1::-1] == FRAME_SIZE and mounted(frame)
    sight = Sight(
        look.snapshot,
        nodes,
        new_frame,
        shift,
        mounted=on_mount,
        with_map=ways is not None,
        weight=read_weight(frame) if frame is not None and new_frame else None,
        zone=io.zone(),
    )
    query = None if look.frame is None else machine.ground_query(sight)
    if look.frame is not None and query is not None:
        sight = replace(sight, ground=likeness(look.frame.pixels, query))
    wanted = None if ways is None else machine.route_query(sight)
    if ways is not None and wanted is not None:
        route, note = ways.way(wanted)
        sight = replace(sight, route=route, route_note=note)
    step = machine.step(sight)
    for decision in step.decisions:
        match decision:
            case Click():
                clicked = io.click(look, decision)
                if clicked is Clicked.ENEMY and enemy is not None and enemy(decision):
                    continue
                match clicked:
                    case Clicked.SENT:
                        machine.click_sent(io.clock.stamp().monotonic_ns)
                    case Clicked.REFUSED:
                        machine.click_failed()
                    case Clicked.TAKEN | Clicked.ENEMY:
                        machine.click_failed(taken=True, node=not decision.ground)
            case Note():
                record(io, look, decision)
    return step


def record(io: AgentIO, look: Look, note: Note) -> None:
    io.record(look, note.kind, note.decision, note.reason, note.frames, note.expect)
