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
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Final, Protocol

import cv2
import numpy as np

from agl_agent.nodes import NodeDetector, observe_frame
from agl_agent.policy.ground import likeness
from agl_agent.policy.machine import (
    Click,
    GatherMachine,
    GatherParams,
    Note,
    Sight,
    Step,
    clickable,
)
from agl_agent.policy.motion import FRAME_SIZE, PanEstimator, Shift, WorldPoint
from agl_agent.state.combat import mounted
from agl_agent.terrain import Chart, Ground, NoRoute, TerrainMapper, plan_route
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
LOWEST_WALKED: Final = -0.055
HIGHEST_WALKED: Final = 0.02
"""Heights that turned out to be passable, from 144 places measured before the character walked
over them (docs/trials/2026-12-26-terrain-detour.md). High ones stay obstacles."""
MIN_OBSTACLE_CELLS: Final = 8
WALKED_PX: Final = 15.0
BUMP_AHEAD_PX: Final = 100.0
BUMP_PX: Final = 85.0
"""Where the character is stopped, something about this big stands this far ahead, whatever the
parallax says: at night a boulder in the shade measures as flat ground (`recordings/i180/s30-02`)."""
TERRAIN_VAR: Final = "AGL_TERRAIN_DETOUR"
"""1: go round obstacles by the parallax map first (#180). Off by default: an experiment."""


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
        self._use_terrain = os.environ.get(TERRAIN_VAR) == "1"
        self.machine: GatherMachine | None = None

    def run(self, io: AgentIO) -> None:
        """Run until the machine finishes; exceptions from `io` end the run."""
        io.take_input()
        look = io.look()
        machine = GatherMachine(look.snapshot.ts, self.params)
        self.machine = machine
        view = View(self._detector)
        ways = Wayfinder() if self._use_terrain else None
        while True:
            started = self._perf_ns()
            new_frame, shift = view.move(look)
            if ways is not None and new_frame:
                ways.see(look, shift)
            nodes = view.nodes(io, look)
            step = gather_step(io, look, machine, nodes, new_frame, shift, ways)
            if step.finish:
                return
            elapsed = (self._perf_ns() - started) / 1e9
            io.wait(max(0.0, self._tick_s - elapsed))
            look = io.look()


def passable(chart: Chart, walked: Iterable[WorldPoint], bumps: Iterable[WorldPoint] = ()) -> Chart:
    """The map with what the character can walk on after all: ground a little low, where it has
    been, and single cells that stick out (unknown rather than an obstacle). `bumps` are places
    where something stopped it: obstacles."""
    cells = chart.cells.copy()
    obstacle = cells == Ground.OBSTACLE
    with np.errstate(invalid="ignore"):
        low = obstacle & (chart.heights >= LOWEST_WALKED) & (chart.heights < HIGHEST_WALKED)
    cells[low] = Ground.GROUND
    _, areas, stats, _ = cv2.connectedComponentsWithStats(
        (cells == Ground.OBSTACLE).astype(np.uint8), connectivity=8
    )
    sizes = np.asarray(stats)[:, cv2.CC_STAT_AREA]
    specks = (cells == Ground.OBSTACLE) & (sizes[np.asarray(areas)] < MIN_OBSTACLE_CELLS)
    cells[specks] = Ground.UNKNOWN
    disc = np.arange(-BUMP_PX, BUMP_PX + 1, 7.5)
    disc = np.stack(np.meshgrid(disc, disc), axis=-1).reshape(-1, 2)
    disc = disc[np.hypot(disc[:, 0], disc[:, 1]) <= BUMP_PX]
    for place in bumps:
        rows, columns, inside = chart.index(disc + np.array([place.x, place.y]))
        cells[rows[inside], columns[inside]] = Ground.OBSTACLE
    steps = np.array([-WALKED_PX, 0.0, WALKED_PX])
    around = np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
    for place in walked:
        rows, columns, inside = chart.index(around + np.array([place.x, place.y]))
        cells[rows[inside], columns[inside]] = Ground.GROUND
    return replace(chart, cells=cells)


class Wayfinder:
    """The obstacle map (`agl_agent.terrain`), kept up to date while the agent walks (#180)."""

    def __init__(self) -> None:
        self._mapper = TerrainMapper()
        self._walked: deque[WorldPoint] = deque(maxlen=400)
        """Where the character has been, in the map's world."""
        self._bumps: deque[WorldPoint] = deque(maxlen=20)
        """Where something stopped it."""

    def see(self, look: Look, shift: Shift | None) -> None:
        if look.frame is None:
            return
        self._mapper.see(look.frame.pixels, shift, look.snapshot.ts.monotonic_ns / 1e9)
        here = self._mapper.character
        if not self._walked or self._walked[-1].distance(here) > WALKED_PX / 2:
            self._walked.append(here)

    def way(self, goal: ClientPoint) -> tuple[tuple[ClientPoint, ...], str]:
        """Client points to click on the way to `goal`, where the character stands still, and a
        note for the decision record."""
        chart = self._mapper.chart()
        end, here = chart.to_world((goal.x, goal.y)), chart.character
        far = end.distance(here)
        if far > BUMP_AHEAD_PX + BUMP_PX:
            share = BUMP_AHEAD_PX / far
            bump = WorldPoint(here.x + (end.x - here.x) * share, here.y + (end.y - here.y) * share)
            if all(bump.distance(other) > BUMP_PX / 2 for other in self._bumps):
                self._bumps.append(bump)
        chart = passable(chart, self._walked, self._bumps)
        route = plan_route(chart, end)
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
) -> Step:
    """One step of the gathering rules on `look`, carried out."""
    frame = look.frame
    on_mount = frame is not None and frame.pixels.shape[1::-1] == FRAME_SIZE and mounted(frame)
    sight = Sight(look.snapshot, nodes, new_frame, shift, mounted=on_mount)
    query = None if look.frame is None else machine.ground_query(sight)
    if look.frame is not None and query is not None:
        sight = replace(sight, ground=likeness(look.frame.pixels, query))
    goal = None if ways is None else machine.route_goal(sight)
    if ways is not None and goal is not None:
        route, note = ways.way(goal)
        sight = replace(sight, route=route, route_note=note)
    step = machine.step(sight)
    for decision in step.decisions:
        match decision:
            case Click(at=at):
                if io.click(look, at, decision.decision, decision.reason, decision.expect):
                    machine.click_sent()
                else:
                    machine.click_failed()
            case Note():
                record(io, look, decision)
    return step


def record(io: AgentIO, look: Look, note: Note) -> None:
    io.record(look, note.kind, note.decision, note.reason, note.frames, note.expect)
