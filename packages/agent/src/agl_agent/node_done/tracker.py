"""Tell from frame after frame that the node being gathered is used up (Issue #88, option A).

One `NodeDoneTracker` follows one node, from the click that started gathering it. Each frame it
takes the screen-state snapshot and the node observations of the same frame:

    waiting  --gathering-->  gathering  --operable-->  settling
    settling: no live node near the character for `confirm_s` and `confirm_frames`
              -> `NodeDone` (and the tracker is finished)
    settling: a live node near the character for as long -> `RoundEnded` (the node is not empty;
              the game goes on gathering by itself or the agent clicks again)
    settling --gathering--> gathering (a pause between rounds)

Decisions behind it (Issue #88, 2026-12-23):

- The node panel ("tin ore 3/9") is not read: it hangs above the node, not at a fixed place, and
  the cast bar going away (`operable`) stands in for it (decision 1).
- "Near" is measured from the character, not from the click (tuned on `node_done_tune_v1`): the
  camera follows the player, so the character stays at one client position while the clicked
  point moves as the character walks; and a node under a mounted character is often not
  detected at all (recording i60/s14-04 frame 0088), so the gathered node cannot be tracked.
- Confirmation is by time and frame count together (decision 4): frame rates differ (the
  workbench's #55 clips run at 2 fps, #68 recordings at 4).

States other than `gathering` and `operable` (a panel open, a cast that is not gathering, a
target, unknown) neither confirm nor reset a settling run: the node near the character is still
there or not whatever the cast bar shows. The tracker emits nothing for them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

from agl_agent.state import GAME_LAYER, GATHERING, OPERABLE
from agl_contracts import ClientPoint, DetectedNode, FrameRef, NodeObservations, StateSnapshot

LIVE_LABELS: Final = frozenset({"ore_t3_tin_available"})
"""Classes of `tin_ore_v2` that mean a node can still be gathered (docs/models/tin_ore_v2.md).
The used-up class is not needed: its recall is 0.57 on the holdout set, against 1.0 for live
nodes, so "no live node" is the signal, not "a stump"."""


@dataclass(frozen=True, slots=True)
class NodeDoneParams:
    """The tracker's settings; the defaults are tuned on `node_done_tune_v1` (Issue #88)."""

    player: ClientPoint = field(default_factory=lambda: ClientPoint(x=960, y=470))
    """Where the character stands in the client area (the camera keeps it there)."""
    radius_px: float = 180.0
    """A live node whose box centre is this close to `player` counts as the gathered node.

    On `node_done_tune_v1` every setting from 120 to 230 px judges all 13 nodes right (with
    `confirm_s` up to 0.5 s): gathered nodes sit 76-124 px from `player`, other live nodes at
    least 172 px while the character stands still (2026-12-23). 180 is the middle."""
    confirm_s: float = 0.5
    """How long the settling run must last, from its first frame to its last. 0 to 0.5 s all
    work on the tune set; at 1 s one node is missed (the character walked on within a second)."""
    confirm_frames: int = 2
    """How many frames the settling run must have, at least."""
    min_node_confidence: float = 0.25
    """Live nodes below this are ignored (the live detection path's floor, Issue #87)."""
    start_timeout_s: float = 15.0
    """Give up when gathering has not started this long after the click."""

    def __post_init__(self) -> None:
        if self.radius_px <= 0 or self.confirm_s < 0 or self.start_timeout_s <= 0:
            raise ValueError("radius and timeout must be positive, confirm_s not negative")
        if self.confirm_frames < 1:
            raise ValueError("confirm_frames must be at least 1")


class Phase(StrEnum):
    WAITING = "waiting"
    """Clicked; gathering has not been seen yet."""
    GATHERING = "gathering"
    SETTLING = "settling"
    """The cast bar went away; deciding whether the node is used up."""
    DONE = "done"
    GAVE_UP = "gave_up"
    """Gathering never started within `start_timeout_s`."""


@dataclass(frozen=True, slots=True)
class NodeDone:
    """The node is used up (Issue #88, criterion 1)."""

    last_gathering: FrameRef
    """The last frame that showed the node being gathered."""
    first_settled: FrameRef
    """The first frame of the run with the cast bar gone and no live node near the character."""
    last_settled: FrameRef
    """The frame that completed the run: the event happens here."""
    confidence: float
    """The lowest `operable` confidence of the state tree over the run."""
    settled_frames: int
    settled_s: float

    @property
    def frames(self) -> tuple[FrameRef, ...]:
        """The frames to cite in a `node_done` decision record, oldest first."""
        return (self.last_gathering, self.first_settled, self.last_settled)


@dataclass(frozen=True, slots=True)
class RoundEnded:
    """The cast bar went away but the node near the character is still live: not used up."""

    frame: FrameRef
    """The frame that completed the run."""
    node: DetectedNode
    """The live node seen near the character in that frame."""


type TrackerEvent = NodeDone | RoundEnded


@dataclass(slots=True)
class _Run:
    """Consecutive settling frames that agree (all with or all without a live node near)."""

    live: bool
    first: FrameRef
    first_ns: int
    frames: int
    last_ns: int
    min_confidence: float
    reported: bool = False


class NodeDoneTracker:
    """Follows one node from the click to `NodeDone` (or gives up). Not thread-safe."""

    def __init__(self, clicked_ns: int, params: NodeDoneParams | None = None) -> None:
        """`clicked_ns` is the monotonic time of the click, on the snapshots' clock."""
        self.params = params or NodeDoneParams()
        self._clicked_ns = clicked_ns
        self._phase = Phase.WAITING
        self._last_gathering: FrameRef | None = None
        self._run: _Run | None = None
        self._done: NodeDone | None = None
        self._last_frame_id: int | None = None

    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def done(self) -> NodeDone | None:
        return self._done

    def update(self, snapshot: StateSnapshot, nodes: NodeObservations) -> TrackerEvent | None:
        """Take one frame's snapshot and node observations; return an event when one happens.

        A repeat of the frame just taken (a second snapshot of it) is ignored."""
        if snapshot.frame is None or snapshot.frame.frame_id != nodes.frame.frame_id:
            raise ValueError("the snapshot and the node observations must be of the same frame")
        if self._phase in (Phase.DONE, Phase.GAVE_UP):
            return None
        # The workbench can make several snapshots of one captured frame; each frame counts once.
        if snapshot.frame.frame_id == self._last_frame_id:
            return None
        self._last_frame_id = snapshot.frame.frame_id
        now = snapshot.ts.monotonic_ns
        state, confidence = _game_state(snapshot)
        if state == GATHERING:
            self._phase = Phase.GATHERING
            self._last_gathering = snapshot.frame
            self._run = None
            return None
        if self._phase is Phase.WAITING:
            if (now - self._clicked_ns) / 1e9 > self.params.start_timeout_s:
                self._phase = Phase.GAVE_UP
            return None
        if state != OPERABLE or confidence is None:
            return None  # neither confirms nor resets a run (module docstring)
        self._phase = Phase.SETTLING
        near = self.live_node_near(nodes)
        run = self._run
        if run is None or run.live != (near is not None):
            run = _Run(
                live=near is not None,
                first=snapshot.frame,
                first_ns=now,
                frames=0,
                last_ns=now,
                min_confidence=confidence,
            )
            self._run = run
        run.frames += 1
        run.last_ns = now
        run.min_confidence = min(run.min_confidence, confidence)
        settled_s = (run.last_ns - run.first_ns) / 1e9
        if run.frames < self.params.confirm_frames or settled_s < self.params.confirm_s:
            return None
        if near is not None:
            if run.reported:
                return None
            run.reported = True
            return RoundEnded(frame=snapshot.frame, node=near)
        assert self._last_gathering is not None  # SETTLING is only reached from GATHERING
        self._phase = Phase.DONE
        self._done = NodeDone(
            last_gathering=self._last_gathering,
            first_settled=run.first,
            last_settled=snapshot.frame,
            confidence=run.min_confidence,
            settled_frames=run.frames,
            settled_s=settled_s,
        )
        return self._done

    def live_node_near(self, nodes: NodeObservations) -> DetectedNode | None:
        """The most confident live node whose box centre is within the radius of the character."""
        player = self.params.player
        for node in nodes.nodes:  # highest confidence first
            if node.label not in LIVE_LABELS or node.confidence < self.params.min_node_confidence:
                continue
            centre = node.box.center
            if math.hypot(centre.x - player.x, centre.y - player.y) <= self.params.radius_px:
                return node
        return None


def _game_state(snapshot: StateSnapshot) -> tuple[str | None, float | None]:
    """The game layer's state and confidence, or (None, None) when the tree did not reach it."""
    for layer in snapshot.path:
        if layer.layer == GAME_LAYER:
            return layer.state, layer.confidence
    return None, None
