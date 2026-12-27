"""Finds what moves, by comparing three frames in a row (Issue #208).

The camera follows the character, so while it stands the ground stands too, and whatever differs in
the middle frame from both the one before and the one after was there only then: it moves. Comparing
with one frame alone would also show the place a thing has left. A creature moves a part at a time,
its head or its legs, so the parts of the last `KEEP_S` seconds are put together to one box, which
follows it when it walks off.

While the character walks everything moves, at different speeds near and far, and nothing can be
told apart this way: the answer is then `Unknown`, never an empty list, which means that nothing
moved. A thing that does not stir at all for `KEEP_S` is not found either.

It works on frames shrunk three times, some 4 ms each. The first frames after a walk give `Unknown`.
"""

from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.motion import FRAME_SIZE, Shift
from agl_agent.terrain.relief import SHRINK, terrain_in
from agl_contracts import ClientBox

STILL_PX: Final = 0.8
"""The picture stands when it moved less than this since the last frame."""
MAX_GAP_S: Final = 0.6
"""Frames further apart than this are not compared: the light and the clouds change too."""
MIN_CHANGE: Final = 6
"""A pixel changed when its grey value differs by more than this (of 255)."""
JOIN_PX: Final = 36
"""Changed pixels this close (client pixels) belong to one thing: a leg and the body."""
MIN_AREA_PX: Final = 250
"""Less change than this (client pixels, before joining) is a blade of grass or a spark."""
YIELD_TEXT: Final = (905, 170, 1030, 335)
"""Where "tin ore +3" floats up over the character while it gathers (x1, y1, x2, y2). Nothing is
looked for there: of a creature behind it the rest still shows."""
KEEP_S: Final = 2.0
"""A thing is remembered for this long after it last moved."""
SAME_PX: Final = 60
"""A change this close to a remembered box is the same thing."""
FEW_LOOKS: Final = 4
"""With fewer looks than this since the character stopped, the confidence counts as if there were
this many: one flash on the first look is not certain."""
NOW_S: Final = 0.5
"""Parts that moved within this time of the last one are put together wherever they are."""
STAYED: Final = 0.5
"""An older part is put to them when this share of it lies where they are: the thing stayed. Of one
that walks, the older parts lie behind it."""

type Pixels = NDArray[np.uint8]
type Edges = tuple[int, int, int, int]
"""x1, y1, x2, y2 in client pixels."""


class Why(StrEnum):
    """Why nothing can be said about a frame."""

    FIRST_FRAMES = "first_frames"
    """Three frames in a row are needed."""
    WALKING = "walking"
    """The picture moves, or it is not known how far."""
    GAP = "gap"
    """Too long since the last frame."""
    WRONG_SIZE = "wrong_size"


@dataclass(frozen=True, slots=True)
class Mover:
    """One thing that moves."""

    box: ClientBox
    confidence: float
    """How often it moved in the last looks, 0 to 1: a creature goes on, a flash does not."""
    idle_s: float
    """How long ago it last moved."""


@dataclass(frozen=True, slots=True)
class Movers:
    """What moves in the frame before the newest one; empty: nothing does."""

    found: tuple[Mover, ...]
    """The most certain first."""
    at_s: float
    """When the frame that this describes was taken, as given to `see`."""


@dataclass(frozen=True, slots=True)
class Unknown:
    why: Why


@dataclass(slots=True)
class _Track:
    boxes: deque[tuple[float, Edges]]
    """When a part of it moved, and where; the oldest first."""


class MoverWatch:
    """Takes the frames of one camera, in order. Not thread safe."""

    def __init__(self) -> None:
        self._views: deque[tuple[float, NDArray[np.int16]]] = deque(maxlen=3)
        self._tracks: list[_Track] = []
        self._looks: deque[float] = deque()
        """When the last looks that could tell were made."""

    def see(self, pixels: Pixels, shift: Shift | None, at_s: float) -> Movers | Unknown:
        """Take the next frame, with how far the picture moved since the one before."""
        height, width = pixels.shape[:2]
        if (width, height) != FRAME_SIZE:
            return self._lose(Why.WRONG_SIZE)
        lost: Unknown | None = None
        if self._views and at_s - self._views[-1][0] > MAX_GAP_S:
            lost = self._lose(Why.GAP)
        elif self._views and (shift is None or shift.length > STILL_PX):
            lost = self._lose(Why.WALKING)
        self._views.append((at_s, _shrunk(pixels)))
        if lost is not None:
            return lost
        if len(self._views) < 3:
            return Unknown(Why.FIRST_FRAMES)
        middle_s = self._views[1][0]
        self._looks.append(middle_s)
        while self._looks[0] < middle_s - KEEP_S:
            self._looks.popleft()
        self._follow(self._changed(pixels), middle_s)
        return Movers(self._movers(middle_s), middle_s)

    def _lose(self, why: Why) -> Unknown:
        self._views.clear()
        self._tracks.clear()
        self._looks.clear()
        return Unknown(why)

    def _changed(self, pixels: Pixels) -> list[Edges]:
        """The boxes of what differs in the middle view from both others."""
        before, middle, after = (view for _, view in self._views)
        moved = (np.abs(middle - before) > MIN_CHANGE) & (np.abs(middle - after) > MIN_CHANGE)
        moved &= terrain_in(pixels)
        x1, y1, x2, y2 = (edge // SHRINK for edge in YIELD_TEXT)
        moved[y1 : y2 + 1, x1 : x2 + 1] = False
        changed = moved.astype(np.uint8)
        side = JOIN_PX // SHRINK
        joined = cv2.dilate(changed, np.ones((side, side), np.uint8))
        count, labels = cv2.connectedComponents(joined)
        labels = np.where(moved, labels, 0)
        found: list[Edges] = []
        for label in range(1, count):
            rows, columns = np.nonzero(labels == label)
            if rows.size * SHRINK**2 < MIN_AREA_PX:
                continue
            x1, y1 = int(columns.min()) * SHRINK, int(rows.min()) * SHRINK
            x2, y2 = (int(columns.max()) + 1) * SHRINK, (int(rows.max()) + 1) * SHRINK
            found.append((x1, y1, x2, y2))
        return found

    def _follow(self, boxes: list[Edges], at_s: float) -> None:
        for box in boxes:
            near = [t for t in self._tracks if _gap(t.boxes[-1][1], box) <= SAME_PX]
            if near:
                near[0].boxes.append((at_s, box))
            else:
                self._tracks.append(_Track(deque([(at_s, box)])))
        for track in self._tracks:
            while track.boxes and track.boxes[0][0] < at_s - KEEP_S:
                track.boxes.popleft()
        self._tracks = [track for track in self._tracks if track.boxes]

    def _movers(self, at_s: float) -> tuple[Mover, ...]:
        movers = [
            Mover(
                _whole(track),
                len({s for s, _ in track.boxes}) / max(len(self._looks), FEW_LOOKS),
                at_s - track.boxes[-1][0],
            )
            for track in self._tracks
        ]
        return tuple(sorted(movers, key=lambda mover: -mover.confidence))


def _whole(track: _Track) -> ClientBox:
    """Where the thing is: the parts that moved last, and older ones as far as it stayed there."""
    last_s, box = track.boxes[-1]
    for at_s, part in reversed(track.boxes):
        if at_s >= last_s - NOW_S and _gap(box, part) <= SAME_PX:
            box = _both(box, part)
    now = box
    for _, part in track.boxes:
        if _shared(part, now) >= STAYED:
            box = _both(box, part)
    x1, y1, x2, y2 = box
    return ClientBox(x1=x1, y1=y1, x2=x2, y2=y2)


def _both(a: Edges, b: Edges) -> Edges:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _shared(part: Edges, box: Edges) -> float:
    """The share of `part` that lies in `box`."""
    across = min(part[2], box[2]) - max(part[0], box[0])
    down = min(part[3], box[3]) - max(part[1], box[1])
    if across <= 0 or down <= 0:
        return 0.0
    return across * down / ((part[2] - part[0]) * (part[3] - part[1]))


def _gap(a: Edges, b: Edges) -> float:
    """How far two boxes are apart; 0 when they touch."""
    across = max(a[0] - b[2], b[0] - a[2], 0)
    down = max(a[1] - b[3], b[1] - a[3], 0)
    return float(np.hypot(across, down))


def _shrunk(pixels: Pixels) -> NDArray[np.int16]:
    grey = cv2.cvtColor(pixels[..., :3], cv2.COLOR_BGR2GRAY)
    size = FRAME_SIZE[0] // SHRINK, FRAME_SIZE[1] // SHRINK
    return cv2.resize(grey, size, interpolation=cv2.INTER_AREA).astype(np.int16)
