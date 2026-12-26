"""The map of the ground around the character, built up while it walks (Issue #166).

`TerrainMapper` takes every frame with the picture's shift. Once the character has walked far
enough it measures the relief (`relief`) against an earlier frame and adds the heights to a grid
that stays fixed in the world, so a rock that was hidden or unclear in one pair is filled in by
the next. `TerrainMapper.chart` gives the result: each cell is ground, an obstacle or unknown,
with its height and where that came from.

- Heights are averaged with the square of the walk as the weight: the error of a height is about
  a fixed number of pixels over the length of the walk.
- An obstacle is anything that is not level with the ground: higher (rocks, trees, cliffs) or
  clearly lower (a drop; a shallow pit can be walked through, `LOWEST_GROUND`). Level means as high
  as the ground nearby (`_bumps`). A ramp to another level counts as an obstacle too.
- A few cells that stick out alone are unknown: noise more often than a rock (`OBSTACLE_CELLS`).
- Colour (`_by_colour`) only fills cells the parallax left unknown, only in the current picture,
  and only when that colour clearly belongs to one side; it never changes a measured cell.
- Where the character itself walked is ground, whatever the heights and colours say (Issue #178):
  a shallow pit looks like an obstacle until somebody has walked through it.
- So is what belongs with its way: the closed regions of the picture that the way leads through, up
  to 120 px beside it (`outline.walked_regions`, Issue #188), once a way is planned.
- Where something stopped the character is an obstacle, whatever was measured (`stopped`, Issue
  #180), except for the cells it walked over.
- Every ore the detector finds is an obstacle with its foot (`things`, Issue #184): it is too low
  for the parallax, above all once the ore is used up, but it stops the character. Its closed
  outline is looked for once in the picture (`outline.ore_outline`, Issue #188); until it is found,
  or when it cannot be, a fixed margin around the detector's box stands for it.
- Parallax finds the middle and the top of a big rock better than its rim. Before a way is planned,
  `outlined` decides for each closed region of the picture whether it is raised (`outline`, Issue
  #188). This takes too long for every frame. The outlines are kept on a grid `FINE` times finer
  than the heights, about as fine as the picture; `Chart` has that finer grid throughout.
- What looks like an obstacle on too little data is unknown (`OBSTACLE_WEIGHT`).
- The grid follows the character and has a fixed size; cells not seen for `KEEP_S` are dropped.
  On a slope the heights already in the map are lowered by as much as the character climbed
  (`Relief.climb`, Issue #190), so that all of them are above the ground it stands on now.
  A measurement that fails is thrown away and the map stays, but the earlier frames are not
  compared with again. `MAX_MISSES` failures in a row, as in the middle of a ramp, clear what
  was measured, but not where the character walked: the picture's shift still tells its place
  (Issue #188). A shift that is unknown, or over a long time (`SURE_SHIFT_S`), has to be confirmed
  against the last frame (`_bridge`, Issue #193); else everything is cleared. So it is in a new
  zone.
  `TerrainMapper.cleared` says why.

Coordinates: `WorldPoint` in world pixels, relative to where this mapper started (or was last
cleared). The mapper keeps its own position, corrected by the ground itself at every measurement;
it drifts apart from the agent's odometer, so convert between the two by client pixels.
A thing with height covers the ground behind it, so its cells reach further up the picture than
its foot: that ground is hidden, not known to be free.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.motion import Shift, WorldPoint
from agl_agent.terrain.camera import Points, to_client, to_ground
from agl_agent.terrain.outline import (
    Box,
    closed_regions,
    ore_outline,
    raised_regions,
    walked_regions,
)
from agl_agent.terrain.relief import (
    FRAME_SIZE,
    GROUND,
    HEIGHT,
    MAX_WALK_PX,
    NO_HUD,
    SHRINK,
    WIDTH,
    Image,
    Mask,
    Reason,
    Relief,
    Unusable,
    View,
    measure,
    shrink,
    walk_across_a_gap,
)

CELL_PX: Final = 15
"""World pixels a measured cell: about a quarter of the character's width."""
SIZE: Final = 176
"""Cells a side, the character in the middle: 2640 world pixels, a little more than a frame."""
FINE: Final = 3
"""Cells of the outlines, and of a `Chart`, a side of a measured cell."""
FINE_PX: Final = CELL_PX // FINE
"""World pixels a cell of a `Chart`: a pixel of the shrunken view shows three to five."""
FINE_SIZE: Final = SIZE * FINE
KEEP_S: Final = 120.0
"""Cells not measured for this long are dropped."""
KEY_STEP_PX: Final = 20.0
"""A frame is kept, and measured, once the character walked this far since the last one."""
KEY_FRAMES: Final = 10
"""Frames kept to measure against."""
BEST_WALK_PX: Final = 110.0
"""The earlier frame nearest to this far back is used: longer walks measure low things better but
leave more of the picture unmatched. This and the thresholds below were tuned on the frames
labelled for #113."""
NEAR_WALK_PX: Final = 50.0
"""No measurement before the character walked this far."""
OBSTACLE_HEIGHT: Final = 0.02
"""Higher than this is an obstacle."""
LOWEST_GROUND: Final = -0.055
"""Lower than this is an obstacle. Of 144 places measured before the character walked over them the
lowest was -0.057, in a shallow pit (docs/trials/2026-12-26-terrain-detour.md); no real drop has
been measured yet."""
OBSTACLE_CELLS: Final = 8
"""Fewer obstacle cells than this in one piece are unknown instead: widened by the character's
width, single cells would close a way that is open."""
ROLLING_HEIGHT: Final = 0.03
"""Ground may rise and fall this much over the picture (`_bumps`)."""
ROLLING_CELLS: Final = 14.0
"""How far around a cell its level is taken from: the sigma of the weights, in cells."""
OBSTACLE_WEIGHT: Final = 0.5
"""A cell needs this much weight (`_add`: 1 is a walk of 100 px) to count as an obstacle, else it is
unknown. The first measurement after a start is over some 55 px (0.3): one error in the walk then
tilts half the picture into an obstacle."""
CLEAR_HEIGHT: Final = 0.1
"""Beyond this, up or down, a cell is an obstacle on any weight. On the frame where that error was
seen (`i172/s29-03`) it made ground look up to 0.08 high; the mountain there began at 0.1."""
SURE_SHIFT_S: Final = 0.4
"""The picture's shift is taken as it is when the last frame is no older than this. On the run it
was never unknown or wrong after 0.25 s; after 0.5 s it was unknown in one case of six and more
than 25 px off in one of thirteen, and it once was 200 px off after 1.25 s."""
SAME_SHIFT_PX: Final = 20.0
"""Two measurements of one shift that differ by less than this agree."""
MAX_MISSES: Final = 4
"""This many measurements in a row that fail mean the heights no longer fit: about a second of
walking. Stepping into a pit or out of it takes two."""
WALKED_PX: Final = 20.0
"""Cells whose middle the character passed within this distance count as walked: a little less than
half its width, so that a rock it brushed past stays one."""
STOP_AHEAD_PX: Final = 100.0
STOP_PX: Final = 85.0
"""Where the character is stopped, something about this big (radius) stands this far ahead, whatever
the parallax says: a boulder in the shade measures as flat ground (`recordings/i180/s30-02`)."""
NEAR_STOP_AHEAD_PX: Final = 60.0
NEAR_STOP_PX: Final = 40.0
"""The same on a short walk, between places close by: a gap too narrow for the character."""
MIDDLES: Final[Points] = (
    np.dstack(np.meshgrid(np.arange(SIZE), np.arange(SIZE))).astype(np.float64) + 0.5
)
"""The middle of each cell as (column, row), in cells from the corner of the grid."""
FINE_MIDDLES: Final[Points] = (
    np.dstack(np.meshgrid(np.arange(FINE_SIZE), np.arange(FINE_SIZE))).astype(np.float64) + 0.5
)
"""The same for the fine cells."""
MIN_PIXELS: Final = 4
"""Pixels of the shrunken frame a cell needs in one measurement (it covers about 25)."""

THING_SIDE_PX: Final = 22
THING_UP_PX: Final = 6
THING_DOWN_PX: Final = 25
"""Without an outline: how far the foot of an ore reaches beyond the detector's box, which holds
only the crystals, in client pixels, judged by eye on 11 boxes (#184)."""

OUTLINE_STEP_PX: Final = 5.0
"""An outline is used again until the character has moved this far or something was measured."""
SAME_ORE_PX: Final = 45.0
"""An ore this near to where one is remembered is that one."""
ORE_AGAIN_PX: Final = 60.0
"""An ore whose outline was not found is tried again once the character has moved this far."""
ORE_CLEAR: Final = 0.9
"""This much of an ore and its surroundings must be clear of the HUD and the character before its
outline is looked for."""

COLOUR_BINS: Final = 32
COLOUR_SURE: Final = 0.85
"""How clearly a colour must belong to ground or to obstacles before it fills a cell."""
COLOUR_PIXELS: Final = 2000
"""Measured pixels each side needs before colours are compared at all."""


class Ground(IntEnum):
    """What a cell is."""

    UNKNOWN = 0
    GROUND = 1
    OBSTACLE = 2


class Source(IntEnum):
    """How a cell was judged."""

    NONE = 0
    PARALLAX = 1
    COLOUR = 2
    WALKED = 3
    """The character has been there."""
    STOPPED = 4
    """Something there stopped the character."""
    THING = 5
    """An ore the detector found, with its foot."""
    OUTLINE = 6
    """In a closed region of the picture that is raised; or ground, in one that is not although it
    was measured so, or in one that the character walked through."""


@dataclass(frozen=True, slots=True)
class Chart:
    """The map at one moment. Rows go down (y), columns right (x), like the client area."""

    cells: NDArray[np.uint8]
    """`Ground` of each cell."""
    sources: NDArray[np.uint8]
    """`Source` of each cell."""
    heights: NDArray[np.float32]
    """Height as a share of the camera's height (`relief`); NaN where not measured."""
    corner: tuple[int, int]
    """(column, row) in the world of the cell at [0, 0]."""
    character: WorldPoint
    cell_px: int = FINE_PX
    """World pixels a cell."""

    def index(self, places: Points) -> tuple[NDArray[np.intp], NDArray[np.intp], Mask]:
        """(rows, columns, inside) of world places; clipped to the grid where outside."""
        columns = np.floor(places[..., 0] / self.cell_px).astype(np.intp) - self.corner[0]
        rows = np.floor(places[..., 1] / self.cell_px).astype(np.intp) - self.corner[1]
        height, width = self.cells.shape
        inside = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
        return (
            np.clip(rows, 0, height - 1),
            np.clip(columns, 0, width - 1),
            np.asarray(inside, dtype=np.bool_),
        )

    def at(self, place: WorldPoint) -> tuple[Ground, Source]:
        rows, columns, inside = self.index(np.array([[place.x, place.y]]))
        if not inside[0]:
            return Ground.UNKNOWN, Source.NONE
        where = rows[0], columns[0]
        return Ground(int(self.cells[where])), Source(int(self.sources[where]))

    def centre(self, row: int, column: int) -> WorldPoint:
        return WorldPoint(
            (self.corner[0] + column + 0.5) * self.cell_px,
            (self.corner[1] + row + 0.5) * self.cell_px,
        )

    def to_world(self, client: tuple[float, float]) -> WorldPoint:
        """The world place that shows at a client pixel of the current frame."""
        x, y = to_ground(np.array(client, dtype=np.float64))
        return WorldPoint(self.character.x + float(x), self.character.y + float(y))

    def to_client(self, place: WorldPoint) -> tuple[float, float]:
        """Where a world place shows in the current frame (may be off it), in client pixels."""
        offset = np.array([place.x - self.character.x, place.y - self.character.y])
        x, y = to_client(offset)
        return float(x), float(y)


@dataclass(frozen=True, slots=True)
class _Key:
    view: View
    at: WorldPoint
    level: float
    """How high the character stood, as a share of the camera's height (`TerrainMapper._level`)."""


@dataclass(slots=True)
class _Ore:
    """An ore the detector found."""

    place: WorldPoint
    """Where the bottom of its box shows."""
    box: Box
    seen_s: float
    cells: NDArray[np.intp]
    """(column, row) in the world of the fine cells it covers, shape (n, 2)."""
    outlined: bool = False
    tried_at: WorldPoint | None = None
    """Where the character was when its outline was last looked for in vain."""


class TerrainMapper:
    """Builds the map from the frames of one run. Not thread safe, sends nothing."""

    def __init__(self) -> None:
        self._zone: str | None = None
        self.cleared: tuple[float, Unusable] | None = None
        """When, and why, the map or what it had measured was last cleared; None when it never
        was."""
        self._clear()

    def _clear(self) -> None:
        self._at = WorldPoint(0.0, 0.0)
        self._keys: deque[_Key] = deque(maxlen=KEY_FRAMES)
        self._view: View | None = None
        self._pixels: Image | None = None
        """The last frame at full size, for the ores."""
        self._corner = (-SIZE // 2, -SIZE // 2)
        self._weight = np.zeros((SIZE, SIZE), dtype=np.float32)
        self._sum = np.zeros((SIZE, SIZE), dtype=np.float32)
        self._seen_s = np.full((SIZE, SIZE), -math.inf, dtype=np.float64)
        self._walked_s = np.full((SIZE, SIZE), -math.inf, dtype=np.float64)
        self._stopped_s = np.full((SIZE, SIZE), -math.inf, dtype=np.float64)
        self._ores: list[_Ore] = []
        self._rims_s = np.full((FINE_SIZE, FINE_SIZE), -math.inf, dtype=np.float64)
        """When the outline of something raised took a fine cell in ..."""
        self._cuts_s = np.full((FINE_SIZE, FINE_SIZE), -math.inf, dtype=np.float64)
        """... or found that it is ground."""
        self._outlined_at: WorldPoint | None = None
        """Where the outlines were last drawn; None when something was measured since."""
        self._now_s = -math.inf
        self._misses = 0
        self._level: float = 0.0
        """How high the character stands, from where the map began; the heights are above it."""
        self._marked = self._at
        """Up to where the character's way is marked on the map."""

    def _lose(self, why: Unusable, at_s: float) -> Unusable:
        self._clear()
        self.cleared = (at_s, why)
        return why

    def _lose_heights(self, why: Unusable, at_s: float) -> None:
        """Forget what was measured and the outlines made from it, but not the character's place,
        its way, what stopped it and the ores: those rest on the picture's shift, which is known."""
        self._weight[:] = self._sum[:] = 0.0
        self._seen_s[:] = self._rims_s[:] = self._cuts_s[:] = -math.inf
        self._keys.clear()
        self._misses = 0
        self._outlined_at = None
        self.cleared = (at_s, why)

    @property
    def character(self) -> WorldPoint:
        return self._at

    def see(
        self,
        pixels: NDArray[np.uint8],
        shift: Shift | None,
        at_s: float,
        zone: str | None = None,
        *,
        mounted: bool = False,
    ) -> Relief | Unusable:
        """Take the next frame (BGRA or BGR) with how far the picture moved since the last one.

        Returns what was measured on it, or why nothing was; the map keeps what it had, except
        where the module docstring says it is cleared. `zone` None means "not read", not a change.
        """
        view = shrink(pixels, mounted=mounted)
        if isinstance(view, Unusable):
            return self._lose(view, at_s)
        seen = self.see_view(view, shift, at_s, zone)
        self._pixels = pixels
        return seen

    def see_view(
        self, view: View, shift: Shift | None, at_s: float, zone: str | None = None
    ) -> Relief | Unusable:
        """`see` for a frame that is already shrunk."""
        if zone is not None:
            if self._zone is not None and zone != self._zone:
                self._lose(Unusable(Reason.NEW_ZONE, zone), at_s)
            self._zone = zone
        if self._view is None:
            return self._start(view, Reason.FIRST_FRAME, at_s)
        if shift is None or at_s - self._now_s > SURE_SHIFT_S:
            shift = self._bridge(view, shift)
        if shift is None:
            why = self._lose(Unusable(Reason.LOST), at_s)
            self._start(view, Reason.LOST, at_s)
            return why

        self._view = view
        self._pixels = None
        self._now_s = at_s
        self._at = WorldPoint(self._at.x - shift.dx, self._at.y - shift.dy)
        self._forget(at_s)
        since = self._keys[-1].at.distance(self._at)
        if since < KEY_STEP_PX:
            self._mark_walked(at_s)
            return Unusable(Reason.SHORT_WALK, f"{since:.0f} px since the last measurement")
        relief = self._measure(view)
        self._follow()
        self._mark_walked(at_s)
        if isinstance(relief, Relief):
            self._misses = 0
            self._add(relief, at_s)
        elif relief.reason not in (Reason.SHORT_WALK, Reason.LONG_WALK):
            self._misses += 1
            if self._misses >= MAX_MISSES:
                self._lose_heights(relief, at_s)
                self._start(view, relief.reason, at_s)
                return relief
            self._keys.clear()
        self._keys.append(_Key(view, self._at, self._level))
        return relief

    def _bridge(self, view: View, shift: Shift | None) -> Shift | None:
        """How far the picture moved since the last frame, when that is long ago: `shift` is then
        often unknown, and now and then wrong (Issue #193). None unless something confirms it: the
        relief, or two ways of measuring the shift that agree."""
        if self._view is None:
            return None
        x, y = walk_across_a_gap(self._view, view)
        relief = measure(self._view, view, (x, y))
        if isinstance(relief, Relief):
            return Shift(-relief.walk[0], -relief.walk[1])
        if shift is not None and math.hypot(shift.dx + x, shift.dy + y) < SAME_SHIFT_PX:
            return shift
        return None

    def _start(self, view: View, reason: Reason, at_s: float) -> Unusable:
        self._view = view
        self._now_s = at_s
        self._keys.append(_Key(view, self._at, self._level))
        return Unusable(reason)

    def _measure(self, view: View) -> Relief | Unusable:
        """The relief against the kept frame at the best distance; corrects the position."""
        far = [k for k in self._keys if NEAR_WALK_PX <= k.at.distance(self._at) <= MAX_WALK_PX]
        if not far:
            return Unusable(Reason.SHORT_WALK, "no earlier frame at a useful distance")
        key = min(far, key=lambda k: abs(k.at.distance(self._at) - BEST_WALK_PX))
        relief = measure(key.view, view, (self._at.x - key.at.x, self._at.y - key.at.y))
        if isinstance(relief, Relief):
            self._at = WorldPoint(key.at.x + relief.walk[0], key.at.y + relief.walk[1])
            self._stand_at(key.level + relief.climb)
        return relief

    def _stand_at(self, level: float) -> None:
        """The character stands this high now: the heights so far are above another ground."""
        if level != self._level:
            self._sum -= self._weight * np.float32(level - self._level)
            self._level = level

    def _follow(self) -> None:
        """Move the grid so that the character is in the middle again."""
        corner = (
            math.floor(self._at.x / CELL_PX) - SIZE // 2,
            math.floor(self._at.y / CELL_PX) - SIZE // 2,
        )
        columns, rows = corner[0] - self._corner[0], corner[1] - self._corner[1]
        if (columns, rows) == (0, 0):
            return
        self._corner = corner
        self._weight = _moved(self._weight, rows, columns, 0.0)
        self._sum = _moved(self._sum, rows, columns, 0.0)
        self._seen_s = _moved(self._seen_s, rows, columns, -math.inf)
        self._walked_s = _moved(self._walked_s, rows, columns, -math.inf)
        self._stopped_s = _moved(self._stopped_s, rows, columns, -math.inf)
        self._rims_s = _moved(self._rims_s, rows * FINE, columns * FINE, -math.inf)
        self._cuts_s = _moved(self._cuts_s, rows * FINE, columns * FINE, -math.inf)

    def _mark_walked(self, at_s: float) -> None:
        """Mark the way since the last mark, a straight line."""
        start, self._marked = self._marked, self._at
        way = np.array([self._at.x - start.x, self._at.y - start.y])
        middles = (MIDDLES + np.array(self._corner)) * CELL_PX - np.array([start.x, start.y])
        share = (middles @ way) / max(float(way @ way), 1e-9)
        off = middles - np.clip(share, 0.0, 1.0)[..., None] * way
        self._walked_s[np.hypot(off[..., 0], off[..., 1]) <= WALKED_PX] = at_s

    def stopped(self, goal: WorldPoint) -> None:
        """Something stopped the character on its way to `goal`: mark what must stand ahead. A goal
        too near for anything to stand before it marks nothing."""
        self._follow()
        way = np.array([goal.x - self._at.x, goal.y - self._at.y])
        far = float(np.hypot(*way))
        ahead_px, size_px = STOP_AHEAD_PX, STOP_PX
        if far <= STOP_AHEAD_PX + STOP_PX:
            ahead_px, size_px = NEAR_STOP_AHEAD_PX, NEAR_STOP_PX
        if far < ahead_px:
            return
        ahead = np.array([self._at.x, self._at.y]) + way * (ahead_px / far)
        off = (MIDDLES + np.array(self._corner)) * CELL_PX - ahead
        self._stopped_s[np.hypot(off[..., 0], off[..., 1]) <= size_px] = self._now_s

    def things(self, boxes: Sequence[Box]) -> None:
        """Mark each ore, from the detector's boxes in the last frame. It stays marked as long as a
        measured cell does, seen again or not: a used ore is often not detected. The outline of one
        new ore is looked for (some 70 ms); the others wait for the next frame or `outlined`."""
        self._follow()
        for box in boxes:
            x, y = to_ground(np.array([(box[0] + box[2]) / 2, box[3]], dtype=np.float64))
            place = WorldPoint(self._at.x + float(x), self._at.y + float(y))
            ore = min(self._ores, key=lambda o: o.place.distance(place), default=None)
            if ore is None or ore.place.distance(place) > SAME_ORE_PX:
                self._ores.append(_Ore(place, box, self._now_s, self._around(box)))
                continue
            ore.seen_s, ore.box = self._now_s, box
            if not ore.outlined:
                ore.place, ore.cells = place, self._around(box)
        self._outline_ores(1)

    def _around(self, box: Box) -> NDArray[np.intp]:
        """The fine cells of an ore without an outline: the box and a fixed margin."""
        cells, client = self._cells_in(_with_margin(box))
        x1, y1, x2, y2 = _with_margin(box)
        x, y = client[:, 0], client[:, 1]
        return cells[(x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)]

    def _outline_ores(self, most: int | None = None) -> None:
        """Look for the outlines still missing of the ores in the last frame, `most` at a time."""
        if self._pixels is None:
            return
        for ore in self._ores:
            if ore.outlined or ore.seen_s != self._now_s or not self._in_the_clear(ore.box):
                continue
            if ore.tried_at is not None and ore.tried_at.distance(self._at) <= ORE_AGAIN_PX:
                continue
            if most is not None:
                if most == 0:
                    return
                most -= 1
            ore.tried_at = self._at
            found = ore_outline(self._pixels, ore.box)
            if found is None:
                continue
            height, width = found.mask.shape
            edges = found.x, found.y, found.x + width, found.y + height
            cells, client = self._cells_in(edges)
            columns = np.floor(client[:, 0]).astype(np.intp) - found.x
            rows = np.floor(client[:, 1]).astype(np.intp) - found.y
            inside = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
            inside[inside] = found.mask[rows[inside], columns[inside]]
            ore.cells, ore.outlined = cells[inside], True

    def _in_the_clear(self, box: Box) -> bool:
        x1, y1, x2, y2 = _with_margin(box)
        if self._view is None or x1 < 0 or y1 < 0 or x2 > FRAME_SIZE[0] or y2 > FRAME_SIZE[1]:
            return False
        rows = slice(int(y1) // SHRINK, int(y2) // SHRINK + 1)
        columns = slice(int(x1) // SHRINK, int(x2) // SHRINK + 1)
        return float(self._view.terrain[rows, columns].mean()) >= ORE_CLEAR

    def _cells_in(self, part: Box) -> tuple[NDArray[np.intp], Points]:
        """The fine cells that show in this part of the client area, and a little around it, as
        (column, row) in the world; and the client pixels where their middles show."""
        x1, y1, x2, y2 = part
        corners = np.array([(x, y) for x in (x1, x2) for y in (y1, y2)], dtype=np.float64)
        corners = (to_ground(corners) + np.array([self._at.x, self._at.y])) / FINE_PX
        columns, rows = (
            np.arange(math.floor(corners[:, i].min()), math.floor(corners[:, i].max()) + 1)
            for i in range(2)
        )
        cells = np.asarray(np.dstack(np.meshgrid(columns, rows)).reshape(-1, 2), dtype=np.intp)
        middles = (cells + 0.5) * FINE_PX - np.array([self._at.x, self._at.y])
        return cells, to_client(np.asarray(middles, dtype=np.float64))

    def _ore_cells(self) -> Mask:
        """The fine cells of the grid that belong to an ore."""
        marked = np.zeros((FINE_SIZE, FINE_SIZE), dtype=np.bool_)
        for ore in self._ores:
            at = ore.cells - np.array(self._corner) * FINE
            columns, rows = at[((at >= 0) & (at < FINE_SIZE)).all(axis=1)].T
            marked[rows, columns] = True
        return marked

    def outlined(self) -> Chart:
        """The map to plan a way on: `chart` with every closed region of the last frame judged as a
        whole, and the outlines of the ores in it. Takes about half a second unless nothing changed
        since the last time. The outlines stay on the map, so `chart` has them from then on too."""
        self._follow()
        self._outline_ores()
        at = self._outlined_at
        if self._view is not None and (at is None or at.distance(self._at) > OUTLINE_STEP_PX):
            self._draw_outlines(self._view)
            self._outlined_at = self._at
        return self.chart()

    def _draw_outlines(self, view: View) -> None:
        cells, sources, _ = self._measured()
        where = self._cells_of_pixels()
        pixels = cells.ravel()[where]
        region = closed_regions(view.colours)
        walkable = walked_regions(
            region, np.asarray(sources.ravel()[where] == Source.WALKED, dtype=np.bool_)
        )
        ores = self._ore_cells()
        rows, columns, shown = self._pixels_of_cells()
        # The ores have outlines of their own; as rocks they would grow into the ground around.
        ore_pixels = ores.ravel()[self._cells_of_pixels(FINE)]
        raised = raised_regions(
            view.colours,
            region,
            np.asarray((pixels == Ground.OBSTACLE) & ~ore_pixels, dtype=np.bool_),
            np.asarray(pixels == Ground.GROUND, dtype=np.bool_),
            view.terrain,
            np.asarray(NO_HUD & ~view.terrain, dtype=np.bool_),
        )
        free = shown & walkable[rows, columns]
        if raised is None:  # too little was measured to say more
            self._rims_s[free] = -math.inf
            self._cuts_s[free] = self._now_s
            return
        raised &= ~walkable
        inside = shown & raised[rows, columns]
        # Behind the character, what was measured before it stood there counts for more.
        outside = shown & view.terrain[rows, columns] & ~raised[rows, columns]
        self._rims_s[free | outside] = -math.inf
        self._cuts_s[inside] = -math.inf
        self._rims_s[inside] = self._now_s
        measured = (_finer(cells) == Ground.OBSTACLE) & (_finer(sources) != Source.WALKED)
        self._cuts_s[free | (outside & measured)] = self._now_s

    def _add(self, relief: Relief, at_s: float) -> None:
        self._outlined_at = None
        where = self._cells_of_pixels()[relief.known]
        count = np.bincount(where, minlength=SIZE * SIZE).reshape(SIZE, SIZE)
        total = np.bincount(
            where, weights=relief.height[relief.known], minlength=SIZE * SIZE
        ).reshape(SIZE, SIZE)
        enough = count >= MIN_PIXELS
        weight = (relief.walked_px / 100.0) ** 2
        self._weight[enough] += weight
        self._sum[enough] += (weight * total[enough] / count[enough]).astype(np.float32)
        self._seen_s[enough] = at_s

    def _cells_of_pixels(self, fine: int = 1) -> NDArray[np.intp]:
        """For each pixel of a view, the flat index of the cell it shows, in a grid of measured
        cells or one `fine` times finer. The grid is larger than the picture and centred on the
        character, so every pixel has one."""
        columns = np.floor((GROUND[..., 0] + self._at.x) * fine / CELL_PX).astype(np.intp)
        rows = np.floor((GROUND[..., 1] + self._at.y) * fine / CELL_PX).astype(np.intp)
        columns = np.clip(columns - self._corner[0] * fine, 0, SIZE * fine - 1)
        rows = np.clip(rows - self._corner[1] * fine, 0, SIZE * fine - 1)
        return np.asarray(rows * SIZE * fine + columns, dtype=np.intp)

    def _pixels_of_cells(self) -> tuple[NDArray[np.intp], NDArray[np.intp], Mask]:
        """For each fine cell, (row, column) of the pixel of a view that shows its middle, and
        whether one does. Asked this way round no cell is left out where the picture is far away."""
        middles = (FINE_MIDDLES + np.array(self._corner) * FINE) * FINE_PX
        client = to_client(middles - np.array([self._at.x, self._at.y]))
        client = np.nan_to_num(client, nan=-1.0) // SHRINK
        columns, rows = client[..., 0], client[..., 1]
        shown = (columns >= 0) & (columns < WIDTH) & (rows >= 0) & (rows < HEIGHT)
        return (
            np.clip(rows, 0, HEIGHT - 1).astype(np.intp),
            np.clip(columns, 0, WIDTH - 1).astype(np.intp),
            np.asarray(shown, dtype=np.bool_),
        )

    def _forget(self, at_s: float) -> None:
        old = self._seen_s < at_s - KEEP_S
        self._weight[old] = 0.0
        self._sum[old] = 0.0
        self._walked_s[self._walked_s < at_s - KEEP_S] = -math.inf
        for marks in (self._stopped_s, self._rims_s, self._cuts_s):
            marks[marks < at_s - KEEP_S] = -math.inf
        self._ores = [ore for ore in self._ores if ore.seen_s >= at_s - KEEP_S]

    def chart(self) -> Chart:
        """The map as it is now, with the last frame's colours for the cells left unknown."""
        self._follow()
        measured = self._measured()
        cells, sources, heights = _finer(measured[0]), _finer(measured[1]), _finer(measured[2])
        # After the colours, which would learn from it: a rock may look like the ground around.
        walked = sources == Source.WALKED
        cut = (self._cuts_s > -math.inf) & (self._cuts_s >= _finer(self._seen_s)) & ~walked
        cells[cut] = Ground.GROUND
        sources[cut] = Source.OUTLINE
        for marks, source in (
            (self._rims_s > -math.inf, Source.OUTLINE),
            (self._ore_cells(), Source.THING),
            (_finer(self._stopped_s) > -math.inf, Source.STOPPED),
        ):
            marked = marks & ~walked
            cells[marked] = Ground.OBSTACLE
            sources[marked] = source
        corner = self._corner[0] * FINE, self._corner[1] * FINE
        return Chart(cells, sources, heights, corner, self._at)

    def _measured(self) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.float32]]:
        """(cells, sources, heights) by parallax, colour and where the character walked."""
        measured = self._weight > 0
        heights = np.full((SIZE, SIZE), np.nan, dtype=np.float32)
        heights[measured] = self._sum[measured] / self._weight[measured]
        bumps = _bumps(heights)
        cells = np.zeros((SIZE, SIZE), dtype=np.uint8)
        cells[measured] = Ground.GROUND
        off = np.nan_to_num(bumps)
        out = measured & ((off > OBSTACLE_HEIGHT) | (off < LOWEST_GROUND))
        sure = (self._weight >= OBSTACLE_WEIGHT) | (np.abs(off) > CLEAR_HEIGHT)
        cells[out] = Ground.UNKNOWN
        cells[out & sure] = Ground.OBSTACLE
        walked = self._walked_s > -math.inf
        cells[walked] = Ground.GROUND
        cells[_specks(cells == Ground.OBSTACLE)] = Ground.UNKNOWN
        sources = np.where(cells != Ground.UNKNOWN, Source.PARALLAX, Source.NONE).astype(np.uint8)
        sources[walked] = Source.WALKED
        if self._view is not None:
            _by_colour(self._view, self._cells_of_pixels(), measured, cells, sources)
        return cells, sources, heights


def _with_margin(box: Box) -> Box:
    x1, y1, x2, y2 = box
    return x1 - THING_SIDE_PX, y1 - THING_UP_PX, x2 + THING_SIDE_PX, y2 + THING_DOWN_PX


def _bumps(heights: NDArray[np.float32]) -> NDArray[np.float32]:
    """Heights above the ground nearby instead of above the plane of the whole picture.

    Real ground rolls gently by about as much as a low rock is high. The level nearby is the
    average of the cells that are roughly level, weighted by distance; NaN stays NaN.
    """
    level = np.abs(np.nan_to_num(heights, nan=np.inf)) < ROLLING_HEIGHT
    weight = _blur(level.astype(np.float32))
    total = _blur(np.where(level, heights, 0.0).astype(np.float32))
    nearby = np.where(weight > 0.02, total / np.maximum(weight, 1e-6), 0.0)
    return np.asarray(heights - nearby, dtype=np.float32)


def _specks(obstacle: Mask) -> Mask:
    """The obstacle cells in pieces of fewer than `OBSTACLE_CELLS`."""
    _, pieces = cv2.connectedComponents(obstacle.astype(np.uint8), connectivity=8)
    piece = np.asarray(pieces, dtype=np.intp)
    small = np.bincount(piece.ravel())[piece] < OBSTACLE_CELLS
    return np.asarray(obstacle & small, dtype=np.bool_)


def _blur(grid: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.asarray(cv2.GaussianBlur(grid, (0, 0), ROLLING_CELLS), dtype=np.float32)


def _finer[T: np.generic](grid: NDArray[T]) -> NDArray[T]:
    """The same grid in fine cells."""
    return np.repeat(np.repeat(grid, FINE, axis=0), FINE, axis=1)


def _moved[T: (np.float32, np.float64)](
    grid: NDArray[T], rows: int, columns: int, empty: float
) -> NDArray[T]:
    """The grid seen from a corner further down and right by these cells."""
    result = np.full_like(grid, empty)
    height, width = grid.shape
    if abs(rows) < height and abs(columns) < width:
        to = (
            slice(max(0, -rows), min(height, height - rows)),
            slice(max(0, -columns), min(width, width - columns)),
        )
        of = (
            slice(max(0, rows), min(height, height + rows)),
            slice(max(0, columns), min(width, width + columns)),
        )
        result[to] = grid[of]
    return result


def _by_colour(
    view: View,
    where: NDArray[np.intp],
    measured: Mask,
    cells: NDArray[np.uint8],
    sources: NDArray[np.uint8],
) -> None:
    """Fill the cells of the current picture that were never measured by colour, in place.

    The picture's own measured cells say which colours are ground and which are obstacles, so
    ground in the shade is learnt as ground wherever some of it was measured.
    """
    lab = cv2.cvtColor(view.colours, cv2.COLOR_BGR2LAB).astype(np.intp)
    step = 256 // COLOUR_BINS
    colour = (lab[..., 1] // step * COLOUR_BINS + lab[..., 2] // step) * 4 + lab[..., 0] // 64
    state = cells.ravel()[where]
    state[~view.terrain] = Ground.UNKNOWN
    bins = COLOUR_BINS * COLOUR_BINS * 4
    ground = np.bincount(colour[state == Ground.GROUND], minlength=bins).astype(np.float64)
    other = np.bincount(colour[state == Ground.OBSTACLE], minlength=bins).astype(np.float64)
    if min(ground.sum(), other.sum()) < COLOUR_PIXELS:
        return
    ground, other = ground / ground.sum(), other / other.sum()
    both = ground + other
    likely = np.where(both > 1e-4, ground / np.maximum(both, 1e-9), 0.5)

    open_pixels = (state == Ground.UNKNOWN) & view.terrain
    total = cells.size
    count = np.bincount(where[open_pixels], minlength=total)
    score = np.bincount(where[open_pixels], weights=likely[colour[open_pixels]], minlength=total)
    unknown = (cells.ravel() == Ground.UNKNOWN) & ~measured.ravel() & (count >= MIN_PIXELS)
    mean = np.where(unknown, score / np.maximum(count, 1), 0.5).reshape(cells.shape)
    for found, state_of_it in (
        (mean > COLOUR_SURE, Ground.GROUND),
        (mean < 1 - COLOUR_SURE, Ground.OBSTACLE),
    ):
        cells[found] = state_of_it
        sources[found] = Source.COLOUR
