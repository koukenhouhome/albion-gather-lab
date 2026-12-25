"""The map of the ground around the character, built up while it walks (Issue #166).

`TerrainMapper` takes every frame with the picture's shift. Once the character has walked far
enough it measures the relief (`relief`) against an earlier frame and adds the heights to a grid
that stays fixed in the world, so a rock that was hidden or unclear in one pair is filled in by
the next. `TerrainMapper.chart` gives the result: each cell is ground, an obstacle or unknown,
with its height and where that came from.

- Heights are averaged with the square of the walk as the weight: the error of a height is about
  a fixed number of pixels over the length of the walk.
- An obstacle is anything that is not level with the ground: higher
  (rocks, trees, cliffs) or lower (a drop). Level means as high as the ground nearby (`_bumps`).
  A ramp to another level counts as an obstacle too.
- Colour (`_by_colour`) only fills cells the parallax left unknown, only in the current picture,
  and only when that colour clearly belongs to one side; it never changes a measured cell.
- The grid follows the character and has a fixed size; cells not seen for `KEEP_S` are dropped,
  and a new zone or a lost position (a frame whose shift is unknown, or ground that is not where
  the shifts say) clears everything.

Coordinates: `WorldPoint` in world pixels, relative to where this mapper started (or was last
cleared). The mapper keeps its own position, corrected by the ground itself at every measurement;
it drifts apart from the agent's odometer, so convert between the two by client pixels.
A thing with height covers the ground behind it, so its cells reach further up the picture than
its foot: that ground is hidden, not known to be free.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.policy.motion import Shift, WorldPoint
from agl_agent.terrain.camera import Points, to_client, to_ground
from agl_agent.terrain.relief import (
    GROUND,
    MAX_WALK_PX,
    TERRAIN,
    Mask,
    Reason,
    Relief,
    Unusable,
    View,
    measure,
    shrink,
)

CELL_PX: Final = 15
"""World pixels a cell: about a quarter of the character's width."""
SIZE: Final = 176
"""Cells a side, the character in the middle: 2640 world pixels, a little more than a frame."""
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
"""Heights beyond this, up or down, are obstacles."""
ROLLING_HEIGHT: Final = 0.03
"""Ground may rise and fall this much over the picture (`_bumps`)."""
ROLLING_CELLS: Final = 14.0
"""How far around a cell its level is taken from: the sigma of the weights, in cells."""
MIN_PIXELS: Final = 4
"""Pixels of the shrunken frame a cell needs in one measurement (it covers about 25)."""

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

    def index(self, places: Points) -> tuple[NDArray[np.intp], NDArray[np.intp], Mask]:
        """(rows, columns, inside) of world places; clipped to the grid where outside."""
        columns = np.floor(places[..., 0] / CELL_PX).astype(np.intp) - self.corner[0]
        rows = np.floor(places[..., 1] / CELL_PX).astype(np.intp) - self.corner[1]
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
            (self.corner[0] + column + 0.5) * CELL_PX, (self.corner[1] + row + 0.5) * CELL_PX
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


class TerrainMapper:
    """Builds the map from the frames of one run. Not thread safe, sends nothing."""

    def __init__(self) -> None:
        self._zone: str | None = None
        self._clear()

    def _clear(self) -> None:
        self._at = WorldPoint(0.0, 0.0)
        self._keys: deque[_Key] = deque(maxlen=KEY_FRAMES)
        self._view: View | None = None
        self._corner = (-SIZE // 2, -SIZE // 2)
        self._weight = np.zeros((SIZE, SIZE), dtype=np.float32)
        self._sum = np.zeros((SIZE, SIZE), dtype=np.float32)
        self._seen_s = np.full((SIZE, SIZE), -math.inf, dtype=np.float64)

    @property
    def character(self) -> WorldPoint:
        return self._at

    def see(
        self, pixels: NDArray[np.uint8], shift: Shift | None, at_s: float, zone: str | None = None
    ) -> Relief | Unusable:
        """Take the next frame (BGRA or BGR) with how far the picture moved since the last one.

        Returns what was measured on it, or why nothing was; the map keeps what it had, except
        where the module docstring says it is cleared. `zone` None means "not read", not a change.
        """
        view = shrink(pixels)
        if isinstance(view, Unusable):
            self._clear()
            return view
        return self.see_view(view, shift, at_s, zone)

    def see_view(
        self, view: View, shift: Shift | None, at_s: float, zone: str | None = None
    ) -> Relief | Unusable:
        """`see` for a frame that is already shrunk."""
        if zone is not None:
            if self._zone is not None and zone != self._zone:
                self._clear()
            self._zone = zone
        if self._view is None:
            return self._start(view, Reason.FIRST_FRAME)
        if shift is None:
            self._clear()
            return self._start(view, Reason.LOST)

        self._view = view
        self._at = WorldPoint(self._at.x - shift.dx, self._at.y - shift.dy)
        self._forget(at_s)
        since = self._keys[-1].at.distance(self._at)
        if since < KEY_STEP_PX:
            return Unusable(Reason.SHORT_WALK, f"{since:.0f} px since the last measurement")
        relief = self._measure(view)
        if isinstance(relief, Relief):
            self._follow()
            self._add(relief, at_s)
        elif relief.reason not in (Reason.SHORT_WALK, Reason.LONG_WALK):
            # The ground is not where the shifts say it is: the position is lost.
            self._clear()
            self._start(view, relief.reason)
            return relief
        self._keys.append(_Key(view, self._at))
        return relief

    def _start(self, view: View, reason: Reason) -> Unusable:
        self._view = view
        self._keys.append(_Key(view, self._at))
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
        return relief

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

    def _add(self, relief: Relief, at_s: float) -> None:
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

    def _cells_of_pixels(self) -> NDArray[np.intp]:
        """For each pixel of a view, the flat index of the cell it shows. The grid is larger than
        the picture and centred on the character, so every pixel has one."""
        columns = np.floor((GROUND[..., 0] + self._at.x) / CELL_PX).astype(np.intp)
        rows = np.floor((GROUND[..., 1] + self._at.y) / CELL_PX).astype(np.intp)
        columns = np.clip(columns - self._corner[0], 0, SIZE - 1)
        rows = np.clip(rows - self._corner[1], 0, SIZE - 1)
        return np.asarray(rows * SIZE + columns, dtype=np.intp)

    def _forget(self, at_s: float) -> None:
        old = self._seen_s < at_s - KEEP_S
        self._weight[old] = 0.0
        self._sum[old] = 0.0

    def chart(self) -> Chart:
        """The map as it is now, with the last frame's colours for the cells left unknown."""
        self._follow()
        measured = self._weight > 0
        heights = np.full((SIZE, SIZE), np.nan, dtype=np.float32)
        heights[measured] = self._sum[measured] / self._weight[measured]
        bumps = _bumps(heights)
        cells = np.zeros((SIZE, SIZE), dtype=np.uint8)
        cells[measured] = Ground.GROUND
        cells[measured & (np.abs(np.nan_to_num(bumps)) > OBSTACLE_HEIGHT)] = Ground.OBSTACLE
        sources = np.where(measured, Source.PARALLAX, Source.NONE).astype(np.uint8)
        if self._view is not None:
            _by_colour(self._view, self._cells_of_pixels(), cells, sources)
        return Chart(cells, sources, heights, self._corner, self._at)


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


def _blur(grid: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.asarray(cv2.GaussianBlur(grid, (0, 0), ROLLING_CELLS), dtype=np.float32)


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
    view: View, where: NDArray[np.intp], cells: NDArray[np.uint8], sources: NDArray[np.uint8]
) -> None:
    """Fill unknown cells of the current picture by colour, in place.

    The picture's own measured cells say which colours are ground and which are obstacles, so
    ground in the shade is learnt as ground wherever some of it was measured.
    """
    lab = cv2.cvtColor(view.colours, cv2.COLOR_BGR2LAB).astype(np.intp)
    step = 256 // COLOUR_BINS
    colour = (lab[..., 1] // step * COLOUR_BINS + lab[..., 2] // step) * 4 + lab[..., 0] // 64
    state = cells.ravel()[where]
    state[~TERRAIN] = Ground.UNKNOWN
    bins = COLOUR_BINS * COLOUR_BINS * 4
    ground = np.bincount(colour[state == Ground.GROUND], minlength=bins).astype(np.float64)
    other = np.bincount(colour[state == Ground.OBSTACLE], minlength=bins).astype(np.float64)
    if min(ground.sum(), other.sum()) < COLOUR_PIXELS:
        return
    ground, other = ground / ground.sum(), other / other.sum()
    both = ground + other
    likely = np.where(both > 1e-4, ground / np.maximum(both, 1e-9), 0.5)

    open_pixels = (state == Ground.UNKNOWN) & TERRAIN
    total = cells.size
    count = np.bincount(where[open_pixels], minlength=total)
    score = np.bincount(where[open_pixels], weights=likely[colour[open_pixels]], minlength=total)
    unknown = (cells.ravel() == Ground.UNKNOWN) & (count >= MIN_PIXELS)
    mean = np.where(unknown, score / np.maximum(count, 1), 0.5).reshape(cells.shape)
    for found, state_of_it in (
        (mean > COLOUR_SURE, Ground.GROUND),
        (mean < 1 - COLOUR_SURE, Ground.OBSTACLE),
    ):
        cells[found] = state_of_it
        sources[found] = Source.COLOUR
