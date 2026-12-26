"""The way round obstacles on a `Chart` (Issue #166).

`plan_route` searches the cells with A* (eight directions) from the character to a goal and gives
the few places to click one after the other. It only plans: nothing here sends input. The rule
agent asks for a way when it is stuck, if that is turned on (Issue #180). Where the character
fits is worked out on the chart's fine cells; the search then takes one place each `CELL_PX`, which
is enough for steps and many times faster (Issue #188).

- Obstacles are widened by half the character's width, except right at the character, which
  evidently stands somewhere it can stand.
- Unknown cells cost `UNKNOWN_COST` times as much, so the way leads through them only where
  there is no other or it is much longer; `Route.unknown_px` says how far it does.
- The goal need not be free itself, as an ore is an obstacle too: the way ends at the nearest free
  place within `REACH_PX` of it. If there is none, or no way leads there, the answer is `NoRoute`.
- The ore at the goal does not block its own way: what the map holds as the foot of an ore there
  (`Source.THING`) does not count. The way keeps off all the others.
- Each place to click is seen from the one before it, on the ground and clear of the HUD and the
  character, as `agl_agent.click_area.clickable` has it.
- Right beside an obstacle no straight line leads off the character with room to spare. Then the
  line only has to keep off the obstacle itself (Issue #197): a click on the character does not
  walk, or is refused because the picture there keeps changing. If the way hugs the obstacle so
  closely that no place on it will do, the character first steps out onto free ground (Issue #199).
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.click_area import clickable
from agl_agent.motion import WorldPoint
from agl_agent.terrain.camera import to_client
from agl_agent.terrain.chart import CELL_PX, Chart, Ground, Source
from agl_agent.terrain.relief import CHARACTER_AREA, Mask

BODY_PX: Final = 30.0
"""Half the character's width: how far its middle stays from an obstacle."""
START_PX: Final = 45.0
"""This near to the character, obstacles are not widened: it may be touching one."""
REACH_PX: Final = 75.0
"""Being this near to the goal is being there: half an ore, half the character, and some."""
GOAL_PX: Final = 90.0
"""The foot of an ore this near to the goal is the goal's own: it reaches some 70 px from the middle
of the ore, and the goal may be a little off."""
UNKNOWN_COST: Final = 3.0
BESIDE_COST: Final = 1.6
"""Cells right beside the widened obstacles cost this much more: a little room to spare, and
straighter ways, which take fewer clicks."""
AVOID_PX: Final = 60.0
"""A place to keep off, where something moves (an animal, say), is this wide to each side."""
MIN_LEG_PX: Final = 60.0
"""A click nearer than this lands on the character itself."""

STEP_OUT_PX: Final = (100.0, 140.0, 180.0)
STEP_OUT_TURNS: Final = 24
"""Where to look for free ground beside the character when no place of the way will do."""

_STEPS: Final[tuple[tuple[int, int, float], ...]] = tuple(
    (r, c, math.hypot(r, c)) for r in (-1, 0, 1) for c in (-1, 0, 1) if (r, c) != (0, 0)
)

type Cell = tuple[int, int]
"""(row, column) of a chart."""


class Blocked(StrEnum):
    """Why there is no way."""

    OFF_THE_MAP = "the goal is outside the map"
    GOAL_BLOCKED = "nothing free within reach of the goal"
    CUT_OFF = "obstacles close off every way to the goal"


@dataclass(frozen=True, slots=True)
class NoRoute:
    reason: Blocked


@dataclass(frozen=True, slots=True)
class Route:
    """Where to click, in order. World pixels of the chart it was planned on."""

    clicks: tuple[WorldPoint, ...]
    """The last one is the free place nearest to the goal, or less than a click short of it. Empty
    when the character is there already."""
    length_px: float
    unknown_px: float
    """How much of the way leads over ground that nobody has measured; 0 is a way known free."""

    @property
    def sure(self) -> bool:
        return self.unknown_px == 0.0


def plan_route(chart: Chart, goal: WorldPoint, avoid: Sequence[WorldPoint] = ()) -> Route | NoRoute:
    """The way from the character to within reach of `goal`, round the obstacles of the map and
    round `avoid`, places to keep off this once."""
    rows, columns, inside = chart.index(
        np.array([[chart.character.x, chart.character.y], [goal.x, goal.y]])
    )
    if not inside.all():
        return NoRoute(Blocked.OFF_THE_MAP)
    start = (int(rows[0]), int(columns[0]))
    aim = (int(rows[1]), int(columns[1]))

    chart = _without_goal(chart, aim)
    for place in avoid:
        rows, columns, inside = chart.index(np.array([[place.x, place.y]]))
        if inside.all():
            near = _within(chart, (int(rows[0]), int(columns[0])), AVOID_PX)
            cells = np.where(near, Ground.OBSTACLE, chart.cells).astype(np.uint8)
            chart = replace(chart, cells=cells)
    free = _free(chart, start)
    step = CELL_PX // chart.cell_px
    bare = _bare(chart, start, step)
    chart, free = _every(chart, step), free[step // 2 :: step, step // 2 :: step]
    start = (start[0] // step, start[1] // step)
    aim = (aim[0] // step, aim[1] // step)
    near = _within(chart, aim, REACH_PX)
    if not (near & free).any():
        return NoRoute(Blocked.GOAL_BLOCKED)
    # Everything that can be walked to at all: tells "no way" at once, without a search.
    _, areas = cv2.connectedComponents(free.astype(np.uint8), connectivity=8)
    linked = np.asarray(areas == areas[start], dtype=np.bool_)
    if not (near & linked).any():
        return NoRoute(Blocked.CUT_OFF)
    return _route(chart, linked, bare, start, _nearest(near & linked, aim))


def _route(chart: Chart, linked: Mask, bare: Mask, start: Cell, end: Cell) -> Route:
    unknown = np.asarray(chart.cells == Ground.UNKNOWN, dtype=np.bool_)
    unknown &= ~_within(chart, start, START_PX)
    way = _search(_price(linked, unknown), start, end)
    clicks, length, over_unknown = _straighten(chart, linked, bare, unknown, way)
    return Route(clicks, length, over_unknown)


def _without_goal(chart: Chart, aim: Cell) -> Chart:
    own = (chart.sources == Source.THING) & _within(chart, aim, GOAL_PX)
    return replace(chart, cells=np.where(own, Ground.GROUND, chart.cells).astype(np.uint8))


def _every(chart: Chart, step: int) -> Chart:
    """The chart with one cell for each `step` by `step`: what its middle one is."""
    middle = np.s_[step // 2 :: step, step // 2 :: step]
    return Chart(
        chart.cells[middle],
        chart.sources[middle],
        chart.heights[middle],
        (chart.corner[0] // step, chart.corner[1] // step),
        chart.character,
        chart.cell_px * step,
    )


def _free(chart: Chart, start: Cell) -> Mask:
    """Where the character's middle can be."""
    obstacle = (chart.cells == Ground.OBSTACLE).astype(np.uint8)
    reach = round(BODY_PX / chart.cell_px)
    size = 2 * reach + 1
    wide = cv2.dilate(obstacle, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    blocked = np.asarray(wide > 0, dtype=np.bool_)
    here = _within(chart, start, START_PX)
    blocked[here] = obstacle[here] > 0
    blocked[_within(chart, start, 1.5 * CELL_PX)] = False
    return ~blocked


def _bare(chart: Chart, start: Cell, step: int) -> Mask:
    """The cells of `_every` that hold nothing of an obstacle, not widened; right at the character
    all of them, as in `_free`."""
    obstacle = np.asarray(chart.cells == Ground.OBSTACLE, dtype=np.bool_)
    obstacle &= ~_within(chart, start, 1.5 * CELL_PX)
    rows, columns = (length // step for length in obstacle.shape)
    blocks = obstacle[: rows * step, : columns * step].reshape(rows, step, columns, step)
    return np.asarray(~blocks.any(axis=(1, 3)), dtype=np.bool_)


def _within(chart: Chart, middle: Cell, distance_px: float) -> Mask:
    height, width = chart.cells.shape
    rows = np.arange(height, dtype=np.float64)[:, None] - middle[0]
    columns = np.arange(width, dtype=np.float64)[None, :] - middle[1]
    return np.asarray(np.hypot(rows, columns) * chart.cell_px <= distance_px, dtype=np.bool_)


def _nearest(mask: Mask, to: Cell) -> Cell:
    places = np.argwhere(mask)
    best = places[np.hypot(places[:, 0] - to[0], places[:, 1] - to[1]).argmin()]
    return int(best[0]), int(best[1])


def _price(free: Mask, unknown: Mask) -> NDArray[np.float64]:
    beside = cv2.dilate((~free).astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    price = np.where(unknown, UNKNOWN_COST, 1.0) * np.where(beside, BESIDE_COST, 1.0)
    return np.asarray(np.where(free, price, math.inf), dtype=np.float64)


def _search(price: NDArray[np.float64], start: Cell, end: Cell) -> list[Cell]:
    """The cheapest way over the cells; the two ends are known to be linked."""
    # Plain lists with a border of walls: many times faster to read one by one than an array.
    walled = np.pad(price, 1, constant_values=math.inf)
    width = int(walled.shape[1])
    prices: list[float] = walled.ravel().tolist()
    steps = [(r * width + c, length) for r, c, length in _STEPS]
    first, last = ((r + 1) * width + c + 1 for r, c in (start, end))
    end_row, end_column = divmod(last, width)

    costs: dict[int, float] = {first: 0.0}
    came: dict[int, int] = {}
    done: set[int] = set()
    queue: list[tuple[float, int]] = [(0.0, first)]
    while queue:
        _, here = heapq.heappop(queue)
        if here == last:
            break
        if here in done:
            continue
        done.add(here)
        so_far = costs[here]
        for step, length in steps:
            there = here + step
            cost = so_far + length * prices[there]
            if cost < costs.get(there, math.inf):
                costs[there] = cost
                came[there] = here
                row, column = divmod(there, width)
                rows, columns = abs(row - end_row), abs(column - end_column)
                left = max(rows, columns) + (math.sqrt(2) - 1) * min(rows, columns)
                heapq.heappush(queue, (cost + left, there))
    way = [last]
    while way[-1] != first:
        way.append(came[way[-1]])
    return [(cell // width - 1, cell % width - 1) for cell in reversed(way)]


def _straighten(
    chart: Chart, free: Mask, bare: Mask, unknown: Mask, way: list[Cell]
) -> tuple[tuple[WorldPoint, ...], float, float]:
    """The fewest places that keep to free ground, each clickable from the one before; with the
    length of that way and how much of it is unknown, in world pixels."""
    at, last = 0, len(way) - 1
    here = chart.character
    clicks: list[WorldPoint] = []
    length = over_unknown = 0.0
    while at < last and here.distance(chart.centre(*way[last])) >= MIN_LEG_PX:
        options = [i for i in range(at + 1, last + 1) if _can_click(here, chart.centre(*way[i]))]
        if not options:
            break
        # The furthest one in a straight line that is clear of the character itself, where a click
        # may not walk; else the nearest one clear of the character that no obstacle itself is
        # before; else any in a straight line; else the nearest: a leg along the way.
        straight = [i for i in reversed(options) if _open(free, unknown, way, at, i)]
        off = [i for i in options if not _on_itself(here, chart.centre(*way[i]))]
        to = next((i for i in straight if i in off), None)
        if to is None:
            to = next((i for i in off if all(bare[c] for c in _line(way[at], way[i]))), None)
        if to is None and at == 0:
            out = _step_out(chart, free, bare, way)
            if out is not None:
                place, to = out
                rest = chart.centre(*way[to])
                legs = (
                    (way[0], place, here.distance(place)),
                    (way[to], rest, place.distance(rest)),
                )
                for cell, click, leg in legs:
                    line = _line(cell, _cell(chart, place))
                    length += leg
                    over_unknown += leg * sum(bool(unknown[c]) for c in line) / len(line)
                    clicks.append(click)
                here, at = rest, to
                continue
        if to is None:
            to = straight[0] if straight else options[0]
        place = chart.centre(*way[to])
        line = _line(way[at], way[to])
        leg = here.distance(place)
        length += leg
        over_unknown += leg * sum(bool(unknown[c]) for c in line) / len(line)
        clicks.append(place)
        here, at = place, to
    return tuple(clicks), length, over_unknown


def _step_out(
    chart: Chart, free: Mask, bare: Mask, way: list[Cell]
) -> tuple[WorldPoint, int] | None:
    """Beside an obstacle: free ground off the character, and the place of the way to go on to from
    there, for the shortest way in all; None if there is none."""
    here = chart.character
    along = [0.0]
    for a, b in pairwise(way):
        along.append(along[-1] + math.dist(a, b) * chart.cell_px)
    best: tuple[float, WorldPoint, int] | None = None
    for turn in range(STEP_OUT_TURNS):
        angle = 2 * math.pi * turn / STEP_OUT_TURNS
        for far in STEP_OUT_PX:
            place = WorldPoint(here.x + far * math.cos(angle), here.y + far * math.sin(angle))
            if not _can_click(here, place) or _on_itself(here, place):
                continue
            cell = _cell(chart, place)
            line = _line(way[0], cell)
            height, width = free.shape
            if not all(0 <= r < height and 0 <= c < width and bare[r, c] for r, c in line):
                continue
            if not free[cell]:
                continue
            for to in range(1, len(way)):
                on = chart.centre(*way[to])
                total = far + place.distance(on) + along[-1] - along[to]
                if best is not None and total >= best[0]:
                    continue
                if not _can_click(place, on) or _on_itself(place, on):
                    continue
                if all(free[c] for c in _line(cell, way[to])):
                    best = total, place, to
    return None if best is None else best[1:]


def _cell(chart: Chart, place: WorldPoint) -> Cell:
    rows, columns, _ = chart.index(np.array([[place.x, place.y]]))
    return int(rows[0]), int(columns[0])


def _open(free: Mask, unknown: Mask, way: list[Cell], start: int, end: int) -> bool:
    """Whether the straight line between two places of the way is free, and leads over no more
    unknown ground than the way itself does."""
    line = _line(way[start], way[end])
    if not all(free[cell] for cell in line):
        return False
    return sum(unknown[c] for c in line) <= sum(unknown[c] for c in way[start : end + 1])


def _can_click(here: WorldPoint, place: WorldPoint) -> bool:
    """Whether `place` shows on clickable ground when the character stands `here`."""
    if here.distance(place) < MIN_LEG_PX:
        return False
    x, y = to_client(np.array([place.x - here.x, place.y - here.y]))
    return bool(np.isfinite(x) and np.isfinite(y)) and clickable(float(x), float(y))


def _on_itself(here: WorldPoint, place: WorldPoint) -> bool:
    """Whether `place` shows on the character or its name plate when it stands `here`."""
    x, y = to_client(np.array([place.x - here.x, place.y - here.y]))
    x1, y1, x2, y2 = CHARACTER_AREA
    return bool(x1 <= x <= x2 and y1 <= y <= y2)


def _line(a: Cell, b: Cell) -> list[Cell]:
    """Every cell a straight line between two cells passes, both included."""
    count = 2 * max(abs(a[0] - b[0]), abs(a[1] - b[1]), 1) + 1
    rows = np.rint(np.linspace(a[0], b[0], count)).astype(int).tolist()
    columns = np.rint(np.linspace(a[1], b[1], count)).astype(int).tolist()
    return list(dict.fromkeys(zip(rows, columns, strict=True)))
