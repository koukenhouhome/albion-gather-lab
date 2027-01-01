"""The areas a humanoid's skill is about to hit, as drawn on the ground (Issue #241).

Before such a skill lands, its area shows on the ground for 1 to 1.5 s: a translucent orange layer
with a brighter edge, sometimes dashed. It stays where it appeared and does not follow the player.
Three shapes have been seen (docs/game/combat.md):

- a circle, around the place where the player stood or around the creature;
- a sector, from the creature towards the player;
- a strip, from the creature towards the player.

How they are found: while the character stands still, the picture is compared with the median of the
last second. The layer takes away green and blue and leaves red as it is, by day and by night, which
neither shadows nor fire do. The edge of every shape of the catalogue is then laid over what changed
so, where such a skill can only begin: at the player's or the creature's feet. The best one that is
covered well enough is reported.

The camera looks down at a slant: a circle on the ground is an ellipse in the picture, `SQUASH` as
high as it is wide. All shapes live in ground coordinates, x as in the picture and y divided by it.

Not seen: anything while the picture moves, and for about half a second after it has stopped.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cache
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.motion import PanEstimator, Shift
from agl_contracts import ClientPoint

SQUASH: Final = 0.78
"""Measured on two circles of `i141/s61-01`: 0.78 and 0.80."""
FEET: Final = ClientPoint(x=957, y=477)
"""Where the character stands in the picture: the centre of a circle thrown at it."""
AREA: Final = (360, 130, 1200, 800)
"""(x, y, width, height) in client pixels that are looked at."""
SCALE: Final = 2
STILL_PX: Final = 1.5
"""A picture that moves farther between two frames begins a new comparison."""

type Small = NDArray[np.uint8]
type Mask = NDArray[np.bool_]
type Points = NDArray[np.float64]


class Kind(StrEnum):
    CIRCLE = "circle"
    SECTOR = "sector"
    STRIP = "strip"


@dataclass(frozen=True, slots=True)
class Skill:
    """One shape of the catalogue, in ground pixels."""

    name: str
    kind: Kind
    reach: float
    """The radius, or the strip's length."""
    half: float = 0.0
    """Half the sector's angle in degrees, or half the strip's width."""
    at_player: bool = False
    """The circle lies around the player and not around the creature."""
    lasts_s: float = 1.0
    """From when it shows to when it hits."""
    least: float = 0.4
    """So much of its edge has to be seen."""


CATALOGUE: Final = (
    Skill("thrown circle", Kind.CIRCLE, 108, at_player=True, lasts_s=1.5),
    Skill("fire circle", Kind.CIRCLE, 132, at_player=True, lasts_s=2.0),
    Skill("circle around itself", Kind.CIRCLE, 90),
    Skill("wide sector", Kind.SECTOR, 240, 50),
    Skill("slow sector", Kind.SECTOR, 212, 32, lasts_s=1.9, least=0.5),
    Skill("arrow fan", Kind.SECTOR, 530, 20, lasts_s=1.3),
    Skill("strip", Kind.STRIP, 600, 34, lasts_s=1.3, least=0.5),
)


@dataclass(frozen=True, slots=True)
class Telegraph:
    """An area that is about to be hit. Everything in client pixels of the frame it was seen in."""

    skill: Skill
    x: float
    y: float
    """The circle's centre, else where the sector or the strip begins."""
    angle: float
    """Where it points, in degrees on the ground; 0 is to the right, 90 down. 0 for a circle."""
    score: float
    """The share of its edge that was seen."""
    age_s: float = 0.0
    """For how long it has been seen."""

    @property
    def left_s(self) -> float:
        """About how long until it hits."""
        return self.skill.lasts_s - self.age_s

    def depth(self, x: float, y: float) -> float:
        """How far inside the area a place of the picture is, in ground pixels; negative outside."""
        dx, dy = x - self.x, (y - self.y) / SQUASH
        away = math.hypot(dx, dy)
        if self.skill.kind is Kind.CIRCLE:
            return self.skill.reach - away
        turn = math.radians(math.remainder(math.degrees(math.atan2(dy, dx)) - self.angle, 360.0))
        along, across = away * math.cos(turn), away * abs(math.sin(turn))
        if self.skill.kind is Kind.STRIP:
            return min(self.skill.half - across, along, self.skill.reach - along)
        half = math.radians(self.skill.half)
        beside = away * math.sin(half - abs(turn)) if abs(turn) < half + math.pi / 2 else -away
        return min(beside, self.skill.reach - away)


def way_out(
    areas: tuple[Telegraph, ...], margin: float, x: float = FEET.x, y: float = FEET.y
) -> Iterator[tuple[float, float, float]]:
    """The places of the picture where a walk straight out of all `areas` ends, nearest first:
    (x, y, ground pixels to walk). `margin` is how far beyond the edge it goes. Among equals those
    across the line to the creature come first: that leads out of most shapes."""
    aims = [area.angle for area in areas if area.skill.kind is not Kind.CIRCLE]
    found: list[tuple[float, float, float]] = []
    for degrees in range(0, 360, 15):
        ux, uy = math.cos(math.radians(degrees)), math.sin(math.radians(degrees)) * SQUASH
        for far in range(10, 400, 10):
            at_x, at_y = x + ux * far, y + uy * far
            if all(area.depth(at_x, at_y) <= -margin for area in areas):
                found.append((at_x, at_y, float(far)))
                break

    def along(place: tuple[float, float, float]) -> float:
        way = math.atan2((place[1] - y) / SQUASH, place[0] - x)
        return abs(math.cos(way - math.radians(aims[0]))) if aims else 0.0

    yield from sorted(found, key=lambda place: (place[2], round(along(place), 3)))


SURE_SCORE: Final = 0.6
"""So much of an edge in one single frame is enough."""
OUTSIDE_PX: Final = 12.0
BORDER: Final = 340
"""Shrunken pixels: more than any shape of the catalogue reaches."""
HISTORY_S: Final = 1.0
FRESH_S: Final = 0.15
"""Frames younger than this are not part of what the picture looked like before."""
LONGEST_S: Final = 2.5
"""No area has shown for longer: what still differs then is not one."""


class TelegraphWatcher:
    """Looks at every new frame of a fight. Not thread safe."""

    def __init__(self) -> None:
        self._history: deque[tuple[float, Small]] = deque()
        self._before: Small | None = None
        """What the picture looked like before the present area appeared."""
        self._since_s = 0.0
        self._last: Mask | None = None
        self._last_s = 0.0
        self._pan = PanEstimator()
        self.shift: Shift | None = None
        """How the picture moved before the last frame seen."""

    def reset(self) -> None:
        self._history.clear()
        self._before = self._last = None

    def see(
        self,
        pixels: NDArray[np.uint8],
        at_s: float,
        creature: ClientPoint | None,
    ) -> Telegraph | None:
        """The area shown in this frame (BGR or BGRA, captured at `at_s`), if there is one.
        `creature`: where the one that may be casting stands, if that is known."""
        shift = self.shift = self._pan.update(pixels)
        if shift is None or shift.length > STILL_PX:
            self.reset()
        small = _shrink(pixels)
        before = self._before
        if before is None:
            before = self._background(at_s)
        elif at_s - self._since_s > LONGEST_S:
            self.reset()
            before = None
        self._history.append((at_s, small))
        while at_s - self._history[0][0] > HISTORY_S:
            self._history.popleft()
        if before is None:
            return None
        layer = _layer(before, small)
        last, self._last = self._last, layer
        last_s, self._last_s = self._last_s, at_s
        found = None if last is None else _best(layer & last, creature)
        if found is None and self._before is None:
            # Time is short: what is as clear as this need not be seen twice.
            found = _best(layer, creature, sure=True)
            if found is not None:
                last_s = at_s
        if found is None:
            self._before = None
        elif self._before is None:
            # It takes two frames to be sure; the last one may be from before a pause.
            self._before, self._since_s = before, max(last_s, at_s - 0.2)
        return None if found is None else replace(found, age_s=at_s - self._since_s)

    def _background(self, at_s: float) -> Small | None:
        old = [small for seen_s, small in self._history if at_s - seen_s >= FRESH_S]
        if len(old) < 3:
            return None
        return _median([old[round(k * (len(old) - 1) / 4)] for k in range(5)])


def _shrink(pixels: NDArray[np.uint8]) -> Small:
    x, y, width, height = AREA
    part = np.ascontiguousarray(pixels[y : y + height, x : x + width, :3])
    size = (width // SCALE, height // SCALE)
    return np.asarray(cv2.resize(part, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)


def _median(frames: list[Small]) -> Small:
    """Of five."""
    a, b, c, d, e = frames
    a, b = np.minimum(a, b), np.maximum(a, b)
    c, d = np.minimum(c, d), np.maximum(c, d)
    a, c = np.minimum(a, c), np.maximum(a, c)
    b, d = np.minimum(b, d), np.maximum(b, d)  # a is the least of four, d the greatest
    b, c = np.minimum(b, c), np.maximum(b, c)
    return np.asarray(np.maximum(b, np.minimum(c, e)), dtype=np.uint8)


def _layer(before: Small, now: Small) -> Mask:
    """Where the picture changed the way the orange layer changes it."""
    change = cv2.blur(cv2.subtract(now, before, dtype=cv2.CV_16S), (3, 3))
    blue, green = change[..., 0], change[..., 1]
    taken = np.minimum(blue, green)
    return np.asarray((taken <= -9) & (blue <= 4) & (green <= 12), dtype=np.bool_)


def _best(layer: Mask, creature: ClientPoint | None, sure: bool = False) -> Telegraph | None:
    if np.count_nonzero(layer) < 60:
        return None
    # The edge is one or two pixels wide here: let it count a little beside itself as well. Around
    # the picture lies nothing, so that no shape reaches beyond the array.
    near = np.zeros((layer.shape[0] + 2 * BORDER, layer.shape[1] + 2 * BORDER), np.uint8)
    inner = slice(BORDER, -BORDER)
    near[inner, inner] = cv2.dilate(layer.astype(np.uint8), np.ones((3, 3), np.uint8))
    best, most = None, 0.0
    for skill in CATALOGUE:
        at = FEET if skill.at_player else creature
        if at is None or not _within(at):
            continue
        found = _fit(near, skill, at)
        if found.score < (SURE_SCORE if sure else skill.least):
            continue
        # A small shape may fit into the edge of a larger one just as well: more edge tells more.
        weight = found.score**2 * len(outline(skill, 0)[0])
        if weight > most:
            best, most = found, weight
    return best


def _within(at: ClientPoint) -> bool:
    x, y, width, height = AREA
    return x <= at.x < x + width and y <= at.y < y + height


def _fit(near: NDArray[np.uint8], skill: Skill, at: ClientPoint) -> Telegraph:
    """The place and the direction where the skill's edge covers most of `near`."""
    aim = round(math.degrees(math.atan2((FEET.y - at.y) / SQUASH, FEET.x - at.x)))
    angles = [0] if skill.kind is Kind.CIRCLE else [aim + turn for turn in range(-32, 33, 4)]
    width = near.shape[1]
    origin = ((at.y - AREA[1]) // SCALE + BORDER) * width + (at.x - AREA[0]) // SCALE + BORDER
    flat = near.ravel()
    steps = _places(16 if skill.at_player else 32)
    places = steps[:, 1] // SCALE * width + steps[:, 0] // SCALE + origin
    best = Telegraph(skill, at.x, at.y, 0.0, 0.0)
    for angle in angles:
        edge, beyond = _indices(skill, angle % 360, width)
        hits = flat[places[:, None] + edge[None]]
        # What lies just outside must not have changed as well, or it is smoke and no edge.
        scores = (hits & ~flat[places[:, None] + beyond[None]]).mean(axis=1)
        k = int(np.argmax(scores))
        if scores[k] > best.score:
            x, y = at.x + steps[k, 0], at.y + steps[k, 1]
            best = Telegraph(skill, float(x), float(y), float(angle), float(scores[k]))
    return best


@cache
def _places(reach: int) -> NDArray[np.int64]:
    """Offsets in client pixels to try around a place."""
    steps = [(x, y) for x in range(-reach, reach + 1, 8) for y in range(-reach, reach + 1, 8)]
    return np.array(steps, dtype=np.int64)


@cache
def _indices(skill: Skill, angle: int, width: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """`outline` as offsets into a flattened array of that width: the edge, and just outside it."""
    points = np.rint(outline(skill, angle) / SCALE).astype(np.int64)
    offsets = points[..., 1] * width + points[..., 0]
    return offsets[0], offsets[1]


def outline(skill: Skill, angle: int) -> Points:
    """Points every 6 px along the edge and as many `OUTSIDE_PX` farther out, from the shape's own
    origin, in client pixels: (2, points, 2)."""
    step = 6.0
    if skill.kind is Kind.CIRCLE:
        turns = np.arange(0, 2 * math.pi, step / skill.reach)
        ground = np.stack([np.cos(turns), np.sin(turns)], axis=1) * skill.reach
        out = ground / skill.reach
    elif skill.kind is Kind.SECTOR:
        half = math.radians(skill.half)
        turns = np.arange(-half, half, step / skill.reach)
        arc = np.stack([np.cos(turns), np.sin(turns)], axis=1)
        along = np.arange(60, skill.reach, step)[:, None]
        sides = [along * (math.cos(half), side * math.sin(half)) for side in (-1, 1)]
        ground = np.concatenate([arc * skill.reach, *sides])
        away = [
            np.tile([-math.sin(half), side * math.cos(half)], (len(along), 1)) for side in (-1, 1)
        ]
        out = np.concatenate([arc, *away])
    else:
        along = np.arange(60, skill.reach, step)
        ground = np.concatenate(
            [np.stack([along, np.full_like(along, side * skill.half)], axis=1) for side in (-1, 1)]
        )
        out = np.concatenate([np.tile([0.0, side], (len(along), 1)) for side in (-1, 1)])
    both = np.stack([ground, ground + out * OUTSIDE_PX])
    turn = math.radians(angle)
    x = both[..., 0] * math.cos(turn) - both[..., 1] * math.sin(turn)
    y = both[..., 0] * math.sin(turn) + both[..., 1] * math.cos(turn)
    return np.stack([x, y * SQUASH], axis=-1)
