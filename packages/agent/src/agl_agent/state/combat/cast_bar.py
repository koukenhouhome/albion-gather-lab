"""The bar under a creature that is casting a skill (Issue #243).

It is drawn over the scene, at the creature's feet, and nothing on the ground covers it: smoke and
leaves hide the area of a skill (`agl_agent.telegraph`), but not this. How far it is filled tells
how long the skill still takes. Two kinds:

- the plain one: a round icon, a metal clip, the filling, an arrow head;
- the strong one, with a heavy spiked frame: the fireball that follows the player.

Two small opaque parts of each are looked for at their fixed distance, below each health bar. Not
every skill has one: the cutthroats' wide sector shows on the ground only.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.state.combat.target_bar import HealthBar
from agl_contracts import ClientPoint

type Pixels = NDArray[np.uint8]

ASIDE: Final = (-90, 90)
BELOW: Final = (112, 156)
"""Where the first part may lie, from the top left corner of the health bar."""
LEAST: Final = 0.72
"""How much both parts together have to look like the pictures."""


@dataclass(frozen=True, slots=True)
class _Look:
    first: str
    second: str
    apart: tuple[int, int]
    """From the top left corner of the first picture to that of the second."""
    filling: tuple[int, int, int]
    """Where the filling lies, from the first picture's corner: x from, x to, y."""


PLAIN: Final = _Look("cast_clip.png", "cast_end.png", (106, 1), (9, 106, 7))
STRONG: Final = _Look("cast_strong_middle.png", "cast_strong_end.png", (72, 5), (-30, 74, 16))


@dataclass(frozen=True, slots=True)
class CastBar:
    strong: bool
    filled: float
    """0 when the cast begins, 1 when the skill goes out."""
    score: float
    feet: ClientPoint
    """About where the creature stands."""


def cast_bars(pixels: Pixels, creatures: Iterable[HealthBar]) -> tuple[CastBar, ...]:
    """The casts going on below these health bars (BGRA or BGR pixels)."""
    found = (_below(pixels, creature) for creature in creatures)
    return tuple(bar for bar in found if bar is not None)


def _below(pixels: Pixels, creature: HealthBar) -> CastBar | None:
    best: CastBar | None = None
    for look in (PLAIN, STRONG):
        bar = _find(pixels, creature, look)
        if bar is not None and (best is None or bar.score > best.score):
            best = bar
    return best


def _find(pixels: Pixels, creature: HealthBar, look: _Look) -> CastBar | None:
    first, second = _picture(look.first), _picture(look.second)
    left, top = creature.x + ASIDE[0], creature.y + BELOW[0]
    right, bottom = creature.x + ASIDE[1], creature.y + BELOW[1]
    dx, dy = look.apart
    height, width = pixels.shape[:2]
    # Room for the pictures, for the other part and for a row of play between the two.
    if left < 0 or top < 1 or right + dx + 40 > width or bottom + dy + 40 > height:
        return None
    one = _match(pixels, left, top, right, bottom, first)
    other = _match(pixels, left + dx, top + dy - 1, right + dx, bottom + dy + 1, second)
    others = [other[play : play + len(one)] for play in range(3)]
    both = (one + np.maximum.reduce(others)) / 2
    row, column = np.unravel_index(int(np.argmax(both)), both.shape)
    score = float(both[row, column])
    if score < LEAST:
        return None
    x, y = left + int(column), top + int(row)
    start, end, down = look.filling
    line = pixels[y + down - 1 : y + down + 2, x + start : x + end, :3].astype(np.int16)
    blue, green, red = line[..., 0], line[..., 1], line[..., 2]
    coloured = ((red - blue >= 90) & (blue <= 70) & ((green <= 90) | (green >= red - 40))).mean(0)
    run = np.flatnonzero(coloured < 0.5)
    filled = (int(run[0]) if len(run) else end - start) / (end - start)
    feet = ClientPoint(x=creature.feet.x, y=creature.feet.y + 25)
    return CastBar(look is STRONG, round(filled, 2), round(score, 3), feet)


def _match(
    pixels: Pixels, left: int, top: int, right: int, bottom: int, picture: Pixels
) -> NDArray[np.float32]:
    """How much the picture looks like the place at each corner from (left, top) on."""
    high, wide = picture.shape[:2]
    part = np.ascontiguousarray(pixels[top : bottom + high - 1, left : right + wide - 1, :3])
    # Blurred a little, for the bar may lie half a pixel off.
    grey = cv2.GaussianBlur(cv2.cvtColor(part, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    found = cv2.matchTemplate(grey, picture, cv2.TM_CCOEFF_NORMED)
    return np.asarray(found, dtype=np.float32)


@cache
def _picture(name: str) -> Pixels:
    data = resources.files("agl_agent.state.combat").joinpath(name).read_bytes()
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if picture is None:
        raise ValueError(f"cannot read {name}")
    return np.asarray(cv2.GaussianBlur(picture, (3, 3), 0), dtype=np.uint8)
