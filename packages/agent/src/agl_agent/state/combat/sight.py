"""One frame's top left corner, measured (Issues #134 and #135): no memory, no judgement.

Everything here lies in the opaque interface of the player's and the target's frames, so day,
night and the scene do not matter while it is up; whether it is up is told by the same features
the state tree uses. Rectangles are in client pixels on a 1920x1080 client area; other sizes are
not read, as in the tree.
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.state.combat.figures import INK, LINE_SIZE, read_figures
from agl_agent.state.combat.gauge import Bar
from agl_agent.state.feature import ClientRect
from agl_agent.state.screen import (
    CALIBRATED_SIZE,
    COMBAT_GLOW,
    NAME_PLATE,
    PORTRAIT_CENTRE,
    TARGET_PLATE,
)
from agl_io.capture import Frame, Pixels

_LINE_W, _LINE_H = LINE_SIZE
_PLAYER_X: Final = 88
_TARGET_X: Final = 342
_HP_Y: Final = 45
_MP_Y: Final = 59

PORTRAIT_RADIUS: Final = 24
"""The part of the portrait the glow and the metal frame leave to the picture."""
PORTRAIT_RECT: Final = ClientRect(
    PORTRAIT_CENTRE[0] - PORTRAIT_RADIUS,
    PORTRAIT_CENTRE[1] - PORTRAIT_RADIUS,
    2 * PORTRAIT_RADIUS + 1,
    2 * PORTRAIT_RADIUS + 1,
)
"""The square round it, which an avatar baseline keeps."""
_TARGET_PORTRAIT_CENTRE: Final = (300, 44)
TARGET_PORTRAIT_RECT: Final = ClientRect(
    _TARGET_PORTRAIT_CENTRE[0] - PORTRAIT_RADIUS,
    _TARGET_PORTRAIT_CENTRE[1] - PORTRAIT_RADIUS,
    2 * PORTRAIT_RADIUS + 1,
    2 * PORTRAIT_RADIUS + 1,
)
"""The same square round the target's portrait. It is a drawing, not a view of the creature: at rest
one kind gives the same pixels in every frame, to within 1 of 255, whatever the scene and the time
of day (Issue #127, `recordings/i46`, `i60`, `i106`). It turns red when the target is hit, and fades
back."""
_REDNESS_RADIUS: Final = 14
"""How far from the middle redness is measured. The glow spreads inwards as it pulses: within 24
pixels it raises the redness from 16 to 60, close to a fading hit (74); within 14 pixels only from
28 to 31, while a hit reads 78 or more (`recordings/i106/s24-22` and `s20-04`)."""

_FILL_X: Final = -2
"""The bars' inside starts this many pixels left of the text's rectangle."""
_FILL_WIDTH: Final = 114
_FILL_FULL: Final = 112.5
"""How many columns are filled at 100%, fitted on the 216 lines of `state_obs_tune_v5`."""
_FILL_TOP: Final = 2
_FILL_HEIGHT: Final = 8
_FILLED_ROWS: Final = 2
"""A column counts as filled when at least this many of its pixels have the fill's colour; the
white figures cover the rest."""
_FIGURE_MARGIN: Final = 2
"""A column this close to a bright pixel may be hidden by a figure or its dark outline, so without
the fill's colour it says nothing."""

_LEVEL_RECT: Final = ClientRect(322, 64, 14, 13)
"""The Roman numeral on the badge at the lower right of the target's portrait."""
_LEVELS: Final = {1: "level_1.png", 2: "level_2.png", 3: "level_3.png", 4: "level_4.png"}
"""The numerals known so far, in grey, cut at `_LEVEL_RECT`: I from `recordings/i60/s14-04` 0911, II
from `recordings/i46/s4-03` 0075, III from `recordings/i106/s24-22` 0150, IV
from `frames/20270101-203753-075c` f15142. Creatures of other levels
read as unknown until a picture of theirs is added (#135)."""
_LEVEL_LIKENESS: Final = 0.9
"""On the 54 target frames of `state_obs_tune_v5` II and III read 1.00 against their own picture and
-0.37 against each other's. IV reads 0.65 at most against the others (2027-01-01)."""


@dataclass(frozen=True, slots=True)
class TargetSight:
    hp: Bar
    mp: Bar
    level: int | None
    level_likeness: float
    """0 when the level is unknown."""


@dataclass(frozen=True, slots=True)
class HudSight:
    """What one frame shows of the two frames."""

    glow: float
    """`COMBAT_GLOW`'s value."""
    redness: float
    hp: Bar
    mp: Bar
    target: TargetSight | None
    portrait: Pixels
    """The BGR pixels of `PORTRAIT_RECT`, copied, so the frame can go."""

    @property
    def glows(self) -> bool:
        return COMBAT_GLOW.holds(self.glow)


def look_at_hud(frame: Frame) -> HudSight | None:
    """Measure the frame; None while the player's name plate is not up or the size is another."""
    if (frame.meta.width, frame.meta.height) != CALIBRATED_SIZE:
        return None
    if not NAME_PLATE.holds(NAME_PLATE.measure(frame)):
        return None
    portrait = PORTRAIT_RECT.cut(frame)[..., :3].copy()
    target = None
    if TARGET_PLATE.holds(TARGET_PLATE.measure(frame)):
        level, likeness = _level(frame)
        target = TargetSight(
            hp=_bar(frame, _TARGET_X, _HP_Y, _RED),
            mp=_bar(frame, _TARGET_X, _MP_Y, _BLUE),
            level=level,
            level_likeness=likeness,
        )
    return HudSight(
        glow=COMBAT_GLOW.measure(frame),
        redness=redness(portrait),
        hp=_bar(frame, _PLAYER_X, _HP_Y, _RED),
        mp=_bar(frame, _PLAYER_X, _MP_Y, _BLUE),
        target=target,
        portrait=portrait,
    )


def _disc(radius: int) -> NDArray[np.bool_]:
    """The pixels of `PORTRAIT_RECT` closer than `radius` to its middle."""
    y, x = np.ogrid[: PORTRAIT_RECT.height, : PORTRAIT_RECT.width]
    near = np.hypot(x - PORTRAIT_RADIUS, y - PORTRAIT_RADIUS) < radius
    return np.asarray(near, dtype=np.bool_)


_MIDDLE: Final = _disc(_REDNESS_RADIUS)
PORTRAIT_DISC: Final = _disc(PORTRAIT_RADIUS)


def portrait_only(square: Pixels) -> Pixels:
    """The BGR pixels of a portrait's square with everything outside the disc black, so that the
    frame round it, which changes with the glow, takes no part when two are compared."""
    only = square[..., :3].copy()
    only[~PORTRAIT_DISC] = 0
    return only


def redness(portrait: Pixels) -> float:
    """The mean of R - (G + B) / 2 in the middle of a portrait (BGR)."""
    blue, green, red = portrait[_MIDDLE].astype(np.float32).mean(axis=0).tolist()
    return round(red - (green + blue) / 2, 2)


type _Fill = tuple[tuple[int, int], int, int]
"""The fill's colour: an HSV hue range (it wraps if lo > hi), the least saturation and value."""
_RED: Final[_Fill] = ((175, 8), 170, 60)
_BLUE: Final[_Fill] = ((95, 115), 120, 60)


def _bar(frame: Frame, x: int, y: int, fill: _Fill) -> Bar:
    line = ClientRect(x, y, _LINE_W, _LINE_H).cut(frame)[..., :3].min(axis=2)
    inside = ClientRect(x + _FILL_X, y + _FILL_TOP, _FILL_WIDTH, _FILL_HEIGHT).cut(frame)
    return Bar(figures=read_figures(line), filled=_filled(inside, fill))


def _filled(inside: Pixels, fill: _Fill) -> tuple[float, float]:
    """The filled share of a bar, as a range: the places that best part filled columns from empty
    ones. Columns under a figure count for neither side."""
    (low, high), saturation, value = fill
    hsv = cv2.cvtColor(np.ascontiguousarray(inside[..., :3]), cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue = (h >= low) & (h <= high) if low <= high else (h >= low) | (h <= high)
    column = (hue & (s >= saturation) & (v >= value)).sum(axis=0) >= _FILLED_ROWS
    bright = (inside[..., :3].min(axis=2) >= INK).any(axis=0)
    hidden = np.convolve(bright, np.ones(2 * _FIGURE_MARGIN + 1), mode="same") > 0
    votes = np.where(column, 1, np.where(hidden, 0, -1))
    score = np.concatenate([[0], np.cumsum(votes)])
    ends = np.flatnonzero(score == score.max())
    return min(1.0, int(ends[0]) / _FILL_FULL), min(1.0, int(ends[-1]) / _FILL_FULL)


def _level(frame: Frame) -> tuple[int | None, float]:
    """The target's level and its likeness, or (None, 0.0) for a numeral not known."""
    badge = cv2.cvtColor(np.ascontiguousarray(_LEVEL_RECT.cut(frame)[..., :3]), cv2.COLOR_BGR2GRAY)
    likeness = {
        level: float(cv2.matchTemplate(badge, picture, cv2.TM_CCOEFF_NORMED)[0, 0])
        for level, picture in _level_pictures().items()
    }
    level = max(likeness, key=likeness.__getitem__)
    if likeness[level] < _LEVEL_LIKENESS:
        return None, 0.0
    return level, round(min(1.0, likeness[level]), 3)


@cache
def _level_pictures() -> dict[int, NDArray[np.uint8]]:
    pictures: dict[int, NDArray[np.uint8]] = {}
    for level, name in _LEVELS.items():
        file = Path(__file__).with_name(name)
        picture = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
        if picture is None:
            raise FileNotFoundError(f"a reference picture is missing: {file}")
        if picture.shape != (_LEVEL_RECT.height, _LEVEL_RECT.width):
            raise ValueError(f"{name} is {picture.shape}, not the size of its rectangle")
        pictures[level] = np.asarray(picture, dtype=np.uint8)
    return pictures
