"""The skill bar: is Q ready, and is something in the way of a key press (Issue #139).

Which skill sits on Q depends on the player's weapon and choice, so no picture of it ships with the
code. Like the avatar baseline, the Q icon at rest is remembered while nothing is going on, and in a
fight Q is ready when its icon looks like that. The icons are opaque, so at rest one reads the same
to the last bit; while it cools down it is darker with a number on it, and during a cast every icon
is grey (`recordings/i106/s24-22` files 193 to 196). When a skill becomes ready again its icon
lights up for a moment: that is waited out. While the player aims a skill with the mouse the icons
fade into the scene, which reads as not ready (`recordings/i60/s14-01` files 585 and 586).

How the icon looks when there is not enough energy has not been seen yet (#142); it counts as not
ready unless it looks exactly as at rest.

Rectangles are in client pixels on a 1920x1080 client area, as in the state tree.
"""

from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.state.feature import ClientRect
from agl_agent.state.screen import CALIBRATED_SIZE, GATHER_ICON, GATHER_RAIL, OVERLAYS
from agl_contracts import HudReading, Situation
from agl_io.capture import Frame, Pixels

_REACH: Final = 20
"""Half the side of the square looked at in the middle of an icon."""
_RADIUS: Final = 18
"""The part of it the metal rim and the key's letter leave to the picture."""
_ICON_Y: Final = 1031
_ICONS_X: Final = {"q": 713, "w": 786, "e": 859}
Q_RECT: Final = ClientRect(_ICONS_X["q"] - _REACH, _ICON_Y - _REACH, 2 * _REACH + 1, 2 * _REACH + 1)
SKILL_RECTS: Final = tuple(
    ClientRect(x - _REACH, _ICON_Y - _REACH, 2 * _REACH + 1, 2 * _REACH + 1)
    for x in _ICONS_X.values()
)

REST_S: Final = 1.5
"""How long the icon must stay the same, with nothing going on, to be taken as the one at rest."""
SAME_ICON: Final = 1.0
"""Two pictures of the icon closer than this are the same: mean difference per channel, 0 to 255. An
icon that cools down changes by more in `REST_S`: its brightness climbs by about 15 a second."""
READY_ICON: Final = 5.0
"""Closer than this to the icon at rest it is ready: a cooling icon is 20 and more away until its
last moment."""
FLASH: Final = 3.0
"""How much brighter than at rest (mean of the brightest channel) a flashing icon is. A cooling one
is always darker; the flash adds 4 to 69 (`recordings/i60/s14-01` files 196 to 220)."""
REST_COLOUR: Final = 100.0
"""The least mean saturation of an icon at rest; the grey ones of a cast are below 70."""
REST_ENERGY: Final = 0.5
"""The least share of energy at which the icon is taken as the one at rest."""
MOUNTED_LIKENESS: Final = 0.8
"""On a mount Q, W and E all show the same grey sword. In `recordings/i46/s6-05`, `i60` and `i106`
neighbours read 0.89 and more alike then, and on foot one pair of the two is always below 0.62."""


@dataclass(frozen=True, slots=True)
class SkillBarLook:
    q_ready: bool | None
    """None while the icon at rest is not known."""
    busy: str | None
    """What is in the way of a key press; None when nothing is."""


_NOTHING: Final = SkillBarLook(None, None)


class SkillBar:
    """Feed it frames in order; not thread-safe. It opens no file and sends no input."""

    def __init__(self) -> None:
        self._rest: Pixels | None = None
        """The Q icon at rest (BGR, `Q_RECT`)."""
        self._still: tuple[Pixels, int] | None = None
        """The icon since when it has not changed, while nothing is going on."""

    def look(self, frame: Frame, reading: HudReading) -> SkillBarLook:
        """`reading` is the same frame's."""
        size = (frame.meta.width, frame.meta.height)
        if reading.situation is None or size != CALIBRATED_SIZE:
            self._still = None
            return _NOTHING
        busy = _in_the_way(frame)
        icon = Q_RECT.cut(frame)[..., :3].copy()
        if busy is None and _quiet(reading) and _colour(icon) >= REST_COLOUR:
            self._settle(icon, reading.ts.monotonic_ns)
        else:
            self._still = None
        rest = self._rest
        if rest is None:
            return SkillBarLook(None, busy)
        if busy is None and _brightness(icon) > _brightness(rest) + FLASH:
            busy = "the skill icons flash"
        return SkillBarLook(icon_difference(icon, rest) < READY_ICON, busy)

    def _settle(self, icon: Pixels, now_ns: int) -> None:
        still = self._still
        if still is None or icon_difference(icon, still[0]) >= SAME_ICON:
            self._still = (icon, now_ns)
        elif now_ns - still[1] >= REST_S * 1e9:
            self._rest = icon


def _quiet(reading: HudReading) -> bool:
    """No fight, no target, and energy enough that the icon is not dimmed for the lack of it."""
    energy = reading.mp
    return (
        reading.situation is Situation.NO_TARGET
        and reading.glow_at != reading.ts
        and energy is not None
        and energy.current is not None
        and energy.maximum is not None
        and energy.current >= REST_ENERGY * energy.maximum
    )


def _in_the_way(frame: Frame) -> str | None:
    """A gathering bar is not in the way: an attack breaks the gathering off, as it should."""
    for overlay in OVERLAYS:
        if overlay.holds(overlay.measure(frame)):
            return f"a panel is open ({overlay.name})"
    if GATHER_RAIL.holds(GATHER_RAIL.measure(frame)) and not GATHER_ICON.holds(
        GATHER_ICON.measure(frame)
    ):
        return "a cast bar is up"
    if mounted(frame):
        return "the character is mounted"
    return None


_y, _x = np.ogrid[-_REACH : _REACH + 1, -_REACH : _REACH + 1]
_DISC: Final[NDArray[np.bool_]] = np.asarray(np.hypot(_x, _y) < _RADIUS, dtype=np.bool_)


def mounted(frame: Frame) -> bool:
    """Whether Q, W and E show the placeholder they all share on a mount."""
    icons = [
        cv2.cvtColor(np.ascontiguousarray(rect.cut(frame)[..., :3]), cv2.COLOR_BGR2GRAY)[_DISC]
        for rect in SKILL_RECTS
    ]
    return all(_likeness(one, other) >= MOUNTED_LIKENESS for one, other in pairwise(icons))


def _likeness(one: NDArray[Any], other: NDArray[Any]) -> float:
    """Normalised correlation, -1 to 1; 0 when one of them is a plain colour."""
    a = one.astype(np.float64) - one.mean()
    b = other.astype(np.float64) - other.mean()
    spread = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / spread if spread > 0 else 0.0


def icon_difference(one: Pixels, other: Pixels) -> float:
    """The mean absolute difference of two icons inside the disc, per channel."""
    a = one[_DISC].astype(np.int16)
    b = other[_DISC].astype(np.int16)
    return float(np.abs(a - b).mean())


def _brightness(icon: Pixels) -> float:
    return float(icon.max(axis=2)[_DISC].mean())


def _colour(icon: Pixels) -> float:
    """The mean saturation inside the disc."""
    hsv = cv2.cvtColor(np.ascontiguousarray(icon), cv2.COLOR_BGR2HSV)
    return float(hsv[..., 1][_DISC].mean())
