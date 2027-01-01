"""The skill bar: which of Q, W and E can be used, and is something in the way of a key press
(Issues #139 and #224).

Which skill sits on a key depends on the player's weapon and choice, so no picture of one ships
with the code. Like the avatar baseline, each icon at rest is remembered while nothing is going on.
The icons are opaque, so at rest one reads the same to the last bit; everything else is told by how
it differs from that (`screenshots/20261229-2144*` to `2148*`, docs/game/combat.md):

- **cooling**: darker, with the seconds left on it (`cooldown.py`);
- **a cast**: every icon is grey;
- **a flash**: for a moment every icon lights up at the end of a cast, and one alone when it is
  ready again. The bright part of it hides everything and is waited out;
- **aiming**: after a key that needs a place or a target the game fades its buttons into the scene
  until a click or Esc. The gear at the top right tells: at rest it is opaque too, and it never
  changes, so its picture does ship with the code.

How an icon looks when there is not enough energy has not been seen; it counts as not ready unless
it looks exactly as at rest, and whoever uses a skill looks at the energy as well.

Rectangles are in client pixels on a 1920x1080 client area, as in the state tree.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cache
from itertools import pairwise
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.state.combat.cooldown import read_seconds
from agl_agent.state.combat.equipment import Condition, Piece, look_at_equipment
from agl_agent.state.feature import ClientRect
from agl_agent.state.screen import CALIBRATED_SIZE, GATHER_ICON, GATHER_RAIL, OVERLAYS
from agl_contracts import HudReading, Situation
from agl_io.capture import Frame, Pixels

_REACH: Final = 20
"""Half the side of the square looked at in the middle of an icon."""
_RADIUS: Final = 18
"""The part of it the metal rim and the key's letter leave to the picture."""
_ICON_Y: Final = 1031
_ICONS_X: Final = {"q": 713, "w": 786, "e": 859, "r": 932, "d": 1005, "f": 1078}
SKILL_RECTS: Final = tuple(
    ClientRect(x - _REACH, _ICON_Y - _REACH, 2 * _REACH + 1, 2 * _REACH + 1)
    for x in _ICONS_X.values()
)
"""In the order of `Skill`."""

REST_S: Final = 1.5
"""How long the icon must stay the same, with nothing going on, to be taken as the one at rest."""
SAME_ICON: Final = 1.0
"""Two pictures of the icon closer than this are the same: mean difference per channel, 0 to 255. An
icon that cools down changes by more in `REST_S`: its brightness climbs by about 15 a second."""
READY_ICON: Final = 1.5
"""Closer than this to the icon at rest it is ready: 0.9 and less then, 2.1 in the last moment of
the cooldown, 10 and more before that."""
FLASH: Final = 40.0
"""How much brighter than at rest (mean of the brightest channel) an icon is while the flash hides
it. The flash adds up to 121; a cooling icon is always darker."""
CAST_COLOUR: Final = 40.0
"""The most mean saturation of an icon during a cast: 0 was measured, and 128 and more otherwise,
except in a flash."""
GEAR_RECT: Final = ClientRect(1878, 12, 31, 31)
AIMING: Final = 10.0
"""The gear differs from its picture by more than this while the buttons are faded: 18 to 27 then,
and at most 4.8 otherwise, in seven recordings and runs from 2026-12-20 to 12-29."""
REST_COLOUR: Final = 100.0
"""The least mean saturation of an icon at rest; the grey ones of a cast are below 70."""
CAST_BAR: Final = "a cast bar is up"
"""What `SkillBarLook.busy` says during a cast, also that of getting up after a fall."""
BROKEN: Final = "the equipment is broken"
"""What `SkillBarLook.busy` says when the weapon is broken; other pieces stop no attack."""
REST_ENERGY: Final = 0.5
"""The least share of energy at which the icon is taken as the one at rest."""
MOUNTED_LIKENESS: Final = 0.8
"""On a mount Q, W and E all show the same grey sword. In `recordings/i46/s6-05`, `i60` and `i106`
neighbours read 0.89 and more alike then, and on foot one pair of the two is always below 0.62."""


class Skill(StrEnum):
    """A key of the skills that the equipment gives: Q, W and E the weapon, R the armour, D the
    helmet, F the boots (Issue #246). All six icons look alike while they cool, flash or are greyed
    by a cast (`i243/s63-02`)."""

    Q = "q"
    W = "w"
    E = "e"
    R = "r"
    D = "d"
    F = "f"


WEAPON: Final = (Skill.Q, Skill.W, Skill.E)


SKILL_RECT: Final[Mapping[Skill, ClientRect]] = dict(zip(Skill, SKILL_RECTS, strict=True))


class SkillState(StrEnum):
    READY = "ready"
    COOLING = "cooling"
    CASTING = "casting"
    """Some skill is being cast; what comes after it does not show yet."""
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class SkillLook:
    state: SkillState = SkillState.UNKNOWN
    left_s: int | None = None
    """While it cools: the seconds left as the game writes them, None when they were not read."""


@dataclass(frozen=True, slots=True)
class SkillBarLook:
    skills: Mapping[Skill, SkillLook] = field(default_factory=dict[Skill, SkillLook])
    """A skill that is missing is unknown."""
    busy: str | None = None
    """What is in the way of a key press; None when nothing is."""
    aiming: bool = False
    """The game waits for a place or a target for a skill."""

    def of(self, skill: Skill) -> SkillLook:
        return self.skills.get(skill, SkillLook())

    @property
    def knows_weapon(self) -> bool:
        """Whether one of Q, W and E is known; it takes 1.5 quiet seconds on foot."""
        return any(self.of(skill).state is not SkillState.UNKNOWN for skill in WEAPON)

    @property
    def q_ready(self) -> bool | None:
        """None while that is not known."""
        state = self.of(Skill.Q).state
        return None if state is SkillState.UNKNOWN else state is SkillState.READY


_NOTHING: Final = SkillBarLook()


class SkillBar:
    """Feed it frames in order; not thread-safe. It sends no input."""

    def __init__(self, rest: Mapping[Skill, Pixels] | None = None) -> None:
        """`rest`: the icons as another one has learned them, for a run that begins in a fight."""
        self._rest: dict[Skill, Pixels] = dict(rest or {})
        """The icons at rest (BGR)."""
        self._still: dict[Skill, tuple[Pixels, int]] = {}
        """Each icon since when it has not changed, while nothing is going on."""

    @property
    def rest(self) -> Mapping[Skill, Pixels]:
        """A copy of what it has learned; the pictures in it are never changed."""
        return dict(self._rest)

    def look(self, frame: Frame, reading: HudReading) -> SkillBarLook:
        """`reading` is the same frame's."""
        size = (frame.meta.width, frame.meta.height)
        if reading.situation is None or size != CALIBRATED_SIZE:
            self._still.clear()
            return _NOTHING
        busy = _in_the_way(frame)
        aiming = busy is None and buttons_faded(frame)  # a panel may cover the gear
        icons = {skill: rect.cut(frame)[..., :3].copy() for skill, rect in SKILL_RECT.items()}
        quiet = busy is None and not aiming and _quiet(reading)
        for skill, icon in icons.items():
            if quiet and _colour(icon) >= REST_COLOUR:
                self._settle(skill, icon, reading.ts.monotonic_ns)
            else:
                self._still.pop(skill, None)
        if aiming or mounted(frame):
            return SkillBarLook({}, busy, aiming)
        casting = all(_colour(icons[skill]) <= CAST_COLOUR for skill in WEAPON)
        skills: dict[Skill, SkillLook] = {}
        for skill, icon in icons.items():
            rest = self._rest.get(skill)
            if rest is None:
                continue
            brighter = _brightness(icon) - _brightness(rest)
            if brighter > FLASH:
                if skill in WEAPON:  # one of the others that gets ready stops no attack
                    busy = busy or "the skill icons flash"
            elif casting:
                skills[skill] = SkillLook(SkillState.CASTING)
            else:
                skills[skill] = _judge(icon, rest, brighter)
        return SkillBarLook(skills, busy)

    def _settle(self, skill: Skill, icon: Pixels, now_ns: int) -> None:
        still = self._still.get(skill)
        if still is None or icon_difference(icon, still[0]) >= SAME_ICON:
            self._still[skill] = (icon, now_ns)
        elif now_ns - still[1] >= REST_S * 1e9:
            self._rest[skill] = icon


def _judge(icon: Pixels, rest: Pixels, brighter: float) -> SkillLook:
    if icon_difference(icon, rest) < READY_ICON:
        return SkillLook(SkillState.READY)
    left_s = read_seconds(icon, rest)
    if left_s is None and brighter > 0:
        return SkillLook(SkillState.READY)  # the last of the flash; a cooling icon is darker
    return SkillLook(SkillState.COOLING, left_s)


def buttons_faded(frame: Frame) -> bool:
    """Whether the game has faded its buttons, as it does while a skill is aimed. So does a lost
    connection, which the state tree tells."""
    gear = GEAR_RECT.cut(frame)[..., :3]
    return float(np.abs(gear.astype(np.int16) - _gear()).mean()) > AIMING


@cache
def _gear() -> NDArray[np.int16]:
    file = Path(__file__).with_name("hud_gear.png")
    picture = cv2.imread(str(file))
    if picture is None:
        raise FileNotFoundError(f"a reference picture is missing: {file}")
    return np.asarray(picture, dtype=np.int16)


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
        return CAST_BAR
    # Before the next: without a weapon the same swords are shown.
    if look_at_equipment(frame)[Piece.MAIN_HAND] is Condition.BROKEN:
        return BROKEN
    if mounted(frame):
        return "the character is mounted"
    return None


_y, _x = np.ogrid[-_REACH : _REACH + 1, -_REACH : _REACH + 1]
_DISC: Final[NDArray[np.bool_]] = np.asarray(np.hypot(_x, _y) < _RADIUS, dtype=np.bool_)


def mounted(frame: Frame) -> bool:
    """Whether Q, W and E show the placeholder they all share on a mount."""
    icons = [
        cv2.cvtColor(np.ascontiguousarray(rect.cut(frame)[..., :3]), cv2.COLOR_BGR2GRAY)[_DISC]
        for rect in (SKILL_RECT[skill] for skill in WEAPON)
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
