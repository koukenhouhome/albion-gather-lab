"""Drawing the player's and the target's frames, and the skill bar, for tests: no recording needed.

The drawn frame is read by the same code as a real one, so tests of whatever uses the combat look
can show it a fight, a hit or another avatar. The numbers come from the reference lines, so only
their texts can be drawn (`agl_agent.state.combat.figures`).
"""

from enum import StrEnum
from pathlib import Path
from typing import Final

import cv2
import numpy as np

from agl_agent.state.combat.figures import LINE_SIZE, reference_lines
from agl_agent.state.combat.skill_bar import GEAR_RECT, SKILL_RECTS
from agl_agent.state.screen import CALIBRATED_SIZE, PORTRAIT_CENTRE
from agl_io.capture import Pixels

BEIGE: Final = (170, 205, 230)
GROUND: Final = (60, 110, 170)
SAND: Final = (40, 120, 240)
"""Ground as orange as the combat glow."""
AVATAR: Final = (110, 100, 130)
HIT: Final = (10, 10, 150)
_GLOW: Final = (40, 120, 240)
_RIM: Final = (120, 115, 110)
_EDGE: Final = (45, 45, 45)

_LINES: Final = dict(reference_lines())


def draw_hud(
    *,
    hp: str = "2307/2307",
    mp: str = "352/352",
    glow: bool = False,
    red: bool = False,
    avatar: tuple[int, int, int] = AVATAR,
    portrait: bool = True,
    target_hp: str | None = None,
    target_mp: str = "71/71",
    level: int | None = 3,
    ground: tuple[int, int, int] = GROUND,
    skills: Skills | None = None,
    aiming: bool = False,
) -> Pixels:
    """A BGRA client area with the player's frame, and the target's when `target_hp` is given. `red`
    is a hit on the player; `level=None` draws a numeral nobody knows; `portrait=False` leaves the
    portrait out, as in the moment after a loading screen; `skills` draws the skill bar as well;
    `aiming` fades the gear at the top right, as while a skill waits for its target."""
    width, height = CALIBRATED_SIZE
    image = np.zeros((height, width, 4), dtype=np.uint8)
    image[..., :3] = ground
    image[..., 3] = 255
    image[20:40, 90:190, :3] = BEIGE
    if portrait:
        y, x = np.ogrid[:height, :width]
        distance = np.hypot(x - PORTRAIT_CENTRE[0], y - PORTRAIT_CENTRE[1])
        image[distance < 36, :3] = _RIM
        image[distance < 31, :3] = _GLOW if glow else avatar
        image[distance < 25, :3] = HIT if red else avatar
    _bar(image, 88, 45, hp, energy=False)
    _bar(image, 88, 59, mp, energy=True)
    if target_hp is not None:
        image[18:44, 335:457, :3] = BEIGE
        image[44, 335:457, :3] = _EDGE
        _bar(image, 342, 45, target_hp, energy=False)
        _bar(image, 342, 59, target_mp, energy=True)
        image[60:81, 318:339, :3] = 0
        if level is not None:
            badge = cv2.imread(str(Path(__file__).with_name(f"level_{level}.png")))
            if badge is None:
                raise ValueError(f"there is no picture of level {level}")
            image[64:77, 322:336, :3] = badge
        else:
            image[64:77, 326:328, :3] = 230
            image[70:72, 322:336, :3] = 230
    gear = cv2.imread(str(Path(__file__).with_name("hud_gear.png")))
    assert gear is not None
    end_y, end_x = GEAR_RECT.y + GEAR_RECT.height, GEAR_RECT.x + GEAR_RECT.width
    image[GEAR_RECT.y : end_y, GEAR_RECT.x : end_x, :3] = gear // 2 + 60 if aiming else gear
    if skills is not None:
        _skills(image, skills)
    return image


class Skills(StrEnum):
    """How the icons on Q, W and E look."""

    READY = "ready"
    COOLING = "cooling"
    """Q was just used: dark, with a number on it."""
    CAST = "cast"
    """Everything is grey."""
    FLASH = "flash"
    """Lit up for a moment, as when a skill becomes ready."""
    MOUNTED = "mounted"
    """The same grey sword everywhere."""


def _skills(image: Pixels, state: Skills) -> None:
    height, width = SKILL_RECTS[0].height, SKILL_RECTS[0].width
    y, x = np.mgrid[:height, :width].astype(np.float32)
    for number, rect in enumerate(SKILL_RECTS):
        shape = [x / width, y / height, ((x + y) % 14) / 14][number % 3]
        if state is Skills.MOUNTED:
            shape = np.abs(x - y) / width
        light = 100 + 130 * shape
        icon = np.stack([0.1 * light, (0.4 + 0.2 * (number % 3)) * light, light], axis=2)
        if number >= 3:  # blue, as no weapon skill is
            icon = icon[..., ::-1]
        if state in (Skills.CAST, Skills.MOUNTED):
            icon = np.repeat(icon.mean(axis=2, keepdims=True), 3, axis=2)
        elif state is Skills.FLASH:
            icon = 255 - (255 - icon) * 0.2
        elif state is Skills.COOLING and number == 0:
            icon = icon * 0.6
            icon[14:26, 16:24] = 255
        rect_y, rect_x = slice(rect.y, rect.y + height), slice(rect.x, rect.x + width)
        image[rect_y, rect_x, :3] = icon.astype(np.uint8)


def _bar(image: Pixels, x: int, y: int, text: str, *, energy: bool) -> None:
    line = _LINES[text]
    width, height = LINE_SIZE
    current, maximum = (int(number) for number in text.split("/"))
    end = x - 2 + round(112.5 * current / maximum)
    colour = (140, 110, 40) if energy else (40, 40, 220)
    image[y : y + height, x - 2 : end, :3] = colour
    part = image[y : y + height, x : x + width, :3]
    part[:] = np.maximum(part, np.where(line > 90, line, 0)[..., None])


def draw_inventory(image: Pixels) -> None:
    """The title of the open inventory, which is what tells it (Issue #70)."""
    file = Path(__file__).parents[1] / "inventory_title.png"
    title = cv2.imread(str(file))
    if title is None:
        raise FileNotFoundError(f"a reference picture is missing: {file}")
    image[110:142, 1632:1686, :3] = title
