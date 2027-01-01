"""Where to click to send a skill towards a creature, or to drop one on it (Issues #231, #254).

A skill with a direction, like Raging Flare (W), flies from the character towards the place clicked
and bursts at the first enemy: only the direction counts. The click goes onto the ground behind the
creature. On the way to it the character's own basic attacks fly, and the input layer refuses a
click where the picture changes: 3 of the first 6 (docs/trials/2026-12-29-skills.md). Where no click
may go behind it, part of the way there has to do.
"""

import math
from collections.abc import Iterable
from typing import Final

import numpy as np
from numpy.typing import NDArray

from agl_agent.click_area import clickable
from agl_agent.state.combat import Skill, SkillBarLook, SkillState
from agl_agent.state.combat.target_bar import selected_bar
from agl_contracts import ClientPoint, HudReading, Situation

FEET: Final = ClientPoint(x=960, y=500)
"""Where the character stands in the picture."""
NEAREST_PX: Final = 150
"""Not nearer: the character and what it carries reach that far."""
FARTHEST_PX: Final = 400
SHARE: Final = 0.6
"""Of the way to the creature."""
BEHIND_PX: Final = 110
"""So far behind its feet,"""
TALL_PX: Final = 100
"""and so much farther when it stands above the character in the picture: its body is in between."""
TURNED_DEG: Final = 20.0
"""A creature that has moved this far round since the decision is not where the click goes."""


def target_stands(
    pixels: NDArray[np.uint8],
    reading: HudReading,
    skills: SkillBarLook,
    placed: Iterable[Skill] = (Skill.W,),
) -> ClientPoint | None:
    """Where the target is, for the `placed` skills, which need a click. It takes a search of the
    picture, so only when there is a use for it: in a fight, while one of them is ready."""
    if reading.situation is not Situation.FIGHTING or reading.target is None:
        return None
    if all(skills.of(skill).state is not SkillState.READY for skill in placed):
        return None
    bar = selected_bar(pixels)
    return None if bar is None else bar.feet


def aim_at(creature: ClientPoint) -> ClientPoint | None:
    """The place to click for a creature whose feet are there; None if no click may go that way."""
    dx, dy = creature.x - FEET.x, creature.y - FEET.y
    away = math.hypot(dx, dy)
    if away < 1:
        return None
    behind = away + BEHIND_PX + TALL_PX * max(0.0, -dy / away)
    at = _towards(dx / away, dy / away, max(behind, NEAREST_PX))
    if clickable(at.x, at.y):
        return at
    length = min(max(away * SHARE, NEAREST_PX), FARTHEST_PX)
    while length >= NEAREST_PX:
        at = _towards(dx / away, dy / away, length)
        if clickable(at.x, at.y):
            return at
        length -= 25
    return None


def drop_on(creature: ClientPoint) -> ClientPoint | None:
    """The place to click for a skill that works where it is dropped; None if no click may go
    there. Not tried in the game: the input layer may refuse it, because the creature moves."""
    return creature if clickable(creature.x, creature.y) else None


def _towards(x: float, y: float, length: float) -> ClientPoint:
    return ClientPoint(x=round(FEET.x + x * length), y=round(FEET.y + y * length))


def turned(before: ClientPoint, now: ClientPoint) -> bool:
    """Whether the two places lie in different directions."""
    a = math.atan2(before.y - FEET.y, before.x - FEET.x)
    b = math.atan2(now.y - FEET.y, now.x - FEET.x)
    return abs(math.degrees(math.remainder(a - b, math.tau))) > TURNED_DEG
