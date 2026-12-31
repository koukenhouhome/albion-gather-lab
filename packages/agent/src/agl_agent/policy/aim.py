"""Where to click to send a skill towards a creature (Issue #231).

Raging Flare (W) flies from the character towards the place clicked and bursts at the first enemy:
only the direction counts. The click goes onto the ground part of the way there, nearer than the
creature when it is far, which keeps it off the creature that moves.
"""

import math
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
TURNED_DEG: Final = 20.0
"""A creature that has moved this far round since the decision is not where the click goes."""


def target_stands(
    pixels: NDArray[np.uint8], reading: HudReading, skills: SkillBarLook
) -> ClientPoint | None:
    """Where the target is, for a skill that needs a direction. It takes a search of the picture, so
    only when there is a use for it: in a fight, while W is ready."""
    if reading.situation is not Situation.FIGHTING or reading.target is None:
        return None
    if skills.of(Skill.W).state is not SkillState.READY:
        return None
    bar = selected_bar(pixels)
    return None if bar is None else bar.feet


def aim_at(creature: ClientPoint) -> ClientPoint | None:
    """The place to click for a creature whose feet are there; None if no click may go that way."""
    dx, dy = creature.x - FEET.x, creature.y - FEET.y
    away = math.hypot(dx, dy)
    if away < 1:
        return None
    length = min(max(away * SHARE, NEAREST_PX), FARTHEST_PX)
    while length >= NEAREST_PX:
        at = ClientPoint(x=round(FEET.x + dx / away * length), y=round(FEET.y + dy / away * length))
        if clickable(at.x, at.y):
            return at
        length -= 25
    return None


def turned(before: ClientPoint, now: ClientPoint) -> bool:
    """Whether the two places lie in different directions."""
    a = math.atan2(before.y - FEET.y, before.x - FEET.x)
    b = math.atan2(now.y - FEET.y, now.x - FEET.x)
    return abs(math.degrees(math.remainder(a - b, math.tau))) > TURNED_DEG
