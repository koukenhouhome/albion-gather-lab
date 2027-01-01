"""When to use the skills of the armour, the helmet and the boots (Issue #246).

    F (Rejuvenating Sprint)   80 % faster for 5 s: to get out of a skill's area in time
    R (Everlasting Spirit)    hurt within 1.5 s of the key, the character cannot be hurt for 3 s
    D (Energy Shield)         takes up about 190 damage within 3 s

All three work at once, need neither target nor place, and cool for 30, 45 and 25 s. So they are
kept for what walking cannot avoid: a skill's area with no time to get out, or blows at low health.

What they do is known from the game's public data by their icons, not from a fight: nothing has
pressed them yet (docs/game/combat.md). `DefenceParams.armour` is therefore off.
"""

from typing import Final

from agl_agent.state.combat import Skill, SkillBarLook, SkillState
from agl_contracts import FightKey, Gauge

SPRINT: Final = 1.8
"""How much faster the character walks after F."""
KEY_TO_CLICK_S: Final = 0.12
"""The click of a sprint comes this long after the key."""
SPIRIT_S: Final = 1.3
"""R waits 1.5 s for a blow; a little less, because the time of the blow is a guess."""
SHIELD_S: Final = 2.5
"""And D's shield lasts 3 s."""
WORKS_S: Final = 0.2
"""From the key until it works, the way to the server included: later is too late for this blow."""
SPIRIT_ENERGY: Final = 0.15
"""The share of all energy that R takes."""

ARMOUR_KEYS: Final = {
    FightKey.SKILL_R: Skill.R,
    FightKey.SKILL_D: Skill.D,
    FightKey.SKILL_F: Skill.F,
}


def sprints(bar: SkillBarLook | None) -> bool:
    """Whether F can be used."""
    return bar is not None and bar.of(Skill.F).state is SkillState.READY


def spirit_ready(bar: SkillBarLook | None) -> bool:
    """Whether R can be used, its energy aside."""
    return bar is not None and bar.of(Skill.R).state is SkillState.READY


def shield(bar: SkillBarLook | None, energy: Gauge | None, hit_in_s: float) -> FightKey | None:
    """The key that takes the blow coming in `hit_in_s`, or None: none is ready, or it is too early
    to press one."""
    if bar is None:
        return None
    if (
        hit_in_s <= SPIRIT_S
        and spirit_ready(bar)
        and energy is not None
        and energy.current is not None
        and energy.maximum is not None
        and energy.current >= SPIRIT_ENERGY * energy.maximum
    ):
        return FightKey.SKILL_R
    if hit_in_s <= SHIELD_S and bar.of(Skill.D).state is SkillState.READY:
        return FightKey.SKILL_D
    return None
