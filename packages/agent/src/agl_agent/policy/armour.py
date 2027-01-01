"""When to use the skills of the armour, the helmet and the boots (Issues #246 and #254).

What they do comes from the loadout. With the skills worn now:

    F (Rejuvenating Sprint)   80 % faster for 5 s: to get out of a skill's area in time
    R (Everlasting Spirit)    hurt within 1.5 s of the key, the character cannot be hurt for 3 s
    D (Energy Shield)         takes up about 190 damage within 3 s

Only skills that work on the character itself as soon as the key is pressed are used, so neither
target nor place is needed: those that make it immune, then those that shield it, and for walking
away those that make it faster. Ice Block is left out: nothing else can be done for its 4 s. They
cool for long, so they are kept for what walking cannot avoid: a skill's area with no time to get
out, or blows at low health.

What they do is known from the game's descriptions, not from a fight: nothing has pressed them yet
(docs/game/combat.md). `DefenceParams.armour` is therefore off.
"""

from dataclasses import dataclass
from typing import Final

from agl_agent.gear.loadout import Loadout
from agl_agent.gear.skills import Aim, GearSkill, Use
from agl_agent.state.combat import Skill, SkillBarLook, SkillState
from agl_contracts import FightKey, Gauge

KEY_TO_CLICK_S: Final = 0.12
"""The click of a sprint comes this long after the key."""
WINDOW_SPARE_S: Final = 0.2
"""A skill that waits for a blow is pressed this much later than it could be, because the time of
the blow is a guess."""
LASTS_SPARE_S: Final = 0.5
"""The same for one that lasts for a while."""
WORKS_S: Final = 0.2
"""From the key until it works, the way to the server included: later is too late for this blow."""

ARMOUR_KEYS: Final = {
    FightKey.SKILL_R: Skill.R,
    FightKey.SKILL_D: Skill.D,
    FightKey.SKILL_F: Skill.F,
}


@dataclass(frozen=True, slots=True)
class Guard:
    """A skill that takes the next blow."""

    key: FightKey
    early_s: float
    """The blow may come this long after the key."""
    immune: bool
    """Nothing hurts at all."""
    skill: GearSkill


class Armour:
    """The skills of the loadout that are used. Without a loadout, none."""

    def __init__(self, loadout: Loadout | None, strength: float) -> None:
        """`strength`: how much more energy than its base value a skill takes."""
        self._strength = strength
        self._guards: list[Guard] = []
        self._sprint: tuple[FightKey, float] | None = None
        for key in ARMOUR_KEYS:
            skill = None if loadout is None else loadout.on(key)
            if skill is None or Aim.SELF not in skill.aims or not skill.in_combat:
                continue
            if skill.cast_s or skill.channel_s:
                continue  # its cast bar would count as something in the way, and nobody strikes
            immune = Use.IMMUNITY in skill.uses
            if skill.window_s is not None:
                early_s = skill.window_s - WINDOW_SPARE_S
            else:
                early_s = (skill.duration_s or 0) - LASTS_SPARE_S
            if (immune or Use.SHIELD in skill.uses) and early_s > 0:
                self._guards.append(Guard(key, early_s, immune, skill))
            faster = [a.base for a in skill.amounts if a.what == "move_speed"]
            if Use.MOBILITY in skill.uses and faster and self._sprint is None:
                self._sprint = key, 1 + faster[0]
        self._guards.sort(key=lambda guard: not guard.immune)

    @property
    def useful(self) -> bool:
        """Whether any skill of the loadout is used."""
        return bool(self._guards) or self._sprint is not None

    def sprint(self, bar: SkillBarLook | None) -> tuple[FightKey, float] | None:
        """The key that makes the character faster and by how much, if it can be used."""
        if self._sprint is None or not _ready(bar, self._sprint[0]):
            return None
        return self._sprint

    def too_early(self, bar: SkillBarLook | None, hit_in_s: float) -> bool:
        """Whether waiting for the moment of a skill that makes immune is worth it, its energy
        aside."""
        return any(g.immune and hit_in_s > g.early_s and _ready(bar, g.key) for g in self._guards)

    def shield(
        self, bar: SkillBarLook | None, energy: Gauge | None, hit_in_s: float
    ) -> FightKey | None:
        """The key that takes the blow coming in `hit_in_s`, or None: none is ready, or it is too
        early to press one."""
        for guard in self._guards:
            if (
                hit_in_s <= guard.early_s
                and _ready(bar, guard.key)
                and self._affordable(guard.skill, energy)
            ):
                return guard.key
        return None

    def _affordable(self, skill: GearSkill, energy: Gauge | None) -> bool:
        if not skill.energy and not skill.energy_share:
            return True
        if energy is None or energy.current is None or energy.maximum is None:
            return False
        if skill.energy_share is not None:
            return energy.current >= skill.energy_share * energy.maximum
        return energy.current >= (skill.energy or 0) * self._strength


def _ready(bar: SkillBarLook | None, key: FightKey) -> bool:
    return bar is not None and bar.of(ARMOUR_KEYS[key]).state is SkillState.READY
