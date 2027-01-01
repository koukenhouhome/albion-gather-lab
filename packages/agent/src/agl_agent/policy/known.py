"""Which skills the fight rules know how to use (Issue #265), for whoever advises on them."""

from agl_agent.gear.loadout import Loadout
from agl_agent.gear.skills import GearSkill
from agl_agent.policy.armour import ARMOUR_KEYS, Armour
from agl_agent.policy.rotation import SKILL_KEYS, Attack, attack_of


def rules_use(skill: GearSkill) -> bool:
    """Whether the rules would ever press the key with this skill on it. Asked of the rules
    themselves, so a skill they learn to use counts at once."""
    if skill.key in SKILL_KEYS:
        return isinstance(attack_of(skill, 1.0), Attack)
    if skill.key in ARMOUR_KEYS:
        return Armour(Loadout((skill,)), 1.0).useful
    return False
