"""Is the player in a fight, how much health is left, when did a hit land, and is Q ready (Issues
#134, #135, #139).

Part of the agent's public perception interface `agl_agent.state`. The state tree judges one whole
frame at a time; this looks at the top left corner and the skill bar only, which is quick enough for
20 times a second, and remembers earlier looks. Records: `agl_contracts.combat`.
"""

from agl_agent.state.combat.avatar import (
    AvatarKeeper,
    BaselineChange,
    KeptBaseline,
    same_portrait,
)
from agl_agent.state.combat.sight import (
    PORTRAIT_RECT,
    TARGET_PORTRAIT_RECT,
    HudSight,
    look_at_hud,
    portrait_only,
)
from agl_agent.state.combat.skill_bar import (
    CAST_BAR,
    Skill,
    SkillBar,
    SkillBarLook,
    SkillLook,
    SkillState,
    mounted,
)
from agl_agent.state.combat.tracker import CombatLook, CombatTracker, TrackerParams
from agl_agent.state.combat.watcher import CombatWatcher, Watched

__all__ = [
    "CAST_BAR",
    "PORTRAIT_RECT",
    "TARGET_PORTRAIT_RECT",
    "AvatarKeeper",
    "BaselineChange",
    "CombatLook",
    "CombatTracker",
    "CombatWatcher",
    "HudSight",
    "KeptBaseline",
    "Skill",
    "SkillBar",
    "SkillBarLook",
    "SkillLook",
    "SkillState",
    "TrackerParams",
    "Watched",
    "look_at_hud",
    "mounted",
    "portrait_only",
    "same_portrait",
]
