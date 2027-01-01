"""The rule agent (Issue #89): the agent's public decision interface for the workbench.

`machine` holds the rules as an explicit state machine, plain logic over snapshots, node
observations and picture shifts; `loop` runs it on an `AgentIO` the workbench provides (ADR 0013);
`motion` turns picture shifts into the character's world position; `ground` tells how much a place
looks like ground; `blacklist` remembers the nodes given up on. `fight` holds the rules for striking
back, which only say what they would do (Issue #139); `defence` puts them into a gathering run,
for a workbench that lets it (Issue #140). The workbench imports this package
and `agl_agent.state`, nothing else of the agent apart from the node detector it loads (ADR 0012
decision 9, revised for #89).
"""

from agl_agent.motion import Odometer, PanEstimator, Shift, WorldPoint
from agl_agent.policy.aim import aim_at, drop_on, target_stands
from agl_agent.policy.blacklist import Blacklist
from agl_agent.policy.defence import (
    Defence,
    DefenceIO,
    DefenceMode,
    DefenceParams,
    DefenceRule,
    DefendingAgent,
)
from agl_agent.policy.fight import (
    UNKNOWN_TARGET,
    Errand,
    FightMachine,
    FightMode,
    FightNote,
    FightParams,
    FightRule,
    FightSight,
    MapCheck,
    TargetCheck,
    TargetVerdict,
    nothing_confirmed,
    nowhere_allowed,
)
from agl_agent.policy.ground import GroundQuery, likeness
from agl_agent.policy.loop import TICK_S, AgentIO, Clicked, GatherAgent, Look
from agl_agent.policy.machine import (
    Click,
    GatherMachine,
    GatherParams,
    Mode,
    Note,
    Rule,
    Side,
    Sight,
    Step,
)
from agl_agent.policy.pointer import Under, what_is_under

__all__ = [
    "TICK_S",
    "UNKNOWN_TARGET",
    "AgentIO",
    "Blacklist",
    "Click",
    "Clicked",
    "Defence",
    "DefenceIO",
    "DefenceMode",
    "DefenceParams",
    "DefenceRule",
    "DefendingAgent",
    "Errand",
    "FightMachine",
    "FightMode",
    "FightNote",
    "FightParams",
    "FightRule",
    "FightSight",
    "GatherAgent",
    "GatherMachine",
    "GatherParams",
    "GroundQuery",
    "Look",
    "MapCheck",
    "Mode",
    "Note",
    "Odometer",
    "PanEstimator",
    "Rule",
    "Shift",
    "Side",
    "Sight",
    "Step",
    "TargetCheck",
    "TargetVerdict",
    "Under",
    "WorldPoint",
    "aim_at",
    "drop_on",
    "likeness",
    "nothing_confirmed",
    "nowhere_allowed",
    "target_stands",
    "what_is_under",
]
