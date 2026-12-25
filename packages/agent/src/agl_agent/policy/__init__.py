"""The rule agent (Issue #89): the agent's public decision interface for the workbench.

`machine` holds the rules as an explicit state machine, plain logic over snapshots, node
observations and picture shifts; `loop` runs it on an `AgentIO` the workbench provides (ADR 0013);
`motion` turns picture shifts into the character's world position; `ground` tells how much a place
looks like ground; `blacklist` remembers the nodes given up on. The workbench imports this package
and `agl_agent.state`, nothing else of the agent apart from the node detector it loads (ADR 0012
decision 9, revised for #89).
"""

from agl_agent.policy.blacklist import Blacklist
from agl_agent.policy.ground import GroundQuery, likeness
from agl_agent.policy.loop import TICK_S, AgentIO, GatherAgent, Look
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
from agl_agent.policy.motion import Odometer, PanEstimator, Shift, WorldPoint

__all__ = [
    "TICK_S",
    "AgentIO",
    "Blacklist",
    "Click",
    "GatherAgent",
    "GatherMachine",
    "GatherParams",
    "GroundQuery",
    "Look",
    "Mode",
    "Note",
    "Odometer",
    "PanEstimator",
    "Rule",
    "Shift",
    "Side",
    "Sight",
    "Step",
    "WorldPoint",
    "likeness",
]
