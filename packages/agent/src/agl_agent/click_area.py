"""Where on the client area the agent may click.

Shared by the rules (`agl_agent.policy`) and the way round obstacles (`agl_agent.terrain`), which
must not import each other (Issue #183).
"""

from typing import Final

CLICK_AREA: Final = (40, 90, 1880, 900)
"""(x1, y1, x2, y2) in client pixels where the agent may click the ground or a node: clear of the
top name plates and buffs, and of the skill bar at the bottom."""
MINIMAP: Final = (1620, 760, 1920, 1080)
"""The minimap and the line under it (docs/game/world.md): never clicked."""


def clickable(x: float, y: float) -> bool:
    """Whether a client pixel lies where the agent may click."""
    x1, y1, x2, y2 = CLICK_AREA
    if not (x1 <= x <= x2 and y1 <= y <= y2):
        return False
    mx1, my1, mx2, my2 = MINIMAP
    return not (mx1 <= x <= mx2 and my1 <= y <= my2)
