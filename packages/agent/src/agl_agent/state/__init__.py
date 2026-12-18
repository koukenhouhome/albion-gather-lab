"""The screen-state tree: the agent's public perception interface (ADR 0012, Issue #44).

The workbench imports this package (and only this one) from `agl_agent` to run the tree on its
own frames (ADR 0002, decision 3, revised 2026-12-18).
"""

from agl_agent.state.tree import (
    Classification,
    ConfidenceRule,
    Element,
    Layer,
    Measurement,
    State,
    StateTree,
)
from agl_agent.state.window import (
    GAME_TREE,
    MINIMIZED,
    NO_WINDOW,
    VISIBLE,
    WINDOW_LAYER,
    Scene,
    has_picture,
)

__all__ = [
    "GAME_TREE",
    "MINIMIZED",
    "NO_WINDOW",
    "VISIBLE",
    "WINDOW_LAYER",
    "Classification",
    "ConfidenceRule",
    "Element",
    "Layer",
    "Measurement",
    "Scene",
    "State",
    "StateTree",
    "has_picture",
]
