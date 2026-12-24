"""The screen-state tree: the agent's public perception interface (ADR 0012, Issue #44).

The workbench imports this package (besides the rule agent `agl_agent.policy` it hosts and the
node detector it loads, #89) from `agl_agent` to run the tree on its
own frames (ADR 0002, decision 3, revised 2026-12-18).
"""

from agl_agent.state.feature import ClientRect, Feature
from agl_agent.state.saved import classify_frame, load_frame
from agl_agent.state.scene import Scene
from agl_agent.state.screen import (
    CALIBRATED_SIZE,
    CHANNELING,
    CHARACTER_SELECT,
    CLIENT_LAYER,
    COMBAT_LAYER,
    ENGAGED,
    FIGHTING,
    GAME_LAYER,
    GATHERING,
    IN_GAME,
    LOADING,
    LOGIN,
    OCCLUDED,
    OPERABLE,
    SELECTED,
)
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
    has_picture,
)

__all__ = [
    "CALIBRATED_SIZE",
    "CHANNELING",
    "CHARACTER_SELECT",
    "CLIENT_LAYER",
    "COMBAT_LAYER",
    "ENGAGED",
    "FIGHTING",
    "GAME_LAYER",
    "GAME_TREE",
    "GATHERING",
    "IN_GAME",
    "LOADING",
    "LOGIN",
    "MINIMIZED",
    "NO_WINDOW",
    "OCCLUDED",
    "OPERABLE",
    "SELECTED",
    "VISIBLE",
    "WINDOW_LAYER",
    "Classification",
    "ClientRect",
    "ConfidenceRule",
    "Element",
    "Feature",
    "Layer",
    "Measurement",
    "Scene",
    "State",
    "StateTree",
    "classify_frame",
    "has_picture",
    "load_frame",
]
