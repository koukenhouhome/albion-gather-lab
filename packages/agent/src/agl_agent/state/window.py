"""The game's state tree, starting with the window layer (ADR 0012, decisions 1 and 8).

The window layer answers "is the game client there, and can it be seen?" from the process and
window probe alone, with no picture: the launcher and the desktop cannot be captured (the workbench
only knows `Albion-Online.exe`), so these states are judged by probing and covered by unit tests.
The layers below `visible` (client, game) judge the picture: `agl_agent.state.screen`.
"""

from typing import Final

from pydantic import JsonValue

from agl_agent.state.scene import Scene
from agl_agent.state.screen import client_layer
from agl_agent.state.tree import Element, Layer, Measurement, State, StateTree

WINDOW_LAYER: Final = "window"
NO_WINDOW: Final = "no_window"
"""No game client window: the launcher may be open, or nothing at all."""
MINIMIZED: Final = "minimized"
VISIBLE: Final = "visible"

_PROBE: Final = "window_probe"
_PROBE_VERSION: Final = "1"


def _no_window(scene: Scene) -> Measurement:
    window = scene.probe.window
    return Measurement(
        value={"running": scene.probe.running, "window": window is not None},
        confidence=1.0,
        passed=window is None,
    )


def _minimized(scene: Scene) -> Measurement:
    window = scene.probe.window
    minimized = window is not None and window.minimized
    return Measurement(value={"minimized": minimized}, confidence=1.0, passed=minimized)


def _shown(scene: Scene) -> Measurement:
    window = scene.probe.window
    geometry = None if window is None else window.geometry
    shown = window is not None and not window.minimized and geometry is not None
    size: JsonValue = None if geometry is None else [geometry.width, geometry.height]
    return Measurement(
        value={
            "shown": shown,
            "client_size": size,
            "foreground": bool(window and window.foreground),
        },
        confidence=1.0,
        passed=shown,
    )


WINDOW: Final = Layer[Scene](
    name=WINDOW_LAYER,
    states=(
        State(
            name=NO_WINDOW,
            elements=(
                Element(
                    name="game_window_absent",
                    detector=_PROBE,
                    version=_PROBE_VERSION,
                    measure=_no_window,
                    uses_frame=False,
                ),
            ),
        ),
        State(
            name=MINIMIZED,
            elements=(
                Element(
                    name="game_window_minimized",
                    detector=_PROBE,
                    version=_PROBE_VERSION,
                    measure=_minimized,
                    uses_frame=False,
                ),
            ),
        ),
        State(
            name=VISIBLE,
            elements=(
                Element(
                    name="game_window_shown",
                    detector=_PROBE,
                    version=_PROBE_VERSION,
                    measure=_shown,
                    uses_frame=False,
                ),
            ),
            below=client_layer(),
        ),
    ),
)

GAME_TREE: Final = StateTree[Scene](version=14, root=WINDOW)
"""Version history: 1 (Issue #44) the window layer only; 2 (Issue #45) the client and game
layers below `visible` (`agl_agent.state.screen`); 3 (Issue #45 review) a target frame wins
over gathering and panels, the inventory is seen by a margin items never cover; 4 (Issue #60) the
zone map by its compass letters; 5 (Issue #60) the character banner's threshold raised to 0.9;
6 (Issue #60) the zone map by its fixed button column instead; 7 (Issue #60) the target plate is
read only while the player's name plate is up; 8 (Issue #69) `channeling`, told from `gathering`
by the cast bar's icon; 9 (Issue #126) the target plate is read only where its lower edge is; 10
(Issue #134) the glow round the portrait also means `engaged`, and the combat layer below it tells
`selected` from `fighting`; 11 (Issue #169) the Esc menu by its arrow or its text, not
its dark grey; 12 (Issue #220) the login and character banners only by red without blue; 13 (Issue
#70) the world map by its globe and the inventory by its title; 14 (Issue #253) a panel on the left
occludes, and its parchment is not the name plate."""


def has_picture(path_states: tuple[str, ...]) -> bool:
    """Whether a snapshot with these states may carry a frame: only a visible window has one."""
    return bool(path_states) and path_states[0] == VISIBLE
