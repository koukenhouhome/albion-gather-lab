"""The game's state tree, starting with the window layer (ADR 0012, decisions 1 and 8).

The window layer answers "is the game client there, and can it be seen?" from the process and
window probe alone, with no picture: the launcher and the desktop cannot be captured (the workbench
only knows `Albion-Online.exe`), so these states are judged by probing and covered by unit tests.
The layers below `visible` (client, in game) judge the picture; their elements come with the field
observations of Issue #45.
"""

from dataclasses import dataclass
from typing import Final

from pydantic import JsonValue

from agl_agent.state.tree import Element, Layer, Measurement, State, StateTree
from agl_io.capture import Frame
from agl_io.window import GameProbe

WINDOW_LAYER: Final = "window"
NO_WINDOW: Final = "no_window"
"""No game client window: the launcher may be open, or nothing at all."""
MINIMIZED: Final = "minimized"
VISIBLE: Final = "visible"

_PROBE: Final = "window_probe"
_PROBE_VERSION: Final = "1"


@dataclass(frozen=True, slots=True)
class Scene:
    """Everything the game's tree looks at in one go: the window probe and the newest frame."""

    probe: GameProbe
    frame: Frame | None
    """None when capture has no picture, e.g. while the window is minimized."""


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
        ),
    ),
)

GAME_TREE: Final = StateTree[Scene](version=1, root=WINDOW)
"""Version history: 1 (Issue #44) the window layer only."""


def has_picture(path_states: tuple[str, ...]) -> bool:
    """Whether a snapshot with these states may carry a frame: only a visible window has one."""
    return bool(path_states) and path_states[0] == VISIBLE
