"""What the game's state tree looks at in one go (ADR 0012, decision 1)."""

from dataclasses import dataclass

from agl_io.capture import Frame
from agl_io.window import GameProbe


@dataclass(frozen=True, slots=True)
class Scene:
    """Everything the game's tree looks at in one go: the window probe and the newest frame."""

    probe: GameProbe
    frame: Frame | None
    """None when capture has no picture, e.g. while the window is minimized."""
