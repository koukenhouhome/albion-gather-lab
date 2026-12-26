"""How far the picture moved between two frames, and where the character is in the world.

The camera follows the character (docs/game/gathering.md): the character stays at one client
position and the ground moves under it. So when the picture pans by (dx, dy), the character
walked by (-dx, -dy). Adding those up gives the character's position relative to where the agent
started, without reading the minimap (Issue #89, decision 2).

Estimate: phase correlation (`cv2.phaseCorrelate`) of four ground patches, downscaled four times,
around but not over the character (which does not move on screen and would pull the estimate to
zero) and away from the HUD; the median of the patches that correlate well. On
`recordings/i88/s19-03` the walk after the click shows as about 145 px over 1.5 s and the
character standing at the boulder as |shift| < 0.3 px per frame (2026-12-24).

Coordinates: `WorldPoint` is in *world pixels*: client pixels at the game's fixed zoom, relative
to where the character stood when the agent started; x to the right, y down, like the client
area. Errors add up over a run; a blacklist entry lives five minutes (decision 2), so drift of a
few pixels per minute is harmless.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_contracts import ClientPoint

SCALE: Final = 4
"""Frames are shrunk by this factor before correlating: 16 times less work, and the ground's
fine texture (grass blades) aliases less."""
FRAME_SIZE: Final = (1920, 1080)
"""The client size the patches are placed for (the state tree's calibrated size)."""
PATCHES: Final = (
    (360, 130, 480, 280),
    (1080, 130, 480, 280),
    (360, 560, 480, 280),
    (1080, 560, 480, 280),
)
"""(x, y, width, height) in client pixels: four ground areas left and right of the character at
(960, 470), above and below it, clear of the name plates (top), the skill bar (bottom) and the
minimap (bottom right)."""
MIN_RESPONSE: Final = 0.2
"""A patch whose correlation peak is weaker than this is ignored (fast motion, a dark frame)."""
MIN_PATCHES: Final = 2
"""How many patches must agree for a shift to count; fewer means "unknown", not "still"."""
MAX_SHIFT_PX: Final = 200.0
"""Larger shifts are not trusted: more than the patches can see between two frames."""


@dataclass(frozen=True, slots=True)
class Shift:
    """How far the picture moved from one frame to the next, in client pixels."""

    dx: float
    dy: float

    @property
    def length(self) -> float:
        return math.hypot(self.dx, self.dy)


@dataclass(frozen=True, slots=True)
class WorldPoint:
    """A place in world pixels (module docstring): relative to where the agent started."""

    x: float
    y: float

    def distance(self, other: WorldPoint) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def __str__(self) -> str:
        return f"world ({self.x:.0f}, {self.y:.0f})"


type GreyImage = NDArray[np.float64]


class PanEstimator:
    """Compares each frame with the last one it accepted. Not thread safe."""

    def __init__(self) -> None:
        self._previous: GreyImage | None = None
        self._window: NDArray[np.float64] | None = None

    def reset(self) -> None:
        """Forget the last frame: the next one starts afresh (after a transition)."""
        self._previous = None

    def update(self, pixels: NDArray[np.uint8]) -> Shift | None:
        """The shift from the last frame to this one (BGRA or BGR pixels), or None if unknown:
        the first frame, a frame of another size, or patches that do not agree."""
        height, width = pixels.shape[:2]
        if (width, height) != FRAME_SIZE:
            self._previous = None
            return None
        grey = _shrink(pixels)
        previous, self._previous = self._previous, grey
        if previous is None:
            return None
        return self._compare(previous, grey)

    def _compare(self, previous: GreyImage, current: GreyImage) -> Shift | None:
        shifts: list[tuple[float, float]] = []
        for x, y, w, h in PATCHES:
            rows = slice(y // SCALE, (y + h) // SCALE)
            cols = slice(x // SCALE, (x + w) // SCALE)
            a, b = previous[rows, cols], current[rows, cols]
            if self._window is None:
                window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_64F)
                self._window = np.asarray(window, dtype=np.float64)
            (dx, dy), response = cv2.phaseCorrelate(a, b, self._window)
            if response >= MIN_RESPONSE:
                shifts.append((dx * SCALE, dy * SCALE))
        if len(shifts) < MIN_PATCHES:
            return None
        dx, dy = (float(v) for v in np.median(np.array(shifts), axis=0))
        shift = Shift(dx, dy)
        return shift if shift.length <= MAX_SHIFT_PX else None


def _shrink(pixels: NDArray[np.uint8]) -> GreyImage:
    code = cv2.COLOR_BGRA2GRAY if pixels.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    grey = cv2.cvtColor(pixels, code)
    height, width = grey.shape
    small = cv2.resize(grey, (width // SCALE, height // SCALE), interpolation=cv2.INTER_AREA)
    return small.astype(np.float64)


class Odometer:
    """The character's world position, from the shifts of the picture."""

    def __init__(self, player: ClientPoint) -> None:
        self._player = player
        self._position = WorldPoint(0.0, 0.0)
        self.gaps = 0
        """Frames whose shift was unknown and so not added: a measure of how far to trust it."""

    @property
    def position(self) -> WorldPoint:
        return self._position

    def add(self, shift: Shift | None) -> None:
        if shift is None:
            self.gaps += 1
            return
        self._position = WorldPoint(self._position.x - shift.dx, self._position.y - shift.dy)

    def after(self, shift: Shift | None) -> Odometer:
        """The odometer as `add` would leave it; this one stays as it is."""
        ahead = Odometer(self._player)
        ahead._position, ahead.gaps = self._position, self.gaps
        ahead.add(shift)
        return ahead

    def to_world(self, point: ClientPoint | tuple[float, float]) -> WorldPoint:
        """Where a client pixel of the current frame lies in the world."""
        x, y = (point.x, point.y) if isinstance(point, ClientPoint) else point
        return WorldPoint(
            self._position.x + x - self._player.x, self._position.y + y - self._player.y
        )

    def to_client(self, place: WorldPoint) -> tuple[float, float]:
        """Where a world place shows in the current frame, in client pixels (may be off it)."""
        return (
            place.x - self._position.x + self._player.x,
            place.y - self._position.y + self._player.y,
        )
