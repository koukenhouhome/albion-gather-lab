"""Where the selected target is in the picture, by the small health bar above it (Issue #231).

In a fight a bar of a fixed size floats above each creature that takes part: 92 px wide and five or
six rows high (it may lie between two), a dark frame around a red filling that shrinks to the
left. The selected one has a pale line around it. The player's own name plate and the gathering bar
have dark frames of about that size too, but nothing red in them.

A bar whose filling is nearly gone is not reported: nothing has to be aimed at a dying creature.
"""

from dataclasses import dataclass, replace
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_contracts import ClientPoint

TOP: Final = 90
BOTTOM: Final = 960
"""Rows of the picture that are searched: not the plates at the top, nor the skill bar."""
FRAME_PX: Final = 90
"""The frame's width, a little less than drawn."""
GAPS: Final = 3
"""So many pixels of a frame's row may be something else."""
HEIGHTS: Final = (5, 6)
DARK: Final = 100
"""No channel of the frame is brighter."""
OUTSIDE_DARK: Final = 0.35
"""Share of dark pixels right above and below: more, and it is a dark thing, not a frame."""
LEAST_FILLED: Final = 0.1
PALE: Final = 0.6
"""Share of pale pixels right above and below that makes the line of the selected one."""
BELOW_PX: Final = 95
"""From the bar down to the feet: 60 for a puma, 100 for a moa, 120 for a man."""


@dataclass(frozen=True, slots=True)
class HealthBar:
    x: int
    y: int
    """The frame's top left corner (client pixels)."""
    filled: float
    selected: bool

    @property
    def feet(self) -> ClientPoint:
        """About where the creature stands."""
        return ClientPoint(x=self.x + FRAME_PX // 2, y=self.y + BELOW_PX)


def health_bars(
    pixels: NDArray[np.uint8], left: int = 0, right: int | None = None
) -> tuple[HealthBar, ...]:
    """The bars in the picture (BGRA or BGR pixels); only between these columns, if given."""
    area = np.ascontiguousarray(pixels[TOP:BOTTOM, left:right, :3])
    dark = cv2.inRange(area, (0, 0, 0), (DARK, DARK, DARK))
    # How many of the 90 pixels to the right are dark; only rows that nearly all are matter.
    counts = cv2.boxFilter(
        dark // 255,
        cv2.CV_16S,
        (FRAME_PX, 1),
        anchor=(0, 0),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    lines = counts >= FRAME_PX - GAPS
    clear = counts <= FRAME_PX * OUTSIDE_DARK
    found: list[HealthBar] = []
    for height in HEIGHTS:
        rows = lines.shape[0] - height - 1  # the row above, the frame, the row below
        frames = (
            clear[:rows]
            & lines[1 : rows + 1]
            & lines[height : rows + height]
            & clear[height + 1 : rows + height + 1]
        )
        for y, x in zip(*np.nonzero(frames), strict=True):
            top, column = int(y) + 1, int(x)
            if any(abs(bar.x - column) < 20 and abs(bar.y - TOP - top) < 8 for bar in found):
                continue
            bar = _bar(area, column, top, height)
            if bar.filled >= LEAST_FILLED and not any(_same(bar, other) for other in found):
                found.append(bar)
    return tuple(replace(bar, x=bar.x + left) for bar in found) if left else tuple(found)


def selected_bar(pixels: NDArray[np.uint8]) -> HealthBar | None:
    """The selected target's bar; None when it is not seen or cannot be told from others."""
    bars = [bar for bar in health_bars(pixels) if bar.selected]
    return bars[0] if len(bars) == 1 else None


def _same(bar: HealthBar, other: HealthBar) -> bool:
    """Whether both are one bar: a dark body beside it can pass for more of its frame."""
    return (
        abs(bar.y - other.y) <= 1
        and abs(bar.x - other.x) < FRAME_PX
        and bar.selected == other.selected
    )


def _bar(area: NDArray[np.uint8], left: int, top: int, height: int) -> HealthBar:
    span = slice(left + 1, left + FRAME_PX)
    inside = area[top + height // 2, span].astype(np.int16)
    red = (inside[:, 2] >= 140) & (inside[:, 1] <= 95) & (inside[:, 0] <= 80)
    pale = [
        ((line[:, 2] >= 200) & (line[:, 1] >= 170) & (line[:, 0] >= 110)).mean()
        for line in (area[top - 1, span], area[top + height, span])
    ]
    return HealthBar(left, top + TOP, float(red.mean()), bool(min(pale) >= PALE))
