"""How much places on screen look like ground the character can stand on (Issue #113).

The machine (`agl_agent.policy.machine`) stays plain logic: it says which places it may click next
and which places to compare them with (`GroundQuery`), the loop measures them on the frame here,
and the numbers go into the step with its `Sight`.

Measure: the colour of an 80x80 px patch as a histogram of the two colour channels of CIELAB (a
and b, without lightness), compared by 1 - Bhattacharyya distance: 1 for the same colours, 0 for
none in common. Comparing with ground seen in the same frame, not with fixed colours, is what lets
it work by day and by night.

Limits (docs/trials/2026-12-25-ground-likeness.md): ground in a cast shadow looks unlike the same
ground in the sun, and an obstacle of the ground's colour (a dry bush) looks like ground. It only
puts places in order; nothing is ruled out by it.
"""

import math
from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_contracts import ClientPoint

PATCH_PX: Final = 80
BINS: Final = 32
"""Per colour channel: 8 of the 256 levels a bin."""


@dataclass(frozen=True, slots=True)
class GroundQuery:
    """Places to judge, and the places taken to be ground, all in client pixels."""

    places: tuple[ClientPoint, ...]
    ground: tuple[ClientPoint, ...]


def likeness(pixels: NDArray[np.uint8], query: GroundQuery) -> dict[ClientPoint, float]:
    """How much each place looks like the ground places (BGRA or BGR pixels), 0 to 1.

    The median over the ground places, so that one of them lying on something else does not
    count. A place whose patch is not wholly in the picture is left out.
    """
    ground = [h for h in (_colours(pixels, at) for at in query.ground) if h is not None]
    if not ground:
        return {}
    result: dict[ClientPoint, float] = {}
    for place in query.places:
        colours = _colours(pixels, place)
        if colours is not None:
            alike = [
                1.0 - cv2.compareHist(colours, other, cv2.HISTCMP_BHATTACHARYYA) for other in ground
            ]
            result[place] = float(np.median(alike))
    return result


def _colours(pixels: NDArray[np.uint8], at: ClientPoint) -> NDArray[np.float32] | None:
    height, width = pixels.shape[:2]
    x, y = at.x - PATCH_PX // 2, at.y - PATCH_PX // 2
    if x < 0 or y < 0 or x + PATCH_PX > width or y + PATCH_PX > height:
        return None
    patch = np.ascontiguousarray(pixels[y : y + PATCH_PX, x : x + PATCH_PX, :3])
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    histogram = cv2.calcHist([lab], [1, 2], None, [BINS, BINS], [0, 256, 0, 256])
    return np.asarray(histogram, dtype=np.float32)


def around(at: tuple[float, float], towards: float, distance: float) -> ClientPoint:
    """The client pixel `distance` away from `at` in the direction `towards` (radians, clockwise
    on screen from the right)."""
    x, y = at
    return ClientPoint(
        x=round(x + distance * math.cos(towards)), y=round(y + distance * math.sin(towards))
    )
