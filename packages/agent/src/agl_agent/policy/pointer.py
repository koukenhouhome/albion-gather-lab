"""What lies under the mouse pointer, told by the pointer's picture (Issue #201).

The game shows an arrow over ground, a pickaxe over an ore or a carcass and a sword over what can be
attacked. A click on ground that turns out to be an animal starts a fight, so before one the pointer
is moved there and looked at. The pictures are compared, not the pointer's handle: that is a new one
each time the game starts. What looks like none of them is `UNKNOWN`, and nobody clicks there.
"""

from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

REFERENCE_PX: Final = 32
"""The reference pictures' width and height; the pointers fill them from the top left corner."""
MAX_DIFFERENCE: Final = 4.0
"""The mean difference per channel up to which two pictures are the same pointer. Windows draws the
same one alike to the last bit; the three differ from each other by 34 to 43."""


class Under(StrEnum):
    """What the pointer says it is over."""

    GROUND = "ground"
    RESOURCE = "resource"
    """An ore, live or used up, or a carcass."""
    ENEMY = "enemy"
    """Something a click attacks."""
    UNKNOWN = "unknown"


_PICTURES: Final = {
    Under.GROUND: "arrow.png",
    Under.RESOURCE: "pickaxe.png",
    Under.ENEMY: "sword.png",
}


@cache
def references() -> dict[Under, NDArray[np.int16]]:
    folder = Path(__file__).parent / "pointers"
    found: dict[Under, NDArray[np.int16]] = {}
    for under, name in _PICTURES.items():
        picture = cv2.imread(str(folder / name), cv2.IMREAD_COLOR)
        if picture is None:
            raise FileNotFoundError(folder / name)
        found[under] = picture.astype(np.int16)
    return found


def pointer_over(under: Under) -> NDArray[np.uint8]:
    """The pointer's picture over ground, a resource or an enemy, as it is read: for tests."""
    picture = np.zeros((2 * REFERENCE_PX, 2 * REFERENCE_PX, 3), np.uint8)
    picture[:REFERENCE_PX, :REFERENCE_PX] = references()[under].astype(np.uint8)
    return picture


def what_is_under(picture: NDArray[np.uint8] | None) -> Under:
    """What the pointer with this picture is over; None (no pointer to be seen) is unknown."""
    if picture is None or picture.shape[0] < REFERENCE_PX or picture.shape[1] < REFERENCE_PX:
        return Under.UNKNOWN
    if picture[REFERENCE_PX:].any() or picture[:, REFERENCE_PX:].any():
        return Under.UNKNOWN  # larger than any of them
    here = picture[:REFERENCE_PX, :REFERENCE_PX].astype(np.int16)
    away = {under: float(np.abs(here - r).mean()) for under, r in references().items()}
    nearest = min(away, key=lambda under: away[under])
    return nearest if away[nearest] <= MAX_DIFFERENCE else Under.UNKNOWN
