"""The condition of each piece of equipment (Issues #246 and #253).

Above the skill bar the game draws a figure in armour and beside it a bag and a saddle. A piece is
red when it is broken and yellow when it is worn. The figure is drawn as soon as one of its six
pieces is worn or broken, the others pale and see-through then; the bag and the saddle are each
drawn only when they are worn or broken themselves. Broken pieces give no skills: without a weapon
Q, W and E show the grey sword that they show on a mount.

A piece is told by its colour and by its shading together: red or yellow ground has the colour, not
the shading. How many frames the thresholds rest on is in `docs/modules/gear-condition.md`.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.state.feature import ClientRect
from agl_io.capture import Frame

EQUIPMENT_RECT: Final = ClientRect(910, 880, 106, 90)
"""The figure, the bag and the saddle."""


class Piece(StrEnum):
    """The slots that the picture shows, by the names of Issue #249."""

    MAIN_HAND = "main_hand"
    HEAD = "head"
    CHEST = "chest"
    OFF_HAND = "off_hand"
    SHOES = "shoes"
    CAPE = "cape"
    BAG = "bag"
    MOUNT = "mount"


class Condition(StrEnum):
    SOUND = "sound"
    WORN = "worn"
    BROKEN = "broken"
    UNKNOWN = "unknown"


FIGURE: Final = (
    Piece.MAIN_HAND,
    Piece.HEAD,
    Piece.CHEST,
    Piece.OFF_HAND,
    Piece.SHOES,
    Piece.CAPE,
)
"""The pieces that are drawn together or not at all."""

_PLACES: Final[Mapping[Piece, tuple[ClientRect, ...]]] = {
    Piece.MAIN_HAND: (ClientRect(5, 11, 9, 37), ClientRect(9, 48, 4, 10)),
    Piece.HEAD: (ClientRect(26, 5, 13, 15),),
    Piece.CHEST: (ClientRect(25, 26, 16, 25),),
    Piece.OFF_HAND: (ClientRect(50, 29, 15, 21), ClientRect(54, 50, 11, 7)),
    Piece.SHOES: (ClientRect(21, 66, 11, 17), ClientRect(34, 66, 12, 17)),
    Piece.CAPE: (ClientRect(16, 31, 4, 13), ClientRect(14, 50, 5, 16), ClientRect(46, 57, 8, 9)),
    Piece.BAG: (ClientRect(73, 20, 32, 26),),
    Piece.MOUNT: (ClientRect(70, 50, 35, 38),),
}
"""Where each piece is, inside `EQUIPMENT_RECT`; what two pieces might share is left out."""


@dataclass(frozen=True, slots=True)
class _Least:
    """What a piece must reach to count as coloured."""

    likeness: float
    share: float


_COLOURED: Final = _Least(likeness=0.75, share=0.8)
_WORN_BAG: Final = _Least(likeness=0.5, share=0.4)
"""The ground shows through the yellow bag a little, so it is less like the picture."""
PALE: Final = 0.5
"""The least likeness of a see-through piece while the figure is drawn."""


def look_at_equipment(frame: Frame) -> Mapping[Piece, Condition]:
    """Every piece. `frame` is of the calibrated size.

    With nothing drawn all are unknown: that is how sound equipment looks, and a picture without
    the interface too."""
    part = np.ascontiguousarray(EQUIPMENT_RECT.cut(frame)[..., :3])
    grey = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
    red, yellow = _red(part), _yellow(part)
    likeness: dict[Piece, float] = {}
    seen: dict[Piece, Condition] = {}
    for piece, (mask, shading) in _reference().items():
        likeness[piece] = like = _likeness(grey[mask], shading)
        worn = _WORN_BAG if piece is Piece.BAG else _COLOURED
        if like >= _COLOURED.likeness and float(red[mask].mean()) >= _COLOURED.share:
            seen[piece] = Condition.BROKEN
        elif like >= worn.likeness and float(yellow[mask].mean()) >= worn.share:
            seen[piece] = Condition.WORN
    if not seen:
        return dict.fromkeys(Piece, Condition.UNKNOWN)
    figure = any(piece in seen for piece in FIGURE)
    for piece in Piece:
        if piece not in seen:
            hidden = figure and piece in FIGURE and likeness[piece] < PALE
            seen[piece] = Condition.UNKNOWN if hidden else Condition.SOUND
    return seen


def _red(part: NDArray[np.uint8]) -> NDArray[np.bool_]:
    hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
    hue, saturation = hsv[..., 0], hsv[..., 1]
    return np.asarray(((hue <= 8) | (hue >= 176)) & (saturation >= 150), dtype=np.bool_)


def _yellow(part: NDArray[np.uint8]) -> NDArray[np.bool_]:
    hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
    hue, saturation = hsv[..., 0], hsv[..., 1]
    return np.asarray((hue >= 17) & (hue <= 22) & (saturation >= 205), dtype=np.bool_)


def _likeness(one: NDArray[Any], other: NDArray[Any]) -> float:
    """Normalised correlation, -1 to 1; 0 when one of them is a plain colour."""
    a = one.astype(np.float64) - one.mean()
    b = other.astype(np.float64) - other.mean()
    spread = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / spread if spread > 0 else 0.0


@cache
def _reference() -> Mapping[Piece, tuple[NDArray[np.bool_], NDArray[np.uint8]]]:
    """Which pixels of `EQUIPMENT_RECT` are the piece's, and their grey values. The picture is cut
    from frame 1158 of the workbench run `20270101-163737-e4af`, where everything is broken."""
    file = Path(__file__).with_name("broken_equipment.png")
    picture = cv2.imread(str(file))
    if picture is None:
        raise FileNotFoundError(f"a reference picture is missing: {file}")
    colour = np.asarray(picture, dtype=np.uint8)
    grey = np.asarray(cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    red = _red(colour)
    pieces: dict[Piece, tuple[NDArray[np.bool_], NDArray[np.uint8]]] = {}
    for piece, places in _PLACES.items():
        mask = np.zeros(red.shape, dtype=np.bool_)
        for place in places:
            mask[place.y : place.y + place.height, place.x : place.x + place.width] = True
        mask &= red
        pieces[piece] = (mask, grey[mask])
    return pieces
