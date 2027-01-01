"""Is the equipment broken (Issue #246)?

Above the skill bar the game draws a figure in armour, each piece in the colour of its state: pale
and see-through while it is sound, yellow when it is worn, red when it is broken. Broken pieces give
no skills: Q, W and E then show the grey sword that they show on a mount.

Looked for is the whole figure in red, by its shape and its colour: red ground alone has the colour,
a pale figure the shape. On the three frames with everything broken (workbench run
`20270101-163737-e4af`, `broken_equipment.png` is cut from frame 1158) the likeness was 0.99 and
more; on 504 frames of recordings and runs with sound or worn equipment 0.63 at most. One broken
piece among sound ones was never seen, and is not told.
"""

from functools import cache
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.state.feature import ClientRect
from agl_io.capture import Frame

FIGURE_RECT: Final = ClientRect(912, 882, 64, 84)
LIKE: Final = 0.8
RED: Final = 0.8
"""The least share of the figure that is red: 1.00 when all of it is broken."""


def equipment_broken(frame: Frame) -> bool:
    """`frame` is of the calibrated size."""
    part = np.ascontiguousarray(FIGURE_RECT.cut(frame)[..., :3])
    grey = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
    reference, figure = _reference()
    likeness = cv2.minMaxLoc(cv2.matchTemplate(grey, reference, cv2.TM_CCOEFF_NORMED))[1]
    return likeness >= LIKE and float(_red(part)[figure].mean()) >= RED


def _red(part: NDArray[np.uint8]) -> NDArray[np.bool_]:
    hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
    hue, saturation = hsv[..., 0], hsv[..., 1]
    return np.asarray(((hue <= 8) | (hue >= 176)) & (saturation >= 150), dtype=np.bool_)


@cache
def _reference() -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
    """The figure in grey, and which of its pixels are the figure's."""
    file = Path(__file__).with_name("broken_equipment.png")
    picture = cv2.imread(str(file))
    if picture is None:
        raise FileNotFoundError(f"a reference picture is missing: {file}")
    colour = np.asarray(picture, dtype=np.uint8)
    grey = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
    return np.asarray(grey, dtype=np.uint8), _red(colour)
