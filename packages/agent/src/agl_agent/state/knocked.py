"""Has a creature knocked the character down (Issue #212)?

The game then says "将在 N 秒后自动站起来" in the upper middle of the picture; the character lies
there, cannot act, and gets up by itself (docs/game/combat.md). The state tree reads that picture as
`operable`. Looked for is the end of that line, "后自动站起来". It says nothing about who did it.
A death that needs a click to come back is expected to have no such line; none was ever recorded.
In the two falls recorded (`recordings/i199/s45-01` files 1704 to 1775, `i60/s11-01` files 2398 to
2467, another map) the likeness was 1.00; in one picture each of 146 recordings 0.26 at most.

After it a cast bar "正在站起来" runs for about 3 s, which the tree reads as a cast.
"""

from typing import Final

import cv2
import numpy as np

from agl_agent.state.chat import reference
from agl_agent.state.feature import ClientRect
from agl_agent.state.screen import CALIBRATED_SIZE
from agl_io.capture import Frame

SEARCH_RECT: Final = ClientRect(926, 226, 164, 25)
"""The line is centred, so its end moves with the width of the number before it."""
MIN_LIKENESS: Final = 0.8


def knocked_down(frame: Frame) -> bool:
    """Whether `frame` shows the character lying on the ground."""
    if (frame.meta.width, frame.meta.height) != CALIBRATED_SIZE:
        return False
    return likeness(frame) >= MIN_LIKENESS


def likeness(frame: Frame) -> float:
    """The best normalised correlation (-1 to 1) of the words within `SEARCH_RECT`, in grey."""
    part = np.ascontiguousarray(SEARCH_RECT.cut(frame)[..., :3])
    grey = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
    found = cv2.matchTemplate(grey, reference("knocked_down.png"), cv2.TM_CCOEFF_NORMED)
    return cv2.minMaxLoc(found)[1]
