"""Is the chat's input line closed, so that a letter is a skill and not a text (Issues #140, #210)?

Chat texts go to other players, so a key press needs proof that the line is closed; a doubt counts
as open. There are two proofs (docs/game/client.md):

- the hint "在这里输入文字" right of the channel button. The game takes it away with the first
  picture after the line is opened, before a letter is typed, and leaves it away while a text waits
  there, also after a click elsewhere (`recordings/i142/s27-04`, `i210/s53-01`, `s53-02`);
- the button "聊天". Unless the chat is pinned it folds into this button a few seconds after the
  line is closed; it did not while the line had the focus (14 s), and opening the line puts the
  channel button in its place (`i210/s53-01`).

The caret proves nothing: it blinks.
"""

from collections.abc import Callable
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.state.feature import ClientRect
from agl_agent.state.screen import CALIBRATED_SIZE
from agl_io.capture import Frame

HINT_RECT: Final = ClientRect(80, 1041, 98, 22)
CHANNEL_RECT: Final = ClientRect(14, 1040, 64, 21)
"""The button "说话 /s" left of the line."""
FOLDED_RECT: Final = ClientRect(28, 1043, 40, 15)
"""The word on the button "聊天", at the place of the channel's name: the buttons are alike."""
MIN_LIKENESS: Final = 0.8


class ChatLine(StrEnum):
    CLOSED = "closed"
    """Seen to be closed: the only answer that allows a key press."""
    OPEN = "open"
    """Open, or a text was left in it: the pictures of the two are alike."""
    UNKNOWN = "unknown"


type ChatCheck = Callable[[Frame], ChatLine]


def chat_line(frame: Frame) -> ChatLine:
    """What the chat's input line is doing on `frame`."""
    if (frame.meta.width, frame.meta.height) != CALIBRATED_SIZE:
        return ChatLine.UNKNOWN
    if likeness(frame, HINT_RECT, "chat_hint.png") >= MIN_LIKENESS:
        return ChatLine.CLOSED
    if likeness(frame, FOLDED_RECT, "chat_folded.png") >= MIN_LIKENESS:
        return ChatLine.CLOSED
    if likeness(frame, CHANNEL_RECT, "chat_channel.png") >= MIN_LIKENESS:
        return ChatLine.OPEN
    return ChatLine.UNKNOWN


def likeness(frame: Frame, rect: ClientRect, name: str) -> float:
    """How alike the rectangle is to the reference picture in grey (normalised correlation, -1 to
    1); compared in place, never searched for."""
    part = np.ascontiguousarray(rect.cut(frame)[..., :3])
    grey = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
    return float(cv2.matchTemplate(grey, reference(name), cv2.TM_CCOEFF_NORMED)[0, 0])


@cache
def reference(name: str) -> NDArray[np.uint8]:
    file = Path(__file__).with_name(name)
    picture = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    if picture is None:
        raise FileNotFoundError(f"a reference picture is missing: {file}")
    return np.asarray(picture, dtype=np.uint8)
