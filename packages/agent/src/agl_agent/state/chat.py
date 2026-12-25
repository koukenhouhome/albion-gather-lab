"""Is the chat's input line closed, so that a letter is a skill and not a text (Issue #140)?

**Not known yet, so the answer is always `UNKNOWN`, and nothing may be pressed on it.** Chat texts
go to other players, so a key press needs proof that the line is closed; a doubt counts as open.

What the recordings show (docs/game/ui.md): with the chat pinned, the line reads "在这里输入文字"
right of the channel button. That is no proof. No recording of a line somebody is typing in has been
found, and input fields commonly keep such a hint until the first letter, so a line that has the
focus and is still empty may well look the same. #142 records the open line; the reference picture
and the threshold belong here once it is there.
"""

from collections.abc import Callable
from enum import StrEnum

from agl_io.capture import Frame


class ChatLine(StrEnum):
    CLOSED = "closed"
    """Seen to be closed: the only answer that allows a key press."""
    OPEN = "open"
    UNKNOWN = "unknown"


type ChatCheck = Callable[[Frame], ChatLine]


def chat_line(_frame: Frame) -> ChatLine:
    """What the chat's input line is doing on `_frame`."""
    return ChatLine.UNKNOWN
