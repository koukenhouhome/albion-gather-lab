"""The chat's input line on the recordings of it (Issue #210): `i142/s27-04` with the chat pinned,
`i210/s53-01` and `s53-02` without. What each picture shows was read off by eye. Skipped without the
data (CI)."""

import os
from pathlib import Path

import pytest

from agl_agent.state import load_frame
from agl_agent.state.chat import ChatLine, chat_line

CLOSED = {
    "i142/s27-04": (1, 97, 100, 120),
    "i210/s53-01": (1, 15, 117, 185, 290),  # folded, and unfolded just after esc
    "i210/s53-02": (1, 21, 29, 46, 63, 65),  # also with the list of channels open, and fading
}
OPEN = {
    "i142/s27-04": (2, 5, 20, 37, 39, 41, 60, 171, 215),
    "i210/s53-01": (16, 25, 61, 85, 116, 186, 241, 277, 289),
    "i210/s53-02": (34, 37, 45),
}
"""Empty with the caret on and off, letters not settled, and a text left there."""


@pytest.mark.parametrize(
    ("segment", "number", "expected"),
    [
        (segment, number, expected)
        for pictures, expected in ((CLOSED, ChatLine.CLOSED), (OPEN, ChatLine.OPEN))
        for segment, numbers in pictures.items()
        for number in numbers
    ],
)
def test_the_recorded_chat_line(segment: str, number: int, expected: ChatLine) -> None:
    root = os.environ.get("AGL_DATA_ROOT")
    name = f"{segment.split('/')[1]}-{number:05d}.png"
    file = Path(root or "") / "recordings" / segment / name
    if not root or not file.is_file():
        pytest.skip(f"recordings/{segment} is not in AGL_DATA_ROOT")
    assert chat_line(load_frame(file, number)) is expected
