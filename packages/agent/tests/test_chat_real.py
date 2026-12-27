"""The chat's input line on the recording of it (Issue #210): `recordings/i142/s27-04`, the chat
pinned, by day. What each picture shows was read off by eye. Skipped without the data (CI)."""

import os
from pathlib import Path

import pytest

from agl_agent.state import load_frame
from agl_agent.state.chat import ChatLine, chat_line

CLOSED = (1, 97, 100, 120)
OPEN = (2, 5, 20, 37, 39, 41, 60, 171, 215)
"""Empty with the caret on and off, letters not settled, and a text left there."""


@pytest.mark.parametrize(
    ("number", "expected"),
    [*((n, ChatLine.CLOSED) for n in CLOSED), *((n, ChatLine.OPEN) for n in OPEN)],
)
def test_the_recorded_chat_line(number: int, expected: ChatLine) -> None:
    root = os.environ.get("AGL_DATA_ROOT")
    file = Path(root or "") / f"recordings/i142/s27-04/s27-04-{number:05d}.png"
    if not root or not file.is_file():
        pytest.skip("recordings/i142/s27-04 is not in AGL_DATA_ROOT")
    assert chat_line(load_frame(file, number)) is expected
