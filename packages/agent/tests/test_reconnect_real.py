"""Frames of three lost connections that came back (Issue #220): the picture is dimmed, and the
client layer cannot tell. The first one used to pass for the character select screen. Skipped
without the frames."""

import os
from pathlib import Path

import pytest

from agl_agent.state import VISIBLE, classify_frame, load_frame

ROOT = os.environ.get("AGL_DATA_ROOT")
FRAMES = Path(ROOT or ".") / "frames"

pytestmark = pytest.mark.skipif(
    ROOT is None or not FRAMES.is_dir(), reason="AGL_DATA_ROOT has no frames"
)


@pytest.mark.parametrize(
    "name",
    [
        "20261229-153602-698b/f45950.png",
        "20261229-153602-698b/f11730.png",
        "20261229-145734-b8e9/f53897.png",
    ],
)
def test_a_reconnect_is_no_known_screen(name: str) -> None:
    file = FRAMES / name
    if not file.is_file():
        pytest.skip(f"frames/{name} is not in AGL_DATA_ROOT")
    assert set(classify_frame(load_frame(file, 1)).states) == {VISIBLE}
