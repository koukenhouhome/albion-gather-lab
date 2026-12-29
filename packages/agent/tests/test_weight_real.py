"""The weight on saved frames (Issue #218), the numbers read by eye. None of them is a frame the
pictures of the figures were cut from. Skipped without the frames.

A wider trial on 2026-12-29, 540 frames of 32 runs: 515 read, all right in the 124 looked at (for
each number the two least like their pictures), the lowest likeness 0.96. The other 25 were behind
a panel, faded, or not in the game.
"""

import os
from pathlib import Path

import pytest

from agl_agent.state import load_frame
from agl_agent.state.weight import read_weight

ROOT = os.environ.get("AGL_DATA_ROOT")
FRAMES = Path(ROOT or ".") / "frames"

pytestmark = pytest.mark.skipif(
    ROOT is None or not FRAMES.is_dir(), reason="AGL_DATA_ROOT has no frames"
)


@pytest.mark.parametrize(
    ("name", "number"),
    [
        ("20261226-123719-1c58/f9640.png", 12),
        ("20261226-123719-1c58/f15744.png", 13),
        ("20261226-114807-418c/f22194.png", 9),
        ("20261226-224332-3398/f47297.png", 45),
        ("20261223-082120-3d84/f10381.png", 29),
        ("20261226-124417-512b/f8913.png", 17),
        ("20261224-205927-54f7/f42868.png", 56),
        ("20261226-105531-3046/f14279.png", 99),
        ("20261227-170312-164c/f4591.png", 115),
        ("20261227-170312-164c/f16395.png", 115),
        ("20261226-100852-45ff/f80470.png", 96),
        ("20261222-010555-6e30/f10137.png", None),
        ("20261222-204429-9eaa/f85543.png", None),
        ("20261228-002042-f048/f360.png", None),
        ("20261222-212416-3acb/f16380.png", None),
    ],
)
def test_the_weight_is_read_or_unknown(name: str, number: int | None) -> None:
    file = FRAMES / name
    if not file.is_file():
        pytest.skip(f"frames/{name} is not in AGL_DATA_ROOT")
    assert read_weight(load_frame(file, 1)) == number
