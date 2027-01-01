"""The inventory and the world map on real frames: sand is neither of them (Issue #70).

Reads workbench frames and recordings from `AGL_DATA_ROOT`; skipped where they are not on disk (CI).
The open panels are covered by `test_screen_layers_real.py`.
"""

import os
from pathlib import Path

import pytest

from agl_agent.state import OCCLUDED, classify_frame, load_frame

ROOT = os.environ.get("AGL_DATA_ROOT")


def states(file: str) -> tuple[str, ...]:
    path = Path(ROOT or ".") / file
    if not ROOT or not path.is_file():
        pytest.skip(f"{file} is not in AGL_DATA_ROOT")
    return classify_frame(load_frame(path, 1)).states


@pytest.mark.parametrize(
    "file",
    ["frames/20270101-122707-59df/f17047.png", "frames/20270101-134910-cfa6/f12683.png"],
)
def test_sand_is_not_the_inventory(file: str) -> None:
    assert OCCLUDED not in states(file)


@pytest.mark.parametrize("number", [200, 201, 221])
def test_the_inventory_is_seen_while_it_opens(number: int) -> None:
    assert states(f"recordings/i142/s27-01/s27-01-{number:05d}.png")[-1] == OCCLUDED
