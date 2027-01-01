"""A panel on the left and the condition of the equipment on real frames (Issue #253).

Reads `AGL_DATA_ROOT`; skipped where the frames are not on disk (CI). The check for false alarms on
the recordings of `i243` is in `docs/modules/gear-condition.md`: they are not in `AGL_DATA_ROOT`.
"""

import os
from collections.abc import Mapping
from pathlib import Path

import pytest

from agl_agent.state import OCCLUDED, classify_frame, load_frame
from agl_agent.state.combat.equipment import Condition, Piece, look_at_equipment
from agl_agent.state.screen import LEFT_PANEL, NAME_PLATE
from agl_io.capture import Frame

ROOT = os.environ.get("AGL_DATA_ROOT")


def load(file: str) -> Frame:
    path = Path(ROOT or ".") / file
    if not ROOT or not path.is_file():
        pytest.skip(f"{file} is not in AGL_DATA_ROOT")
    return load_frame(path, 1)


@pytest.mark.parametrize(
    "file",
    [
        "screenshots/20270101-174338-f8023-i246-loadouts.png",
        "screenshots/20270101-174418-f10427-i246-cape-top.png",
    ],
)
def test_a_panel_on_the_left_occludes_and_hides_the_name_plate(file: str) -> None:
    frame = load(file)
    assert LEFT_PANEL.holds(LEFT_PANEL.measure(frame))
    assert not NAME_PLATE.holds(NAME_PLATE.measure(frame))
    assert classify_frame(frame).states[-1] == OCCLUDED


@pytest.mark.parametrize(
    ("file", "expected"),
    [
        ("frames/20270101-163737-e4af/f1158.png", dict.fromkeys(Piece, Condition.BROKEN)),
        (
            "frames/20270101-140821-7b5b/f31700.png",
            dict.fromkeys(Piece, Condition.SOUND)
            | dict.fromkeys((Piece.HEAD, Piece.OFF_HAND, Piece.BAG), Condition.WORN),
        ),
    ],
)
def test_every_piece_is_told(file: str, expected: Mapping[Piece, Condition]) -> None:
    assert look_at_equipment(load(file)) == expected
