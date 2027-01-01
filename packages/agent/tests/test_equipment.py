"""The condition of each piece of equipment (Issue #253).

Two real pictures: everything broken (the reference itself, so no independent test) and
`data/worn_equipment.png` (workbench run `20270101-140821-7b5b` frame 31700). One broken piece among
sound ones has never been seen; those pictures are put together from the two.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from agl_agent.state.combat import equipment
from agl_agent.state.combat.equipment import (
    EQUIPMENT_RECT,
    FIGURE,
    Condition,
    Piece,
    look_at_equipment,
)
from agl_agent.state.combat.sight import look_at_hud
from agl_agent.state.combat.skill_bar import BROKEN, SkillBar
from agl_agent.state.combat.testing import draw_hud
from agl_agent.state.combat.tracker import CombatTracker
from agl_io.capture import Pixels
from agl_io.testing import GEOMETRY, make_frame

SOUND, WORN, UNKNOWN = Condition.SOUND, Condition.WORN, Condition.UNKNOWN
BOXES = {
    Piece.MAIN_HAND: [(5, 11, 9, 37), (9, 48, 4, 10)],
    Piece.HEAD: [(25, 4, 15, 17)],
    Piece.CHEST: [(24, 25, 18, 27)],
    Piece.OFF_HAND: [(50, 27, 16, 23), (54, 50, 12, 8)],
    Piece.SHOES: [(20, 65, 27, 19)],
    Piece.CAPE: [(16, 30, 4, 14), (14, 50, 5, 18), (46, 57, 8, 11)],
    Piece.BAG: [(72, 18, 34, 28)],
    Piece.MOUNT: [(68, 48, 38, 42)],
}


def read(path: Path) -> Pixels:
    picture = cv2.imread(str(path))
    assert picture is not None
    return np.asarray(picture, dtype=np.uint8)


def broken() -> Pixels:
    return read(Path(equipment.__file__).with_name("broken_equipment.png"))


def worn() -> Pixels:
    return read(Path(__file__).parent / "data" / "worn_equipment.png")


def screen(picture: Pixels) -> Pixels:
    image = draw_hud()
    rect = EQUIPMENT_RECT
    image[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, :3] = picture
    return image


def look(picture: Pixels) -> dict[Piece, Condition]:
    return dict(look_at_equipment(make_frame(1, 1, GEOMETRY, screen(picture))))


def one_broken(piece: Piece) -> Pixels:
    """The picture of worn equipment with one piece taken from that of broken equipment."""
    picture, source = worn(), broken()
    red = source[..., 2] > 2.0 * source[..., 1]  # not the sand round it
    for x, y, w, h in BOXES[piece]:
        box = np.zeros(red.shape, dtype=np.bool_)
        box[y : y + h, x : x + w] = True
        picture[box & red] = source[box & red]
    return picture


WORN_LOOK = dict.fromkeys(Piece, SOUND) | dict.fromkeys(
    (Piece.HEAD, Piece.OFF_HAND, Piece.BAG), WORN
)


def test_everything_broken() -> None:
    assert look(broken()) == dict.fromkeys(Piece, Condition.BROKEN)


def test_helmet_shield_and_bag_worn() -> None:
    assert look(worn()) == WORN_LOOK


@pytest.mark.parametrize("piece", list(Piece))
def test_one_broken_piece_is_named(piece: Piece) -> None:
    assert look(one_broken(piece)) == WORN_LOOK | {piece: Condition.BROKEN}


def test_the_bag_alone() -> None:
    """The figure is not drawn then, as in `i243`."""
    picture = np.full((90, 106, 3), (60, 110, 170), dtype=np.uint8)
    picture[18:46, 72:106] = worn()[18:46, 72:106]
    assert look(picture) == dict.fromkeys(Piece, SOUND) | {Piece.BAG: WORN}


def test_a_hidden_piece_of_the_figure_is_unknown() -> None:
    picture = worn()
    picture[25:52, 24:42] = (200, 60, 60)
    assert look(picture)[Piece.CHEST] is UNKNOWN


@pytest.mark.parametrize("colour", [(20, 60, 230), (16, 150, 230), (60, 110, 170)])
def test_ground_of_any_colour_is_no_equipment(colour: tuple[int, int, int]) -> None:
    picture = np.full((90, 106, 3), colour, dtype=np.uint8)
    assert look(picture) == dict.fromkeys(Piece, UNKNOWN)


@pytest.mark.parametrize("piece", [*FIGURE, None])
def test_only_a_broken_weapon_is_in_the_way(piece: Piece | None) -> None:
    image = screen(worn() if piece is None else one_broken(piece))
    frame = make_frame(1, 1, GEOMETRY, image)
    reading = CombatTracker("run").look(look_at_hud(frame), frame.meta.ts, frame.meta.ref).reading
    blocked = SkillBar().look(frame, reading).busy == BROKEN
    assert blocked == (piece is Piece.MAIN_HAND)
