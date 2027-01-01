"""The skills in the details panel, drawn from the package's own reference pictures (Issue #252).
No saved frame and no text recogniser is needed here. Real ones: `test_gear_details_real.py`."""

import sys

import numpy as np
import pytest

from agl_agent.gear.details import (
    CLOSE_POINT,
    SLOTS,
    UNEQUIP_RECT,
    ItemDetails,
    SkillRow,
    read_details,
)
from agl_agent.gear.tooltip import gear_reference
from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr.testing import FakeTextRecognizer
from agl_contracts import ClientPoint
from agl_io.capture import Frame, Pixels
from agl_io.testing import GEOMETRY, make_frame

PARCHMENT = 175
DARK = 45
CELL_X, STEP = 878, 54


def paste(picture: Pixels, name: str, x: int, y: int) -> None:
    part = gear_reference(name)
    picture[y : y + part.shape[0], x : x + part.shape[1], :3] = part[..., None]


def panel(*, scrolled: int = 0) -> Pixels:
    picture = np.full((GEOMETRY.height, GEOMETRY.width, 4), PARCHMENT, dtype=np.uint8)
    paste(picture, "details_close.png", 1176, 297)
    paste(picture, "details_button.png", 716, 368)
    paste(picture, "details_scroll.png", 1184, 412 + scrolled)
    return picture


def draw_row(
    picture: Pixels,
    y: int,
    cells: int,
    *,
    selected: int | None = None,
    locked: tuple[int, ...] = (),
) -> None:
    for i in range(cells):
        x = CELL_X + i * STEP
        paste(picture, "details_cell.png", x - 25, y - 25)
        if i == selected:
            paste(picture, "details_selected_top.png", x - 12, y - 32)
            paste(picture, "details_selected_bottom.png", x - 12, y + 17)
        if i in locked:
            paste(picture, "details_lock.png", x - 8, y + 8)


def draw_key(picture: Pixels, y: int, index: int) -> None:
    letter = gear_reference("details_keys.png")[:, index * 11 : (index + 1) * 11]
    picture[y + 8 : y + 8 + letter.shape[0], 797 : 797 + 11, :3] = letter[..., None]


def cover(picture: Pixels, x: int, y: int, height: int) -> None:
    """A skill's box without text; what is behind it shines through a little."""
    part = picture[y : y + height, x : x + 360, :3]
    part[:] = part // 5 + 10


def frame(picture: Pixels) -> Frame:
    return make_frame(1, 1, GEOMETRY, picture)


def details(picture: Pixels) -> ItemDetails:
    found = read_details(frame(picture))
    assert found is not None
    return found


def only_row(picture: Pixels) -> SkillRow:
    (row,) = details(picture).rows
    return row


def test_rows_cells_the_chosen_one_and_locks() -> None:
    picture = panel()
    draw_row(picture, 499, 3, selected=0, locked=(2,))
    draw_row(picture, 571, 5, selected=2, locked=(3, 4))
    draw_row(picture, 643, 1, selected=0)
    found = details(picture)
    assert [len(row.cells) for row in found.rows] == [3, 5, 1]
    assert [row.selected for row in found.rows] == [0, 2, 0]
    locks = [[i for i, cell in enumerate(row.cells) if cell.locked] for row in found.rows]
    assert locks == [[2], [3, 4], []]
    assert all(row.complete for row in found.rows)
    assert found.at_top is True
    assert not found.covered


@pytest.mark.parametrize("y", [441, 496, 503, 724])
def test_the_first_row_may_be_at_any_height(y: int) -> None:
    picture = panel()
    draw_row(picture, y, 2, selected=1)
    assert [cell.center for cell in only_row(picture).cells] == [
        ClientPoint(x=878, y=y),
        ClientPoint(x=932, y=y),
    ]


def test_a_row_without_a_chosen_skill() -> None:
    picture = panel()
    draw_row(picture, 499, 2)
    row = only_row(picture)
    assert row.selected is None
    assert [cell.selected for cell in row.cells] == [False, False]


@pytest.mark.parametrize(("index", "key"), list(enumerate("QWERDF")))
def test_the_key_of_a_row(index: int, key: str) -> None:
    picture = panel()
    draw_row(picture, 499, 1, selected=0)
    draw_key(picture, 499, index)
    row = only_row(picture)
    assert (row.key, row.passive) == (key, False)


def test_a_passive_row_has_no_key_and_an_unread_one_is_unknown() -> None:
    picture = panel()
    draw_row(picture, 499, 1, selected=0)
    row = only_row(picture)
    assert (row.key, row.passive) == (None, None)
    draw_key(picture, 499, 6)
    row = only_row(picture)
    assert (row.key, row.passive) == (None, True)


def test_no_panel_no_details() -> None:
    picture = np.full((GEOMETRY.height, GEOMETRY.width, 4), PARCHMENT, dtype=np.uint8)
    draw_row(picture, 499, 3, selected=0)
    assert read_details(frame(picture)) is None


def test_a_panel_without_skills_has_no_rows() -> None:
    assert details(panel()).rows == ()


def test_a_mark_without_cells_to_its_left_is_no_row() -> None:
    picture = panel()
    paste(picture, "details_cell.png", CELL_X + 2 * STEP - 25, 499 - 25)
    assert details(picture).rows == ()


def test_scrolled_down_is_told() -> None:
    assert details(panel(scrolled=75)).at_top is False
    picture = panel()
    picture[405:440, 1180:1210, :3] = PARCHMENT
    assert details(picture).at_top is None


def test_what_a_box_hides_is_unknown() -> None:
    picture = panel()
    draw_row(picture, 499, 3, selected=0)
    picture_2 = picture.copy()
    cover(picture, 905, 300, 300)  # over the second and the third cell, whole
    picture[440:560, 905:1265, :3] = DARK
    found = details(picture)
    (row,) = found.rows
    assert found.covered
    assert len(row.cells) == 1
    assert not row.complete
    # Seen behind the box or not, a skill that is chosen in full view settles the others.
    cover(picture_2, 905, 300, 185)
    assert only_row(picture_2).selected == 0


def test_a_row_with_hidden_first_cells_is_still_found() -> None:
    picture = panel()
    draw_row(picture, 499, 3, selected=2)
    cover(picture, 600, 250, 245)
    picture[440:495, 600:960, :3] = DARK
    row = only_row(picture)
    assert len(row.cells) == 3
    assert row.selected == 2


def test_it_works_without_the_ocr_group(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in ("onnxruntime", "yaml"):
        monkeypatch.setitem(sys.modules, module, None)
    picture = panel()
    draw_row(picture, 499, 3, selected=1, locked=(2,))
    found = details(picture)
    assert found.text is None
    assert found.rows[0].selected == 1
    assert found.rows[0].cells[2].locked


def test_other_picture_sizes_are_not_read() -> None:
    small = GEOMETRY.model_copy(update={"width": 1280, "height": 720})
    assert read_details(make_frame(1, 1, small)) is None


def test_the_lines_of_text() -> None:
    picture = panel()
    texts = {
        "name": (849, 303, 120, "专家级火焰法杖"),
        "quality": (849, 361, 80, "品质： 优秀"),
        "power": (849, 379, 90, "物品强度：832"),
        "maker": (849, 396, 70, "制造人：系统"),
        "slot": (1019, 361, 75, "槽位：主手"),
        "weight": (1019, 379, 140, "重量：7.6公斤(15.2%)"),
    }
    by_width: dict[int, str] = {}
    for x, y, width, text in texts.values():
        picture[y : y + 10, x + 5 : x + 5 + width, :3] = 60
        by_width[width + 6] = text
    picture[760:790, 1018:1160, :3] = DARK
    picture[770:780, 1045:1145, :3] = 220
    by_width[106] = "耐久度：1%"

    def read(image: BgrImage) -> str:
        return by_width[image.shape[1]]

    found = read_details(frame(picture), FakeTextRecognizer(read))
    assert found is not None
    text = found.text
    assert text is not None
    assert (text.name, text.quality, text.slot) == ("专家级火焰法杖", "优秀", "main_hand")
    assert (text.power, text.weight_kg, text.durability) == (832, 7.6, 1)


def test_text_that_makes_no_sense_is_unknown() -> None:
    picture = panel()
    picture[300:400, 860:1100, :3] = np.tile([60, PARCHMENT], (100, 120))[..., None]
    found = read_details(frame(picture), FakeTextRecognizer(lambda image: "物品强度：8a2"))
    assert found is not None
    assert found.text is not None
    assert found.text.power is None
    assert found.text.slot is None


def test_the_unequip_button_is_apart_from_everything_to_click() -> None:
    left, top = UNEQUIP_RECT.x, UNEQUIP_RECT.y
    right, bottom = left + UNEQUIP_RECT.width, top + UNEQUIP_RECT.height
    assert right < CELL_X - 25
    assert not (left <= CLOSE_POINT.x < right and top <= CLOSE_POINT.y < bottom)
    assert set(SLOTS.values()) == {"head", "cape", "main_hand", "chest", "shoes"}
