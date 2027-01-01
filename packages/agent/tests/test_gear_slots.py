"""Reading the inventory panel (Issue #251). Whole saved frames: `test_gear_slots_real.py`.

`data/gear_slots.png` holds tiles of 80x80 pixels cut from saved frames, side by side; here they
are put into an otherwise bare panel. The ore tiles' numbers are not among the reference pictures.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from agl_agent.gear import slots
from agl_agent.gear.slots import Inventory, Rim, SlotName, read_count, read_inventory
from agl_agent.state.chat import reference
from agl_io.testing import GEOMETRY, make_frame

TILES = (
    "empty",
    "pick_5",
    "worn_pick_1",
    "broken_hammer_2",
    "broken_weapon_1",
    "chest_1",
    "mount_out_1",
    "hovered_pick_1",
    "ore_16",
    "ore_93",
    "ore_717",
    "potion_1",
    "new_pick_1",
    "new_weapon_1",
)
PARCHMENT = (123, 146, 179)
FIRST = (1587, 537)

type Picture = NDArray[np.uint8]


def tile(name: str) -> Picture:
    sheet = cv2.imread(str(Path(__file__).with_name("data") / "gear_slots.png"))
    assert sheet is not None
    at = 80 * TILES.index(name)
    return np.asarray(sheet[:, at : at + 80], dtype=np.uint8)


def panel(**cells: str) -> Picture:
    """A panel with nothing in it but `cells`: a tile by "r<row>c<column>"."""
    image = np.zeros((GEOMETRY.height, GEOMETRY.width, 4), dtype=np.uint8)
    image[:, 1540:1900, :3] = PARCHMENT
    put(image, reference("inventory_title.png")[..., None], 1632, 110)
    arrow = slots._picture("list_top.png")  # pyright: ignore[reportPrivateUsage]
    put(image, arrow[..., None], 1873, 498)
    for place, name in cells.items():
        row, column = int(place[1]), int(place[3])
        put_tile(image, name, FIRST[0] + 81 * column, FIRST[1] + 81 * row)
    return image


def put(image: Picture, picture: Picture, x: int, y: int) -> None:
    image[y : y + picture.shape[0], x : x + picture.shape[1], :3] = picture


def put_tile(image: Picture, name: str, x: int, y: int) -> None:
    put(image, tile(name), x - 40, y - 40)


def read(image: Picture) -> Inventory | None:
    return read_inventory(make_frame(1, 1, GEOMETRY, pixels=image))


@pytest.mark.parametrize(
    ("name", "broken", "rim", "count"),
    [
        ("pick_5", False, Rim.GREEN, 5),
        ("worn_pick_1", False, Rim.RED, 1),
        ("broken_hammer_2", True, Rim.RED, 2),
        ("broken_weapon_1", True, Rim.RED, 1),
        ("chest_1", False, Rim.GREEN, 1),
        ("mount_out_1", False, Rim.GREY, 1),
        ("hovered_pick_1", False, Rim.GREEN, 1),
        ("ore_16", False, Rim.GREY, 16),
        ("ore_93", False, Rim.GREY, 93),
        ("ore_717", False, Rim.GREY, 717),
        ("potion_1", False, Rim.GREY, 1),
        ("new_pick_1", False, Rim.WHITE, 1),
        ("new_weapon_1", False, Rim.WHITE, 1),
    ],
)
def test_an_item_is_read(name: str, broken: bool, rim: Rim, count: int) -> None:
    found = read(panel(r1c2=name))
    assert found is not None
    assert found.cells is not None
    slot = found.cells[1][2]
    assert (slot.occupied, slot.broken, slot.rim, slot.count) == (True, broken, rim, count)
    assert (slot.rect.x, slot.rect.y) == (1587 + 2 * 81 - 36, 537 + 81 - 36)
    others = [s for row in found.cells for s in row if s is not slot]
    assert len(others) == 23
    assert all(s.occupied is False and s.broken is None and s.count is None for s in others)


def test_an_empty_cell_is_empty() -> None:
    found = read(panel(r0c0="empty"))
    assert found is not None
    assert found.cells is not None
    assert found.cells[0][0].occupied is False


@pytest.mark.parametrize("name", list(SlotName))
def test_every_equipment_slot_has_its_place(name: SlotName) -> None:
    image = panel()
    put_tile(image, "broken_weapon_1", *slots._EQUIPMENT[name])  # pyright: ignore[reportPrivateUsage]
    found = read(image)
    assert found is not None
    assert list(found.equipment) == list(SlotName)
    assert found.equipment[name].broken is True
    assert all(s.occupied is False for other, s in found.equipment.items() if other is not name)


@pytest.mark.parametrize("name", ["empty", "pick_5", "broken_hammer_2", "ore_16"])
def test_a_covered_slot_is_not_known(name: str) -> None:
    image = panel(r1c1=name)
    x, y = FIRST[0] + 81, FIRST[1] + 81
    image[y : y + 30, x - 60 : x + 60, :3] = 25  # a tooltip
    found = read(image)
    assert found is not None
    assert found.cells is not None
    slot = found.cells[1][1]
    assert (slot.occupied, slot.broken, slot.count) == (None, None, None)


@pytest.mark.parametrize("name", ["worn_pick_1", "broken_hammer_2"])
def test_a_red_rim_with_covered_edges_may_be_broken(name: str) -> None:
    image = panel(r1c1=name)
    x, y = FIRST[0] + 81, FIRST[1] + 81
    image[y - 40 : y + 40, x + 36 : x + 40, :3] = 25
    image[y + 36 : y + 40, x - 40 : x + 40, :3] = 25
    found = read(image)
    assert found is not None
    assert found.cells is not None
    slot = found.cells[1][1]
    assert (slot.occupied, slot.broken, slot.rim) == (True, None, Rim.RED)


def test_a_cut_off_cell_is_empty_or_not_known() -> None:
    found = read(panel(r5c1="pick_5"))
    assert found is not None
    assert found.cells is not None
    assert [s.occupied for s in found.cells[5]] == [False, None, False, False]


def test_the_cells_of_a_scrolled_list_are_not_known() -> None:
    image = panel(r0c0="pick_5")
    put_tile(image, "chest_1", 1720, 269)
    image[498:520, 1873:1895, :3] = PARCHMENT
    found = read(image)
    assert found is not None
    assert found.cells is None
    assert found.equipment[SlotName.CHEST].occupied


@pytest.mark.parametrize("shift", [(-15, -23), (-3, -3), (0, 4), (6, 0)])
def test_a_moving_panel_is_not_read(shift: tuple[int, int]) -> None:
    image = panel(r0c0="pick_5")
    assert read(np.roll(image, shift, axis=(1, 0))) is None


def test_without_a_panel_there_is_nothing() -> None:
    assert read_inventory(make_frame(1, 1, GEOMETRY)) is None
    image = panel(r0c0="pick_5")
    image[100:150, 1600:1720, :3] = PARCHMENT
    assert read(image) is None


def test_another_client_size_is_not_read() -> None:
    small = GEOMETRY.model_copy(update={"width": 1280, "height": 720})
    assert read_inventory(make_frame(1, 1, small)) is None


def badges() -> list[tuple[int, Picture]]:
    sheet = slots._picture("count_figures.png")  # pyright: ignore[reportPrivateUsage]
    numbers = slots._BADGES  # pyright: ignore[reportPrivateUsage]
    assert sheet.shape[0] == 11 * len(numbers)
    return [(number, sheet[11 * row : 11 * row + 11]) for row, number in enumerate(numbers)]


def test_every_recorded_badge_is_read() -> None:
    assert [read_count(text) for _, text in badges()] == [number for number, _ in badges()]
    assert set("".join(str(number) for number, _ in badges())) == set("0123456789")


@pytest.mark.parametrize("missing", "0123456789")
def test_a_figure_without_a_picture_is_not_taken_for_another(
    missing: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three figures have no picture of a 4 or an 8 yet: such a number must be None, not wrong."""
    known = slots._figures()  # pyright: ignore[reportPrivateUsage]
    kept = {
        small: (
            tuple(c for c in characters if c != missing),
            pictures[:, [c != missing for c in characters]],
        )
        for small, (characters, pictures) in known.items()
    }
    monkeypatch.setattr(slots, "_figures", lambda: kept)
    for number, text in badges():
        assert read_count(text) == (None if missing in str(number) else number)


def test_what_is_no_number_is_not_known() -> None:
    text = badges()[0][1]
    assert read_count(np.zeros_like(text)) is None
    assert read_count(np.full_like(text, 255)) is None
    noise = np.random.default_rng(3).integers(0, 255, text.shape, dtype=np.uint8)
    assert read_count(noise) is None


def test_four_figures_are_not_read_as_fewer() -> None:
    """Made of the small figures, five pixels apart; no such badge has been seen."""
    known = dict(badges())
    figures = {"6": (known[960], 7), "7": (known[771], 2), "1": (known[771], 13)}
    text = np.full((11, 21), 60, dtype=np.uint8)
    for place, character in enumerate("6771"):
        source, start = figures[character]
        x = 5 * place
        text[:, x : x + 6] = np.maximum(text[:, x : x + 6], source[:, start : start + 6])
    assert read_count(text) is None
