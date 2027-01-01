"""The inventory panel on saved frames (Issue #251), the truth read by eye. Skipped without them.

The thresholds were chosen on the frames of 2026-12-19 to 2026-12-22 and on one frame each of
`i142/s27-01` and of the two runs of `BROKEN` and `WORN`. The numbers 63, 16, 93, 717, 6 and 3
are in no reference picture.
"""

import csv
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from agl_agent.gear.slots import Inventory, Rim, Slot, SlotName, read_inventory
from agl_agent.state import load_frame
from agl_io.testing import GEOMETRY, make_frame

ROOT = os.environ.get("AGL_DATA_ROOT")
DATA = Path(ROOT or ".")
I142 = DATA / "recordings/i142/s27-01"

pytestmark = pytest.mark.skipif(
    ROOT is None or not I142.is_dir(), reason="AGL_DATA_ROOT has no recordings"
)

# One word a cell: the number, then B broken, W nearly worn out, G in good repair, N as good as new,
# or nothing for what does not wear out; "." is empty.
GOOD = "1G 1G 1G 1G 1G 1G 1 1G 8 1G"
MOUNTED = "1G 1G 1G 1G 1G 1G 1 1G 8 1"
GEAR_BROKEN = "1B 1B 1B 1B 1B 1B 1 1B 8 1B"
EARLY = "1G 1G 5G 1G 2G {} 1 . 1G 1G"
BROKEN = "9 6 1B 1B 2B 1B 9 717 1B 1B 1B"
LATE = "1G 1G {} 2G {} 9 1 1G 1G 5 5 5 50 {}"
WORN = "960 2 1G 1B 2G 1W . . 1G 1G 1B"


def told(slot: Slot) -> str:
    if slot.occupied is not True:
        return "." if slot.occupied is False else "?"
    assert slot.broken is not None
    letter = {Rim.WHITE: "N", Rim.GREEN: "G", Rim.RED: "W", Rim.GREY: ""}[slot.rim or Rim.GREY]
    return f"{slot.count or '?'}{'B' if slot.broken else letter}"


def check(found: Inventory | None, equipment: str, cells: str) -> None:
    assert found is not None
    assert found.cells is not None
    assert " ".join(told(found.equipment[name]) for name in SlotName) == equipment
    words = cells.split()
    assert [told(slot) for row in found.cells for slot in row] == words + ["."] * (24 - len(words))


def read(file: Path) -> Inventory | None:
    if not file.is_file():
        pytest.skip(f"{file.name} is not in AGL_DATA_ROOT")
    return read_inventory(load_frame(file, 1))


def labelled(dataset: str) -> list[tuple[str, bool]]:
    """The dataset's frames and whether the inventory is open."""
    file = DATA / "datasets" / dataset / "labels.csv"
    if not file.is_file():
        pytest.skip(f"{dataset} is not in AGL_DATA_ROOT")
    with file.open(encoding="utf-8") as lines:
        return [
            (row["file"], "inventory" in row["file"] + row["note"]) for row in csv.DictReader(lines)
        ]


def expected(name: str) -> tuple[str, str]:
    """What a dataset frame shows, by the time in its name."""
    ore = {"001019": "36", "001750": "45", "011736": "63", "012451": "72"}
    day, time = name.split("/")[-1].split("-")[:2]
    if day == "20261219":
        return GOOD, EARLY.format(ore.get(time, "90"))
    if day == "20261220":
        return MOUNTED, EARLY.format("135")
    return MOUNTED, LATE.format("5G 1G", "207", "12 18")


@pytest.mark.parametrize(
    "dataset", ["state_obs_tune_v6", "state_obs_holdout_v1", "state_obs_holdout_v4"]
)
def test_the_open_panels_of_a_dataset_are_read(dataset: str) -> None:
    names = [name for name, is_open in labelled(dataset) if is_open]
    assert names
    for name in names:
        check(read(DATA / "datasets" / dataset / name), *expected(name))


def test_frames_without_the_panel_give_nothing() -> None:
    names = [name for name, is_open in labelled("state_obs_tune_v6") if not is_open][::20]
    assert len(names) > 30
    for name in names:
        assert read(DATA / "datasets/state_obs_tune_v6" / name) is None, name


def test_opening_and_closing() -> None:
    """File 200 shows the panel too large, on its way to its place; 222 after it closed."""
    for number in (199, 200, 222, 223):
        assert read(I142 / f"s27-01-{number:05}.png") is None
    for number in range(201, 222):
        found = read(I142 / f"s27-01-{number:05}.png")
        check(found, GOOD, LATE.format("3G 1B", "771", "16 93 1G 1G"))


@pytest.mark.parametrize("frame", [2266, 5083, 5707, 6271, 7536, 9465, 10423])
def test_broken_gear(frame: int) -> None:
    check(read(DATA / f"frames/20270101-174102-e047/f{frame}.png"), GEAR_BROKEN, BROKEN)


def test_broken_gear_on_the_saved_region() -> None:
    file = DATA / "screenshots/20270101-174201-f2254-i246-inventory-broken.png"
    if not file.is_file():
        pytest.skip(f"{file.name} is not in AGL_DATA_ROOT")
    image = np.zeros((GEOMETRY.height, GEOMETRY.width, 4), dtype=np.uint8)
    part = cv2.imdecode(np.fromfile(file, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert part is not None
    image[:, 1380:, :3] = part
    check(read_inventory(make_frame(1, 1, GEOMETRY, pixels=image)), GEAR_BROKEN, BROKEN)


@pytest.mark.parametrize("name", ["202546-f1464-i256-inventory", "202618-f3399-i256-weapon"])
def test_repaired_gear_has_a_white_rim(name: str) -> None:
    """Not seen before the rule for it was made on the first of the two (Issue #267)."""
    repaired = "1N 1N 1N 1N 1N 1N 1 1N 8 1N"
    cells = ". . 1N 1N 2N 1N . 5 1N 1N 1N"
    check(read(DATA / f"screenshots/20270101-{name}-sound.png"), repaired, cells)


def test_a_slot_behind_a_tooltip_is_not_known() -> None:
    found = read(DATA / "frames/20270101-174102-e047/f8582.png")
    check(found, GEAR_BROKEN.replace(" 1 ", " ? "), BROKEN)


@pytest.mark.parametrize("frame", [3731, 4497])
def test_nearly_worn_out_is_not_broken(frame: int) -> None:
    check(read(DATA / f"frames/20261229-221822-8847/f{frame}.png"), GOOD, WORN)
