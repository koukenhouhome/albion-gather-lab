"""The loadout from the four real details panels of 2027-01-01 (Issue #265). Skipped without them or
without the `ocr` dependency group. Those four show broken equipment."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from agl_agent.gear.details import read_details
from agl_agent.gear.loadout import WORN
from agl_agent.gear.reading import read_item, worn_loadout
from agl_agent.gear.skills import skill_book
from agl_agent.ocr import load_recognizer
from agl_agent.state import load_frame
from agl_contracts.assets import MANIFEST_PATH
from agl_io.capture import Frame
from agl_io.testing import GEOMETRY, make_frame

ROOT = Path(os.environ.get("AGL_DATA_ROOT") or ".")
PANELS = {
    "174208-f2671-i246-weapon-details": (0, 0),
    "174228-f3841-i246-armour-details": (680, 260),
    "174230-f3952-i246-helmet-details": (680, 260),
    "174232-f4066-i246-boots-details": (680, 260),
}
"""Each picture and where its top left corner belongs in the client area."""


def panel(name: str, corner: tuple[int, int]) -> Frame:
    file = ROOT / "screenshots" / f"20270101-{name}.png"
    if not os.environ.get("AGL_DATA_ROOT") or not file.is_file():
        pytest.skip(f"{file.name} is not in AGL_DATA_ROOT")
    part, (x, y) = load_frame(file, 1), corner
    pixels = np.zeros((GEOMETRY.height, GEOMETRY.width, 4), dtype=np.uint8)
    pixels[y : y + part.meta.height, x : x + part.meta.width] = part.pixels
    return make_frame(1, 1, GEOMETRY, pixels)


@pytest.mark.parametrize(
    ("name", "power"), [("202552-f1823-i256-armour", 1117), ("202618-f3399-i256-weapon", 1032)]
)
def test_repaired_equipment_is_read_as_well(name: str, power: int) -> None:
    """Not looked at until the rules were done (Issue #267); only the durability was not read."""
    frame = panel(f"{name}-sound", (0, 0))
    if importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("the ocr dependency group is not installed (uv run --group ocr)")
    recognizer = load_recognizer(ROOT, Path(__file__).resolve().parents[3] / MANIFEST_PATH)
    details = read_details(frame, recognizer)
    assert details is not None
    assert details.text is not None
    assert (details.text.power, details.text.durability) == (power, 100)
    reading = read_item(details)
    assert reading.problem is None
    assert set(reading.chosen.values()) <= {s.id for s in WORN.skills}


def test_the_real_panels_give_what_is_worn() -> None:
    frames = [panel(name, corner) for name, corner in PANELS.items()]
    if importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("the ocr dependency group is not installed (uv run --group ocr)")
    recognizer = load_recognizer(ROOT, Path(__file__).resolve().parents[3] / MANIFEST_PATH)
    worn = worn_loadout(read_item(read_details(frame, recognizer)) for frame in frames)
    assert worn.problems == ()
    assert {s.id for s in worn.loadout.skills} == {s.id for s in WORN.skills}
    active = {s.id for s in skill_book().skills if not s.passive}
    assert active - worn.unlocked == {"SEARING_FLAME", "FIREARTILLERY"}
