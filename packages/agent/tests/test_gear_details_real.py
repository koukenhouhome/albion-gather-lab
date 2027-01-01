"""The details panel and the skills' boxes on saved pictures, read by eye (Issue #252). Skipped
without them; the texts also need the `ocr` dependency group.

The pictures the references were cut from are `weapon-details` and `weapon-hover-q2`, for the keys
also `armour-`, `helmet-` and `boots-details`. The `frames/` were not looked at until the rules
were done for the others; f9465 then showed that a passive skill's box has no figures.
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from agl_agent.gear.details import ItemText, SkillRow, read_details
from agl_agent.gear.tooltip import find_tooltip, read_tooltip
from agl_agent.ocr import TextRecognizer, load_recognizer
from agl_agent.state import load_frame
from agl_contracts.assets import MANIFEST_PATH
from agl_io.capture import Frame
from agl_io.testing import GEOMETRY, make_frame

ROOT = Path(os.environ.get("AGL_DATA_ROOT") or ".")
SCREENSHOTS = ROOT / "screenshots"
RUN = ROOT / "frames" / "20270101-174102-e047"
MANIFEST = Path(__file__).resolve().parents[3] / MANIFEST_PATH

pytestmark = pytest.mark.skipif(
    not os.environ.get("AGL_DATA_ROOT") or not SCREENSHOTS.is_dir(),
    reason="AGL_DATA_ROOT has no screenshots",
)

CORNERS = {
    "174228-f3841-i246-armour-details": (680, 260),
    "174230-f3952-i246-helmet-details": (680, 260),
    "174232-f4066-i246-boots-details": (680, 260),
    "174404-f9615-i246-weapon-scrolled": (690, 270),
    "174406-f9724-i246-potion-details": (690, 270),
    "174408-f9837-i246-soup-details": (690, 270),
    "174410-f9953-i246-cape-details": (690, 270),
    "174253-f5346-i246-hover-f2": (840, 120),
    "174256-f5520-i246-hover-d1": (780, 120),
    "174306-f6154-i246-hover-r3-full": (600, 160),
}
"""Where the top left corner of a picture of a part of the client area belongs."""


def picture(name: str) -> Frame:
    file = RUN / f"{name}.png" if name.startswith("f") else SCREENSHOTS / f"20270101-{name}.png"
    if not file.is_file():
        pytest.skip(f"{file.name} is not in AGL_DATA_ROOT")
    part = load_frame(file, 1)
    if name not in CORNERS:
        return part
    x, y = CORNERS[name]
    pixels = np.zeros((GEOMETRY.height, GEOMETRY.width, 4), dtype=np.uint8)
    pixels[y : y + part.meta.height, x : x + part.meta.width] = part.pixels
    return make_frame(1, 1, GEOMETRY, pixels)


@pytest.fixture(scope="module")
def recognizer() -> TextRecognizer:
    if importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("the ocr dependency group is not installed (uv run --group ocr)")
    return load_recognizer(ROOT, MANIFEST)


def drawn(row: SkillRow) -> str:
    """Key, then a cell each: S chosen, L locked, ? unknown; "+" when there may be more."""
    marks = [
        "S" if cell.selected else "L" if cell.locked else "." if cell.locked is False else "?"
        for cell in row.cells
    ]
    key = row.key or ("-" if row.passive else "?")
    return f"{key} {''.join(marks)}{'' if row.complete else '+'}"


WEAPON = ["Q S.L", "W ..S.L", "E S", "- S..."]


@pytest.mark.parametrize(
    ("name", "at_top", "rows"),
    [
        ("174208-f2671-i246-weapon-details", True, WEAPON),
        ("174228-f3841-i246-armour-details", True, ["R ..S", "- .S."]),
        ("174230-f3952-i246-helmet-details", True, ["D S..", "- .S."]),
        ("174232-f4066-i246-boots-details", True, ["F .S.", "- S..."]),
        ("174418-f10427-i246-cape-top", True, []),
        ("174410-f9953-i246-cape-details", False, []),
        ("174404-f9615-i246-weapon-scrolled", False, []),
        ("174406-f9724-i246-potion-details", False, []),
        ("174408-f9837-i246-soup-details", False, []),
        ("f5083", True, ["F .S.", "- S..."]),
        ("f6271", True, ["R ..S", "- .S."]),
        ("f10423", True, []),
        # A skill's box covers a part of the rows.
        ("174220-f3332-i246-weapon-hover-q2", True, ["Q S.L+", *WEAPON[1:]]),
        ("174314-f6586-i246-chose-r1", None, ["R ..S+", "- .S."]),
        ("f5707", True, ["? ..S", "- .S."]),
        ("f9465", True, ["Q S.L", "W ..S.L", "E S+", "- S+"]),
    ],
)
def test_the_skills_of_every_panel(name: str, at_top: bool | None, rows: list[str]) -> None:
    found = read_details(picture(name))
    assert found is not None
    assert [drawn(row) for row in found.rows] == rows
    assert found.at_top is at_top


@pytest.mark.parametrize("name", ["174338-f8023-i246-loadouts", "f2266", "f8582"])
def test_no_panel_and_no_box(name: str) -> None:
    frame = picture(name)
    assert read_details(frame) is None
    assert find_tooltip(frame) is None


@pytest.mark.parametrize(
    ("name", "text"),
    [
        (
            "174208-f2671-i246-weapon-details",
            ItemText("专家级火焰法杖", "优秀", "main_hand", 832, 7.6, 1),
        ),
        (
            "174228-f3841-i246-armour-details",
            ItemText("大师级牧师长袍", "良好", "chest", 917, 7.6, 1),
        ),
        (
            "174230-f3952-i246-helmet-details",
            ItemText("大师级牧师风帽", "良好", "head", 917, 3.8, 1),
        ),
        (
            "174232-f4066-i246-boots-details",
            ItemText("大师级士兵长靴", "优秀", "shoes", 937, 3.8, 1),
        ),
        ("174418-f10427-i246-cape-top", ItemText("大师级披风", "优秀", "cape", 840, 3.8, 1)),
        ("174406-f9724-i246-potion-details", ItemText("初级毒药", None, None, 700, 0.1, None)),
        ("174408-f9837-i246-soup-details", ItemText("麦仁汤", None, None, 600, 25.2, None)),
        # The box covers all but the durability.
        ("174314-f6586-i246-chose-r1", ItemText(None, None, None, None, None, 1)),
    ],
)
def test_the_lines_of_text(name: str, text: ItemText, recognizer: TextRecognizer) -> None:
    found = read_details(picture(name), recognizer)
    assert found is not None
    assert found.text == text


@pytest.mark.parametrize(
    ("name", "title", "kinds", "energy", "times", "metres"),
    [
        ("174220-f3332-i246-weapon-hover-q2", "烈火燎原", ("伤害",), "13", (0.5, None, 4), 15),
        ("174253-f5346-i246-hover-f2", "恢复活力冲刺", ("治疗", "增益"), "0", (0, None, 30), 0),
        ("174256-f5520-i246-hover-d1", "能量护盾", ("增益",), "0", (0, None, 25), 0),
        ("174306-f6154-i246-hover-r3-full", "永恒精神", ("增益",), "15%", (0, None, 45), 0),
        ("174314-f6586-i246-chose-r1", "愈合伤口", ("治疗",), "0", (0, 7, 30), 0),
        ("174336-f7932-i246-double-r1", "愈合伤口", ("治疗",), "0", (0, 7, 30), 0),
        ("f5707", "永恒精神", ("增益",), "15%", (0, None, 45), 0),
    ],
)
def test_the_box_of_an_active_skill(
    name: str,
    title: str,
    kinds: tuple[str, ...],
    energy: str,
    times: tuple[float, float | None, float],
    metres: float,
    recognizer: TextRecognizer,
) -> None:
    found = read_tooltip(picture(name), recognizer)
    assert found is not None
    assert (found.name, found.kinds) == (title, kinds)
    assert f"{found.energy:g}{'%' if found.energy_is_percent else ''}" == energy
    assert (found.cast_s, found.channel_s, found.cooldown_s) == times
    assert found.range_m == metres
    assert found.effect


def test_the_box_of_a_passive_skill(recognizer: TextRecognizer) -> None:
    found = read_tooltip(picture("f9465"), recognizer)
    assert found is not None
    assert (found.name, found.effect) == ("精力充沛", "每一次普通攻击为你回复3能量。")
    assert (found.energy, found.cooldown_s) == (None, None)
