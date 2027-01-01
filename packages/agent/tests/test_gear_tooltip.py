"""The box about a skill, drawn around the package's own pictures of its labels, with a fake text
recogniser (Issue #252). Real ones: `test_gear_details_real.py`."""

import numpy as np
import pytest

from agl_agent.gear.tooltip import (
    MIN_CONFIDENCE,
    Tooltip,
    find_tooltip,
    gear_reference,
    read_text,
    read_tooltip,
)
from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr.recognizer import RecognizedText
from agl_agent.ocr.testing import FakeTextRecognizer, reading
from agl_agent.state import ClientRect
from agl_io.capture import Frame, Pixels
from agl_io.testing import GEOMETRY, make_frame

SAND, DARK, INK = 170, 35, 230
LEFT, TOP, FIRST = 952, 190, 400
LINE = 22.7


class Drawn:
    """A box whose every text is a bar; its width is what the fake recogniser knows it by."""

    def __init__(self, bottom: int, top: int = TOP) -> None:
        self.pixels: Pixels = np.full((GEOMETRY.height, GEOMETRY.width, 4), SAND, dtype=np.uint8)
        self.pixels[top:bottom, LEFT : LEFT + 360, :3] = DARK
        self._texts: dict[int, str] = {}

    def text(self, x: int, y: int, text: str) -> None:
        width = 12 + len(self._texts)
        self._texts[width + 6] = text
        self.pixels[y : y + 10, LEFT + x : LEFT + x + width, :3] = INK

    def label(self, name: str, y: int) -> None:
        part = gear_reference(name)
        x = LEFT + 8
        self.pixels[y : y + part.shape[0], x : x + part.shape[1], :3] = part[..., None]

    @property
    def frame(self) -> Frame:
        return make_frame(1, 1, GEOMETRY, self.pixels)

    def recognize(self, image: BgrImage) -> str:
        return self._texts[image.shape[1]]

    def read(self) -> Tooltip:
        found = read_tooltip(self.frame, FakeTextRecognizer(self.recognize))
        assert found is not None
        return found


def box(*figures: str) -> Drawn:
    last = round(FIRST + (len(figures) - 1) * LINE)
    drawn = Drawn(last + 29)
    drawn.label("tooltip_energy.png", FIRST)
    drawn.label("tooltip_cooldown.png", last)
    for i, figure in enumerate(figures):
        drawn.text(147, round(FIRST + i * LINE) + 6, figure)
    return drawn


def test_the_four_figures() -> None:
    drawn = box("13", "0.5秒", "15米", "4秒")
    found = drawn.read()
    assert (found.energy, found.energy_is_percent) == (13, False)
    assert (found.cast_s, found.range_m, found.cooldown_s) == (0.5, 15, 4)
    assert (found.channel_s, found.has_channel) == (None, False)
    assert find_tooltip(drawn.frame) == ClientRect(LEFT, TOP, 360, 307) == found.rect


def test_a_channelled_skill_has_a_line_more() -> None:
    found = box("15%", "0秒", "7秒", "0米", "30秒").read()
    assert (found.energy, found.energy_is_percent) == (15, True)
    assert (found.cast_s, found.channel_s, found.range_m, found.cooldown_s) == (0, 7, 0, 30)
    assert found.has_channel is True


def test_of_an_unseen_number_of_lines_only_the_ends_are_known() -> None:
    found = box("13", "1秒", "2秒", "3秒", "15米", "4秒").read()
    assert (found.energy, found.cooldown_s) == (13, 4)
    assert (found.cast_s, found.channel_s, found.range_m, found.has_channel) == (None,) * 4


def test_a_figure_with_the_wrong_unit_is_unknown() -> None:
    found = box("13秒", "0.5米", "15", "4分").read()
    assert (found.energy, found.cast_s, found.range_m, found.cooldown_s) == (None,) * 4


def test_name_kinds_and_effect() -> None:
    drawn = box("13", "0.5秒", "15米", "4秒")
    drawn.text(14, TOP + 16, "烈火 燎原")
    drawn.text(30, TOP + 50, "治疗增益")
    drawn.text(14, TOP + 82, "第一行，")
    drawn.text(14, TOP + 82 + 45, "第三行。")  # the second line is empty
    found = drawn.read()
    assert found.name == "烈火燎原"
    assert found.kinds == ("治疗", "增益")
    assert found.effect == "第一行，第三行。"


def test_a_box_cut_by_the_top_of_the_picture_has_no_name() -> None:
    drawn = box("13", "0.5秒", "15米", "4秒")
    drawn.pixels[:TOP, LEFT : LEFT + 360, :3] = DARK + 40  # a bright panel behind the box
    drawn.text(30, TOP + 50, "治疗")
    found = drawn.read()
    assert (found.name, found.kinds, found.effect) == (None, (), None)
    assert (found.energy, found.cooldown_s) == (13, 4)


def test_a_passive_skills_box_has_no_figures() -> None:
    drawn = Drawn(713, top=639)
    drawn.text(14, 655, "精力充沛")
    drawn.text(14, 684, "每一次普通攻击为你回复3能量。")
    found = drawn.read()
    assert found.rect == ClientRect(LEFT, 639, 360, 74)
    assert (found.name, found.effect) == ("精力充沛", "每一次普通攻击为你回复3能量。")
    assert (found.energy, found.cooldown_s, found.has_channel) == (None, None, None)


def test_a_bright_gap_or_an_open_end_is_no_box() -> None:
    drawn = Drawn(713, top=639)
    drawn.pixels[639:713, LEFT + 100 : LEFT + 130, :3] = SAND
    assert find_tooltip(drawn.frame) is None


def test_no_box() -> None:
    frame = make_frame(1, 1, GEOMETRY)
    assert find_tooltip(frame) is None
    assert read_tooltip(frame, FakeTextRecognizer()) is None


def test_other_picture_sizes_are_not_read() -> None:
    small = GEOMETRY.model_copy(update={"width": 1280, "height": 720})
    assert find_tooltip(make_frame(1, 1, small)) is None


class Unsure(FakeTextRecognizer):
    confidence = MIN_CONFIDENCE

    def recognize(self, image: BgrImage) -> RecognizedText:
        return reading("4秒", self.confidence)


@pytest.mark.parametrize(("confidence", "text"), [(MIN_CONFIDENCE, "4秒"), (0.69, None)])
def test_an_uncertain_text_is_unknown(confidence: float, text: str | None) -> None:
    line = np.full((22, 88), DARK, dtype=np.uint8)
    line[6:16, 10:30] = INK
    recognizer = Unsure()
    recognizer.confidence = confidence
    assert read_text(line, recognizer, bright=True) == text


def test_an_empty_line_is_not_handed_to_the_recogniser() -> None:
    recognizer = FakeTextRecognizer()
    assert read_text(np.full((22, 88), DARK, dtype=np.uint8), recognizer, bright=True) is None
    assert recognizer.seen == []
