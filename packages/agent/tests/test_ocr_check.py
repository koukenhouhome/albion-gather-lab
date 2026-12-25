"""Reading a name several ways (Issue #127): what makes a reading sure."""

from collections.abc import Callable

import numpy as np
import pytest

from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr import TARGET_NAME_RECT, blank_plate, check_name
from agl_agent.ocr.testing import FakeTextRecognizer
from agl_io.capture import Pixels


def plate(characters: int, left: int | None = None) -> Pixels:
    """A name plate with so many boxes, each as wide as a Chinese character."""
    picture = blank_plate()
    start = (picture.shape[1] - 16 * characters + 3) // 2 if left is None else left
    for index in range(characters):
        x = start + 16 * index
        picture[4:18, max(0, x) : x + 13] = 100
    return picture


def always(text: str) -> Callable[[BgrImage], str]:
    return lambda _: text


def test_nine_positions_are_read_and_all_have_the_size_the_model_was_tried_with() -> None:
    recognizer = FakeTextRecognizer(read=always("偷猎者"))
    name = check_name(recognizer, plate(3))
    assert name.sure
    assert (name.text, name.confidence, name.model) == ("偷猎者", 0.99, "fake_ocr")
    size = (TARGET_NAME_RECT.height, TARGET_NAME_RECT.width, 3)
    assert [image.shape for image in recognizer.seen] == [size] * 9
    assert len({image.tobytes() for image in recognizer.seen}) == 9


def test_one_other_reading_makes_it_unsteady() -> None:
    texts = iter(["黑斑羚"] * 8 + ["黑斑铃"])
    name = check_name(FakeTextRecognizer(read=lambda _: next(texts)), plate(3))
    assert name.text == "黑斑羚"
    assert (name.steady, name.fits, name.sure) == (False, True, False)


@pytest.mark.parametrize(
    ("text", "picture", "fits"),
    [
        ("瘦削的拾荒者", plate(6), True),
        ("纵者", plate(3), False),  # a missed character; its confidence was 0.97 (#136)
        ("纵火火者", plate(3), False),
        ("偷猎者", plate(0), False),
        ("一二三四五六七", plate(8, left=-5), False),  # it runs out of the picture
        ("SampleHero", plate(6), None),  # letters are not equally wide
        ("", plate(3), None),
    ],
)
def test_the_width_of_the_ink_says_how_many_characters_there_are(
    text: str, picture: Pixels, fits: bool | None
) -> None:
    name = check_name(FakeTextRecognizer(read=always(text)), picture)
    assert name.fits is fits
    assert name.sure is (fits is True)


PAPER = (174, 204, 233)
"""The plate's own colour in the middle."""


@pytest.mark.parametrize("colour", [(40, 40, 45), (120, 120, 120), PAPER, (240, 240, 240)])
@pytest.mark.parametrize("hidden", [slice(52, None), slice(0, 56)])
def test_what_is_left_of_a_covered_name_is_not_a_name(
    colour: tuple[int, int, int], hidden: slice
) -> None:
    """Half of a six-character name reads the same at every position and is as wide as three."""
    picture = plate(6)
    picture[:, hidden] = colour
    name = check_name(FakeTextRecognizer(read=always("瘦削的")), picture)
    assert name.steady
    assert not name.sure


def test_a_name_away_from_the_middle_is_not_whole() -> None:
    picture = plate(5, left=8)  # the first five of six, nothing else to be seen
    assert not check_name(FakeTextRecognizer(read=always("瘦削的拾荒")), picture).sure


def test_a_picture_without_a_margin_is_refused() -> None:
    with pytest.raises(ValueError, match="margin"):
        check_name(FakeTextRecognizer(), np.zeros((4, 50, 3), dtype=np.uint8))
