"""The health bar above the target (Issue #231). `data/health_bars.png` holds seven pieces of 130x40
px from the game: the selected target, another creature in the same fight, a target in red evening
light, one with a quarter of its health left, the player's own name plate, a panel and
a target whose dark body touches its bar."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from agl_agent.state.combat.target_bar import health_bars, selected_bar
from agl_contracts import ClientPoint

SELECTED, OTHER, EVENING, HURT, OWN_PLATE, PANEL, DARK_BODY = range(7)


def picture(*pieces: tuple[int, int, int]) -> NDArray[np.uint8]:
    """A client area of sand with these pieces (which, x, y) in it."""
    sheet = cv2.imread(str(Path(__file__).with_name("data") / "health_bars.png"))
    assert sheet is not None
    image = np.zeros((1080, 1920, 4), dtype=np.uint8)
    image[...] = (90, 160, 250, 255)
    for which, x, y in pieces:
        image[y : y + 40, x : x + 130, :3] = sheet[which * 40 : which * 40 + 40]
    return image


@pytest.mark.parametrize("which", [SELECTED, EVENING, HURT])
def test_the_selected_targets_bar_is_found(which: int) -> None:
    bar = selected_bar(picture((which, 700, 300)))
    assert bar is not None
    assert abs(bar.x - 718) <= 4
    assert abs(bar.y - 317) <= 1


def test_a_dark_body_behind_the_bar_does_not_make_two_of_it() -> None:
    image = picture((DARK_BODY, 700, 300))
    assert len(health_bars(image)) == 1
    bar = selected_bar(image)
    assert bar is not None
    assert abs(bar.x - 718) <= 4


def test_how_much_is_left_shows_in_the_filling() -> None:
    hurt, full = sorted(bar.filled for bar in health_bars(picture((0, 300, 200), (3, 900, 600))))
    assert full > 0.85
    assert 0.15 < hurt < 0.35


def test_the_selected_one_is_told_from_another_in_the_same_fight() -> None:
    image = picture((OTHER, 900, 200), (SELECTED, 600, 400))
    assert len(health_bars(image)) == 2
    bar = selected_bar(image)
    assert bar is not None
    assert bar.y > 400


@pytest.mark.parametrize("which", [OWN_PLATE, PANEL])
def test_the_own_name_plate_and_a_panel_are_no_bars(which: int) -> None:
    assert health_bars(picture((which, 900, 350))) == ()


def test_without_a_selected_bar_or_with_two_there_is_no_target() -> None:
    assert selected_bar(picture()) is None
    assert selected_bar(picture((OTHER, 900, 300))) is None
    assert selected_bar(picture((SELECTED, 900, 300), (EVENING, 500, 500))) is None


def test_the_target_frame_at_the_top_is_not_searched() -> None:
    assert health_bars(picture((SELECTED, 300, 40))) == ()


def test_the_feet_are_below_the_middle_of_the_bar() -> None:
    bar = selected_bar(picture((SELECTED, 700, 300)))
    assert bar is not None
    assert bar.feet == ClientPoint(x=bar.x + 45, y=bar.y + 95)


@pytest.mark.parametrize("shade", [0, 60, 255])
def test_a_plain_picture_has_none(shade: int) -> None:
    assert health_bars(np.full((1080, 1920, 4), shade, dtype=np.uint8)) == ()
