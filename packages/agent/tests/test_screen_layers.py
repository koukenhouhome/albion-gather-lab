"""The client and game layers on synthetic frames (Issue #45, criterion 3).

Each test paints only the interface pieces a state needs onto a black 1920x1080 frame, in the
colours measured on real frames; the real frames themselves are checked in
`test_screen_layers_real.py`, which needs the local dataset.
"""

import numpy as np
import pytest

from agl_agent.state import (
    CHARACTER_SELECT,
    ENGAGED,
    GAME_TREE,
    GATHERING,
    IN_GAME,
    LOADING,
    LOGIN,
    OCCLUDED,
    OPERABLE,
    VISIBLE,
    Scene,
)
from agl_agent.state.screen import Feature
from agl_io.capture import Frame, Pixels
from agl_io.testing import GAME_PID, GEOMETRY, HWND, FakeSystem, FakeWindow, make_frame
from agl_io.window import ALBION_EXE, Rect, probe_game

# BGR colours taken from real frames.
BEIGE = (170, 205, 230)  # name plates, inventory parchment, map search box
DEEP_RED = (20, 20, 110)  # login and character banners
MENU_GREY = (45, 45, 45)  # Esc menu
RAIL = (225, 225, 225)  # top edge of the gathering bar's rail
GROUND = (60, 110, 170)  # sandy ground in daylight
MAP_INK = (33, 55, 84)  # compass letters of the zone map
MAP_PAPER = (107, 158, 203)  # parchment edge of the zone map
DIMMED_PLATE = (85, 102, 115)  # the name plate under the zone map's shade


def blank(colour: tuple[int, int, int] = (0, 0, 0)) -> Pixels:
    image = np.zeros((GEOMETRY.height, GEOMETRY.width, 4), dtype=np.uint8)
    image[..., :3] = colour
    image[..., 3] = 255
    return image


def paint(image: Pixels, x: int, y: int, w: int, h: int, colour: tuple[int, int, int]) -> None:
    image[y : y + h, x : x + w, :3] = colour


def hud(image: Pixels) -> None:
    paint(image, 90, 20, 100, 20, BEIGE)


def classify(image: Pixels) -> tuple[str, ...]:
    frame = make_frame(1, 1, GEOMETRY, image)
    system = FakeSystem(
        processes={GAME_PID: ALBION_EXE},
        windows={HWND: FakeWindow(pid=GAME_PID, client=Rect(-1920, 696, 0, 1776))},
        foreground=HWND,
    )
    return GAME_TREE.classify(Scene(probe=probe_game(system), frame=frame), frame.meta.ref).states


def in_game() -> Pixels:
    image = blank(GROUND)
    hud(image)
    return image


def test_login() -> None:
    image = blank()
    paint(image, 780, 0, 380, 820, DEEP_RED)
    assert classify(image) == (VISIBLE, LOGIN)


def test_character_select() -> None:
    image = blank(GROUND)
    paint(image, 10, 0, 380, 1040, DEEP_RED)
    assert classify(image) == (VISIBLE, CHARACTER_SELECT)


def test_loading_has_black_bars_round_the_artwork() -> None:
    image = blank()
    paint(image, 0, 130, 1920, 820, GROUND)
    assert classify(image) == (VISIBLE, LOADING)


def test_an_all_black_transition_is_unknown() -> None:
    assert classify(blank()) == (VISIBLE,)


def test_operable_is_the_hud_without_anything_else() -> None:
    assert classify(in_game()) == (VISIBLE, IN_GAME, OPERABLE)


def test_gathering_shows_the_bar_rail() -> None:
    image = in_game()
    paint(image, 880, 829, 200, 3, RAIL)
    assert classify(image) == (VISIBLE, IN_GAME, GATHERING)


@pytest.mark.parametrize(
    "panel",
    [(1712, 18, 140, 20, BEIGE), (1540, 70, 370, 915, BEIGE), (1722, 45, 188, 137, MENU_GREY)],
    ids=["map", "inventory", "esc-menu"],
)
def test_a_panel_or_menu_occludes(panel: tuple[int, int, int, int, tuple[int, int, int]]) -> None:
    image = in_game()
    paint(image, *panel)
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


def test_the_map_hides_the_hud_but_is_still_in_game() -> None:
    image = blank(GROUND)
    paint(image, 1712, 18, 140, 20, BEIGE)
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


COMPASS = {"N": (940, 270, 40, 42), "W": (476, 596, 54, 40), "E": (1400, 596, 36, 40)}
COMPASS["S"] = (940, 916, 40, 42)


def zone_map(letters: str = "NWES") -> Pixels:
    """The zone map (key N): the scene and the name plate dimmed, ink letters on parchment."""
    image = blank((30, 55, 85))
    paint(image, 90, 20, 100, 20, DIMMED_PLATE)
    for letter in letters:
        x, y, w, h = COMPASS[letter]
        paint(image, x, y, w, h, MAP_PAPER)
        paint(image, x + 5, y + 5, w * 2 // 5, h - 10, MAP_INK)
    return image


def test_the_zone_map_dims_the_hud_but_is_still_in_game() -> None:
    assert classify(zone_map()) == (VISIBLE, IN_GAME, OCCLUDED)


def test_three_compass_letters_are_enough() -> None:
    assert classify(zone_map("NWE")) == (VISIBLE, IN_GAME, OCCLUDED)


def test_two_compass_letters_are_not() -> None:
    assert classify(zone_map("NS")) == (VISIBLE,)


def test_letters_need_their_parchment() -> None:
    image = blank(GROUND)
    for x, y, w, h in COMPASS.values():
        paint(image, x, y, w, h, MAP_INK)  # dark rock or shade where the letters would be
    assert classify(image) == (VISIBLE,)


def test_a_zone_map_over_dimmed_red_ground_is_not_character_select() -> None:
    image = zone_map()
    paint(image, 40, 470, 320, 290, DEEP_RED)  # 76% of the banner rectangle, as in Steppe Cross
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


def test_the_zone_map_over_the_hud_is_occluded() -> None:
    image = zone_map()
    hud(image)
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


def test_a_target_frame_means_engaged() -> None:
    image = in_game()
    paint(image, 335, 20, 110, 20, BEIGE)
    assert classify(image) == (VISIBLE, IN_GAME, ENGAGED)


@pytest.mark.parametrize(
    "extra",
    [(880, 829, 200, 3, RAIL), (1540, 70, 370, 915, BEIGE)],
    ids=["while-gathering", "with-a-panel-open"],
)
def test_a_target_frame_wins(extra: tuple[int, int, int, int, tuple[int, int, int]]) -> None:
    image = in_game()
    paint(image, *extra)
    paint(image, 335, 20, 110, 20, BEIGE)
    assert classify(image) == (VISIBLE, IN_GAME, ENGAGED)


def test_a_full_bag_is_still_occluded() -> None:
    image = in_game()
    paint(image, 1540, 70, 370, 915, BEIGE)
    paint(image, 1550, 500, 300, 440, (40, 60, 50))  # item icons fill every slot
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


def test_gathering_with_a_panel_open_is_unknown() -> None:
    image = in_game()
    paint(image, 880, 829, 200, 3, RAIL)
    paint(image, 1540, 70, 370, 915, BEIGE)
    assert classify(image) == (VISIBLE, IN_GAME)


def test_the_scene_alone_is_unknown() -> None:
    assert classify(blank(GROUND)) == (VISIBLE,)


def test_another_client_size_is_not_judged() -> None:
    small = np.zeros((720, 1280, 4), dtype=np.uint8)
    geometry = GEOMETRY.model_copy(update={"width": 1280, "height": 720})
    frame: Frame = make_frame(1, 1, geometry, small)
    system = FakeSystem(
        processes={GAME_PID: ALBION_EXE},
        windows={HWND: FakeWindow(pid=GAME_PID, client=Rect(-1920, 696, -640, 1416))},
        foreground=HWND,
    )
    result = GAME_TREE.classify(Scene(probe=probe_game(system), frame=frame), frame.meta.ref)
    assert result.states == (VISIBLE,)
    assert all(
        r.value == {"client_size": [1280, 720], "calibrated": False}
        for r in result.elements
        if r.source.detector == "ui_colour"
    )


def test_picture_elements_name_the_frame_they_looked_at() -> None:
    frame = make_frame(42, 1, GEOMETRY, in_game())
    system = FakeSystem(
        processes={GAME_PID: ALBION_EXE},
        windows={HWND: FakeWindow(pid=GAME_PID, client=Rect(-1920, 696, 0, 1776))},
        foreground=HWND,
    )
    result = GAME_TREE.classify(Scene(probe=probe_game(system), frame=frame), frame.meta.ref)
    picture = [r for r in result.elements if r.source.detector == "ui_colour"]
    assert picture
    assert all(r.source.frame == frame.meta.ref for r in picture)
    assert all(0.5 <= r.confidence <= 1.0 for r in picture)


def test_certainty_is_one_half_at_the_threshold_and_one_at_the_ends() -> None:
    feature = Feature("f", lambda _: 0.0, threshold=0.5, absent=0.1, present=0.9)
    assert feature.certainty(0.5) == 0.5
    assert feature.certainty(0.9) == 1.0
    assert feature.certainty(0.1) == 1.0
    assert feature.certainty(0.3) == 0.75
    assert feature.holds(0.5)
    assert not feature.holds(0.49)
