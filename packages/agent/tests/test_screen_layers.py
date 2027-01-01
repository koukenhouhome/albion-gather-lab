"""The client and game layers on synthetic frames (Issue #45, criterion 3).

Each test paints only the interface pieces a state needs onto a black 1920x1080 frame, in the
colours measured on real frames; the real frames themselves are checked in
`test_screen_layers_real.py`, which needs the local dataset.
"""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pytest

from agl_agent.state import (
    CHANNELING,
    CHARACTER_SELECT,
    ENGAGED,
    FIGHTING,
    GAME_TREE,
    GATHERING,
    IN_GAME,
    LOADING,
    LOGIN,
    OCCLUDED,
    OPERABLE,
    SELECTED,
    VISIBLE,
    Scene,
    screen,
)
from agl_agent.state.feature import Feature
from agl_io.capture import Frame, Pixels
from agl_io.testing import GAME_PID, GEOMETRY, HWND, FakeSystem, FakeWindow, make_frame
from agl_io.window import ALBION_EXE, Rect, probe_game

# BGR colours taken from real frames.
BEIGE = (170, 205, 230)  # name plates, inventory parchment, the map's search box
DEEP_RED = (0, 11, 46)  # login and character banners, the exact paint
DIMMED_ROCK = (18, 30, 68)  # sunlit red rock behind the reconnect overlay (Issue #220)
MENU_GREY = (45, 45, 45)  # Esc menu
SHADED_ROCK = (73, 52, 59)  # purple rock in the shade, as dark and grey as the Esc menu
RAIL = (225, 225, 225)  # top edge of the gathering bar's rail
GROUND = (60, 110, 170)  # sandy ground in daylight
NAME_INK = (75, 100, 125)  # the letters on a name plate
BAR_EDGE = (45, 45, 45)  # the dark line between the target plate and its health bar
HEALTH_RED = (45, 70, 210)  # the health bar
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


def target_plate(image: Pixels, *, name_width: int = 40) -> None:
    """The target frame's name plate, a name of `name_width` pixels on it, and the top of the
    health bar below: its dark edge, then the bar."""
    paint(image, 335, 18, 122, 26, BEIGE)
    left = 395 - name_width // 2
    for x in range(left, left + name_width, 4):  # strokes cover half of the name's width
        paint(image, x, 25, 2, 12, NAME_INK)
    paint(image, 335, 44, 122, 1, BAR_EDGE)
    paint(image, 335, 45, 122, 12, HEALTH_RED)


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


_TIN_PICTURE = cv2.imread(str(Path(screen.__file__).with_name("gather_icon_tin.png")))
assert _TIN_PICTURE is not None
TIN = np.asarray(_TIN_PICTURE, dtype=np.uint8)  # the tin reference, read as BGR


def cast_bar(image: Pixels, *, tin: bool) -> None:
    """The cast bar's rail, with the tin icon left of it or something else there."""
    paint(image, 880, 829, 200, 3, RAIL)
    if tin:
        image[822:864, 822:872, :3] = TIN


def test_gathering_shows_the_bar_with_a_gathering_icon() -> None:
    image = in_game()
    cast_bar(image, tin=True)
    assert classify(image) == (VISIBLE, IN_GAME, GATHERING)


def test_a_bar_without_a_gathering_icon_is_channeling() -> None:
    # Summoning a mount, standing up after a respawn or casting a spell (#69).
    image = in_game()
    cast_bar(image, tin=False)
    assert classify(image) == (VISIBLE, IN_GAME, CHANNELING)


def test_another_icon_on_the_bar_is_channeling() -> None:
    image = in_game()
    cast_bar(image, tin=False)
    image[822:864, 822:872, :3] = np.flipud(TIN)  # an icon of another shape
    assert classify(image) == (VISIBLE, IN_GAME, CHANNELING)


def test_the_tin_icon_without_the_bar_is_operable() -> None:
    image = in_game()
    image[822:864, 822:872, :3] = TIN
    assert classify(image) == (VISIBLE, IN_GAME, OPERABLE)


def reference(name: str) -> Pixels:
    """A reference picture shipped with the package, read as BGR."""
    picture = cv2.imread(str(Path(screen.__file__).with_name(name)))
    assert picture is not None
    return np.asarray(picture, dtype=np.uint8)


def nothing(image: Pixels) -> None:
    """Leaves the picture as it is."""


def inventory(image: Pixels, dx: int = 0, dy: int = 0) -> None:
    """The open inventory, moved by (dx, dy)."""
    paint(image, 1540 + dx, 70 + dy, 370, 915, BEIGE)
    image[110 + dy : 142 + dy, 1632 + dx : 1686 + dx, :3] = reference("inventory_title.png")


def test_the_world_map_occludes() -> None:
    image = in_game()
    image[24:66, 24:78, :3] = reference("world_map_globe.png")
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


@pytest.mark.parametrize(("dx", "dy"), [(0, 0), (-15, -23)], ids=["open", "overshoot"])
def test_the_inventory_occludes_from_the_moment_it_opens(dx: int, dy: int) -> None:
    image = in_game()
    inventory(image, dx, dy)
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


def left_panel(image: Pixels) -> None:
    """A panel on the left: parchment over the HUD, and its close button."""
    paint(image, 10, 10, 388, 980, BEIGE)
    image[18:46, 359:387, :3] = reference("left_panel_close.png")


def test_a_panel_on_the_left_occludes_and_its_parchment_is_no_name_plate() -> None:
    image = in_game()
    left_panel(image)
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)
    frame = make_frame(1, 1, GEOMETRY, image)
    assert not screen.NAME_PLATE.holds(screen.NAME_PLATE.measure(frame))


def test_parchment_without_the_close_button_is_not_a_panel() -> None:
    image = in_game()
    paint(image, 10, 10, 388, 980, BEIGE)  # sand
    assert classify(image) == (VISIBLE, IN_GAME, OPERABLE)


def test_sand_is_neither_the_inventory_nor_the_map() -> None:
    # It has the colour of parchment and of the map's search box (#70).
    image = in_game()
    paint(image, 1540, 10, 370, 975, BEIGE)
    assert classify(image) == (VISIBLE, IN_GAME, OPERABLE)


def esc_reference(name: str) -> Pixels:
    """One of the Esc menu's reference pictures, read as BGR."""
    picture = cv2.imread(str(Path(screen.__file__).with_name(f"esc_menu_{name}.png")))
    assert picture is not None
    return np.asarray(picture, dtype=np.uint8)


@pytest.mark.parametrize(
    ("width", "height"), [(188, 137), (153, 112), (197, 145)], ids=["open", "growing", "overshoot"]
)
def test_the_esc_menu_occludes_from_the_moment_it_opens(width: int, height: int) -> None:
    # It grows out of the gear button (#169): the box changes its size, the arrow stays.
    image = in_game()
    paint(image, 1910 - width, 45, width, height, MENU_GREY)
    image[43:59, 1880:1908, :3] = esc_reference("arrow")
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


@pytest.mark.parametrize(
    ("quit_line", "state"), [(True, OCCLUDED), (False, OPERABLE)], ids=["both-lines", "one-line"]
)
def test_the_esc_menu_with_its_arrow_covered_is_told_by_two_lines(
    quit_line: bool, state: str
) -> None:
    image = in_game()
    paint(image, 1722, 45, 188, 137, MENU_GREY)
    image[106:120, 1737:1792, :3] = esc_reference("support")
    if quit_line:
        image[156:171, 1737:1792, :3] = esc_reference("quit")
    assert classify(image) == (VISIBLE, IN_GAME, state)


@pytest.mark.parametrize("colour", [SHADED_ROCK, MENU_GREY], ids=["shaded-rock", "menu-grey"])
def test_a_dark_scene_is_not_the_esc_menu(colour: tuple[int, int, int]) -> None:
    # A shaded rock wall in recordings/i142/s27-06 (#169).
    image = in_game()
    paint(image, 1500, 0, 420, 400, colour)
    assert classify(image) == (VISIBLE, IN_GAME, OPERABLE)


def test_the_map_hides_the_hud_but_is_still_in_game() -> None:
    image = blank(GROUND)
    image[24:66, 24:78, :3] = reference("world_map_globe.png")
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


_BUTTONS_PICTURE = cv2.imread(str(Path(screen.__file__).with_name("region_map_buttons.png")))
assert _BUTTONS_PICTURE is not None
BUTTONS = np.asarray(_BUTTONS_PICTURE, dtype=np.uint8)  # the reference, read as BGR
GOLD = (40, 170, 220)  # the gold of the buttons' icons, also on sand and loading artwork


def zone_map(*, plate: tuple[int, int, int] = DIMMED_PLATE) -> Pixels:
    """The zone map (key N): the scene and the name plate dimmed, the button column on the right.

    The diamond itself is left out: it moves with the map's drag and zoom, the column does not."""
    image = blank((30, 55, 85))
    paint(image, 90, 20, 100, 20, plate)
    image[488:648, 1860:1918, :3] = BUTTONS
    return image


def test_the_zone_map_dims_the_hud_but_is_still_in_game() -> None:
    assert classify(zone_map()) == (VISIBLE, IN_GAME, OCCLUDED)


def test_the_button_column_lingering_after_the_map_closed_is_not_the_map() -> None:
    # The name plate is back while the column is still drawn for a frame or two.
    assert classify(zone_map(plate=BEIGE)) == (VISIBLE, IN_GAME, OPERABLE)


def test_gold_where_the_buttons_would_be_is_not_the_map() -> None:
    image = blank((30, 55, 85))
    paint(image, 90, 20, 100, 20, DIMMED_PLATE)
    for y in (500, 548, 596):
        paint(image, 1872, y, 34, 34, GOLD)  # sand or artwork of the same colour, no button shape
    assert classify(image) == (VISIBLE,)


def test_dimmed_red_rock_while_reconnecting_is_unknown() -> None:
    """Whether it fills the place of the character banner or of the login banner."""
    image = blank((30, 40, 40))
    paint(image, 0, 300, 1200, 600, DIMMED_ROCK)
    assert classify(image) == ("visible",)


def test_a_zone_map_over_dimmed_red_ground_is_not_character_select() -> None:
    image = zone_map()
    paint(image, 40, 470, 320, 290, DEEP_RED)  # 76% of the banner rectangle, as in Steppe Cross
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


def test_a_zoomed_zone_map_over_the_target_plate_is_not_engaged() -> None:
    # Zoomed in and dragged, the map's light paper reached the target plate's rectangle (workbench
    # run 20261222-204429-9eaa frame 74879); the HUD above it stays dimmed.
    image = zone_map()
    paint(image, 330, 15, 130, 30, BEIGE)
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


@pytest.mark.parametrize("name_width", [0, 28, 100], ids=["no-name", "short-name", "long-name"])
def test_a_target_frame_means_engaged(name_width: int) -> None:
    image = in_game()
    target_plate(image, name_width=name_width)
    assert classify(image) == (VISIBLE, IN_GAME, ENGAGED, SELECTED)


def test_an_empty_health_bar_is_still_a_target_frame() -> None:
    image = in_game()
    target_plate(image)
    paint(image, 335, 46, 122, 11, (150, 150, 150))
    assert classify(image) == (VISIBLE, IN_GAME, ENGAGED, SELECTED)


def test_ground_of_the_plates_colour_is_not_a_target_frame() -> None:
    # Sunlit sand in Prospector's Hope, recordings/i106/s22-01 (#126).
    image = in_game()
    paint(image, 250, 0, 300, 120, BEIGE)
    assert classify(image) == (VISIBLE, IN_GAME, OPERABLE)


def test_a_rock_edge_across_sunlit_sand_is_not_a_target_frame() -> None:
    # In s22-01 a rock's slanted edge crosses the sand; here it runs through the plate's lower edge
    # and leaves most of the plate's rectangle in the sand's colour.
    image = in_game()
    paint(image, 250, 0, 300, 120, BEIGE)
    corners = np.array([[250, 10], [470, 60], [250, 60]], dtype=np.int32)
    image[..., :3] = cv2.fillPoly(np.ascontiguousarray(image[..., :3]), [corners], (60, 70, 110))
    assert classify(image) == (VISIBLE, IN_GAME, OPERABLE)


@pytest.mark.parametrize(
    "extra",
    [partial(cast_bar, tin=False), inventory],
    ids=["while-casting", "with-a-panel-open"],
)
def test_a_target_frame_wins(extra: Callable[[Pixels], None]) -> None:
    image = in_game()
    extra(image)
    target_plate(image)
    assert classify(image) == (VISIBLE, IN_GAME, ENGAGED, SELECTED)


# --- the combat glow (#134) --------------------------------------------------------------------

RIM = (120, 115, 110)  # the metal rim of the portrait
AVATAR = (140, 120, 110)
GLOW = (40, 120, 240)  # the orange glow at its rim


def portrait(image: Pixels, *, glow: bool) -> None:
    """The player's portrait: the picture, the ring where the glow is, and the metal rim."""
    y, x = np.ogrid[: image.shape[0], : image.shape[1]]
    distance = np.hypot(x - 45, y - 44)
    image[distance < 36, :3] = RIM
    image[distance < 31, :3] = GLOW if glow else AVATAR
    image[distance < 25, :3] = AVATAR


def test_a_target_frame_without_the_glow_is_only_selected() -> None:
    image = in_game()
    portrait(image, glow=False)
    target_plate(image)
    assert classify(image) == (VISIBLE, IN_GAME, ENGAGED, SELECTED)


def test_the_glow_with_a_target_frame_is_a_fight() -> None:
    image = in_game()
    portrait(image, glow=True)
    target_plate(image)
    assert classify(image) == (VISIBLE, IN_GAME, ENGAGED, FIGHTING)


@pytest.mark.parametrize(
    "extra",
    [nothing, partial(cast_bar, tin=False), inventory],
    ids=["nothing-else", "while-casting", "with-a-panel-open"],
)
def test_the_glow_without_a_target_frame_is_a_fight(extra: Callable[[Pixels], None]) -> None:
    # recordings/i60/s11-01 frame 2510: a spell's cast bar, the glow, and no target frame.
    image = in_game()
    portrait(image, glow=True)
    extra(image)
    assert classify(image) == (VISIBLE, IN_GAME, ENGAGED, FIGHTING)


def test_sand_where_the_portrait_is_not_drawn_yet_is_no_glow() -> None:
    # Just after a loading screen the name plate is up before the portrait
    # (recordings/i60/s14-04 frames 433 and 493): the ring shows sand as orange as the glow.
    image = blank(GLOW)
    hud(image)
    assert classify(image) == (VISIBLE, IN_GAME, OPERABLE)


def test_the_glow_does_not_count_without_the_name_plate() -> None:
    image = zone_map()
    portrait(image, glow=True)
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


def test_a_full_bag_is_still_occluded() -> None:
    image = in_game()
    inventory(image)
    paint(image, 1550, 500, 300, 440, (40, 60, 50))  # item icons fill every slot
    assert classify(image) == (VISIBLE, IN_GAME, OCCLUDED)


@pytest.mark.parametrize("tin", [True, False], ids=["gathering", "channeling"])
def test_a_bar_with_a_panel_open_is_unknown(tin: bool) -> None:
    image = in_game()
    cast_bar(image, tin=tin)
    inventory(image)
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
    feature = Feature("f", (), lambda _: 0.0, threshold=0.5, absent=0.1, present=0.9)
    assert feature.certainty(0.5) == 0.5
    assert feature.certainty(0.9) == 1.0
    assert feature.certainty(0.1) == 1.0
    assert feature.certainty(0.3) == 0.75
    assert feature.holds(0.5)
    assert not feature.holds(0.49)
