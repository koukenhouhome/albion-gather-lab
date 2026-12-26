"""The terrain map on made-up scenes (Issue #166): flat ground with boxes on it, drawn as the
game's fixed camera would show them from two places."""

import math
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from agl_agent.click_area import clickable
from agl_agent.motion import Shift, WorldPoint
from agl_agent.terrain import (
    CELL_PX,
    Blocked,
    Chart,
    Ground,
    NoRoute,
    Reason,
    Relief,
    Route,
    Source,
    TerrainMapper,
    Unusable,
    plan_route,
)
from agl_agent.terrain.camera import CHARACTER, nearness, to_client, to_ground
from agl_agent.terrain.chart import (
    FINE_PX,
    FINE_SIZE,
    KEEP_S,
    KEY_FRAMES,
    MAX_MISSES,
    OBSTACLE_CELLS,
)
from agl_agent.terrain.evaluate import frames_for, load_labels, patch
from agl_agent.terrain.outline import (
    WAY_REACH,
    closed_regions,
    ore_outline,
    raised_regions,
    walked_regions,
)
from agl_agent.terrain.relief import (
    CHARACTER_AREA,
    NO_HUD,
    TERRAIN,
    TERRAIN_MOUNTED,
    TERRAIN_NO_PLATE,
    View,
    measure,
    shrink,
)

type Pixels = NDArray[np.uint8]
type Box = tuple[float, float, float, float, float]
"""(x1, y1, x2, y2, height) in world pixels; the height is a share of the camera's."""

WORLD = 2400
"""World pixels each way that have a texture."""


def _texture(seed: int, tint: tuple[int, int, int]) -> Pixels:
    rng = np.random.default_rng(seed)
    grain = np.zeros((WORLD, WORLD), np.float32)
    for size, strength in ((WORLD // 4, 25.0), (WORLD // 12, 35.0), (WORLD // 40, 30.0)):
        noise = rng.normal(0, strength, (size, size)).astype(np.float32)
        grain += cv2.resize(noise, (WORLD, WORLD), interpolation=cv2.INTER_CUBIC)
    return np.clip(grain[..., None] + np.array(tint, np.float32), 0, 255).astype(np.uint8)


SAND = _texture(1, (90, 150, 190))
ROCK = _texture(2, (150, 110, 110))


def _client() -> NDArray[np.float64]:
    y, x = np.mgrid[0:1080:3, 0:1920:3].astype(np.float64)
    return np.dstack([x, y]) + 1


def draw(
    at: tuple[float, float],
    boxes: tuple[Box, ...] = (),
    mob: float | None = None,
    *,
    ground: float = 0.0,
) -> Pixels:
    """The frame when the character stands `at`: every pixel looks up the texture its ray hits.

    A top `h` high shows where the ground 1/(1-h) times as far from the camera's foot does, so it
    moves 1/(1-h) times as far; the camera's foot is far below the picture. `mob` draws a rock
    that is `mob` world pixels to the right of (150, 150), level with the ground. The ground, and
    the boxes on it, are `ground` higher than the character stands, as from a ramp (Issue #190).
    """
    world = to_ground(_client()) + np.array(at)
    foot = np.array([at[0], at[1] + 900.0])
    frame = _look_up(SAND, foot + (world - foot) * (1 - ground))
    for x1, y1, x2, y2, height in sorted(boxes, key=lambda b: b[4]):
        top = foot + (world - foot) * (1 - ground - height)
        inside = (top[..., 0] > x1) & (top[..., 0] < x2) & (top[..., 1] > y1) & (top[..., 1] < y2)
        frame[inside] = _look_up(ROCK, top)[inside]
    if mob is not None:
        place = world - np.array([150.0 + mob, 150.0])
        inside = (np.abs(place) < 45).all(axis=-1)
        frame[inside] = _look_up(ROCK, place)[inside]
    return np.asarray(cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR), np.uint8)


def top_shows(box: Box, at: tuple[float, float]) -> NDArray[np.float64]:
    """The ground offset where the middle of a box's top shows, seen from `at` on its own ground."""
    foot = np.array([at[0], at[1] + 900.0])
    middle = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    return np.asarray(foot + (middle - foot) / (1 - box[4]) - np.array(at), np.float64)


def _look_up(texture: Pixels, world: NDArray[np.float64]) -> Pixels:
    place = (world + WORLD / 2).astype(np.float32)
    found = cv2.remap(
        texture, place[..., 0], place[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )
    return np.asarray(found, np.uint8)


def view(pixels: Pixels) -> View:
    small = shrink(pixels)
    assert isinstance(small, View)
    return small


def walk(
    mapper: TerrainMapper, places: list[tuple[float, float]], boxes: tuple[Box, ...] = ()
) -> list[Relief | Unusable]:
    """Show the mapper the frames from these places, with the exact shifts."""
    seen: list[Relief | Unusable] = []
    before: tuple[float, float] | None = None
    for i, at in enumerate(places):
        shift = None if before is None else Shift(before[0] - at[0], before[1] - at[1])
        seen.append(mapper.see(draw(at, boxes), shift, i * 0.25))
        before = at
    return seen


ROCK_RIGHT: Box = (150, -120, 330, 60, 0.15)
STEPS = [(0.0, 0.0), (30.0, 0.0), (60.0, 0.0), (90.0, 0.0)]


@pytest.fixture(scope="module")
def walked() -> Chart:
    """The map after 90 px to the right, towards a rock."""
    mapper = TerrainMapper()
    walk(mapper, STEPS, (ROCK_RIGHT,))
    return mapper.chart()


# Camera ------------------------------------------------------------------------------------------


def test_ground_and_client_pixels_convert_back_and_forth() -> None:
    client = np.array([[960.0, 470.0], [100.0, 100.0], [1800.0, 900.0]])
    assert to_ground(client)[0] == pytest.approx([0, 0])
    assert to_client(to_ground(client)) == pytest.approx(client)
    assert nearness(client)[1] < 1 < nearness(client)[2]


def test_a_place_beyond_the_horizon_has_no_pixel() -> None:
    assert np.isnan(to_client(np.array([0.0, 5000.0]))).all()


# Two frames (criteria 1, 2 and 4) -----------------------------------------------------------------


def test_a_rock_stands_out_and_the_ground_does_not() -> None:
    relief = measure(view(draw((0, 0), (ROCK_RIGHT,))), view(draw((90, 0), (ROCK_RIGHT,))), (86, 4))
    assert isinstance(relief, Relief)
    assert relief.walk == pytest.approx((90, 0), abs=1.0)
    # The top's middle, (240, -30), from (90, 0): where its ray meets the ground.
    top = to_client(np.array([150.0, -30.0 - 0.15 * 900]) / (1 - 0.15))
    row, column = int(top[1]) // 3, int(top[0]) // 3
    assert relief.known[row, column]
    assert relief.height[row, column] == pytest.approx(0.15 / 0.85, abs=0.05)
    left = np.s_[120:200, 60:200]
    assert relief.known[left].mean() > 0.9
    assert np.abs(relief.height[left][relief.known[left]]).max() < 0.02


def test_the_hud_and_the_character_are_never_known() -> None:
    relief = measure(view(draw((0, 0))), view(draw((90, 0))), (90, 0))
    assert isinstance(relief, Relief)
    assert not relief.known[470 // 3, 960 // 3]
    assert not relief.known[~TERRAIN_NO_PLATE].any()
    assert relief.known[1040 // 3, 1400 // 3]  # ground beside the skill bar


@pytest.mark.parametrize(
    "hud",
    [
        *((45, 45), (140, 60), (211, 29), (27, 117)),  # portrait, bars, buttons
        *((1480, 27), (1893, 27), (1893, 88), (1700, 82), (1700, 150)),  # buttons, quests
        *((40, 838), (140, 950), (140, 1050)),  # chat
        *((641, 1031), (932, 1031), (1295, 1031)),  # skills
        *((1765, 925), (1640, 925), (1890, 925), (1765, 1020)),  # minimap
        *((1794, 816), (1890, 883), (1860, 991), (1765, 1050)),  # its buttons and line
        (960, 470),  # the character
    ],
)
def test_the_hud_is_no_terrain(hud: tuple[int, int]) -> None:
    x, y = hud
    assert not TERRAIN[y // 3, x // 3]


@pytest.mark.parametrize(
    "ground",
    [
        *((300, 40), (100, 120), (1450, 30), (1700, 230)),  # beside the top corners
        *((300, 950), (140, 800)),  # beside and above the chat
        *((560, 1040), (1400, 1040), (960, 980), (677, 1004), (968, 1068)),  # round the skills
        *((1620, 840), (1620, 1010), (1700, 830), (1900, 1010)),  # the minimap's corners
    ],
)
def test_the_ground_beside_the_hud_is_terrain(ground: tuple[int, int]) -> None:
    x, y = ground
    assert TERRAIN[y // 3, x // 3]


def test_the_hud_covers_a_small_part_of_the_picture() -> None:
    assert 0.8 < TERRAIN.mean() < 0.95


def test_a_mob_that_moves_across_the_walk_is_not_terrain() -> None:
    earlier, later = draw((0, 0), mob=0), draw((0, 90), mob=25)
    relief = measure(view(earlier), view(later), (0, 90))
    assert isinstance(relief, Relief)
    x, y = to_client(np.array([175.0, 60.0]))
    row, column = int(y) // 3, int(x) // 3
    assert relief.known[row - 5 : row + 6, column - 5 : column + 6].mean() < 0.2


@pytest.mark.parametrize(
    ("given", "reason"),
    [((20, 0), Reason.SHORT_WALK), ((400, 0), Reason.LONG_WALK)],
)
def test_too_short_or_long_a_walk_says_nothing(given: tuple[float, float], reason: Reason) -> None:
    result = measure(view(draw((0, 0))), view(draw(given)), given)
    assert isinstance(result, Unusable)
    assert result.reason is reason
    assert "px" in str(result)


@pytest.mark.parametrize("climb", [0.05, -0.05])
def test_a_rock_stands_out_after_a_climb_too(climb: float) -> None:
    earlier = view(draw((0, 0), (ROCK_RIGHT,), ground=climb))
    later = view(draw((90, 0), (ROCK_RIGHT,)))
    # What the odometer sees is the shift of the picture, not the walk: the camera rose as well.
    growth = climb / (1 - climb)
    shift = (90 * (1 + growth), -900 * growth)
    relief = measure(earlier, later, shift)
    assert isinstance(relief, Relief)
    assert relief.climb == pytest.approx(climb, abs=0.005)
    assert relief.walk == shift
    x, y = to_client(top_shows(ROCK_RIGHT, (90, 0))) // 3
    rock = relief.height[int(y) - 8 : int(y) + 8, int(x) - 8 : int(x) + 8]
    assert np.median(rock) == pytest.approx(0.176, abs=0.03)
    for x, y in ((600, 300), (500, 800), (1300, 850)):  # far from the camera and near it
        ground = relief.height[y // 3 - 8 : y // 3 + 8, x // 3 - 8 : x // 3 + 8]
        assert np.median(ground) == pytest.approx(0, abs=0.02), (x, y)


def test_level_ground_is_measured_without_a_climb() -> None:
    relief = measure(view(draw((0, 0))), view(draw((90, 0))), (85, 3))
    assert isinstance(relief, Relief)
    assert relief.climb == 0
    assert relief.walk == pytest.approx((90, 0), abs=0.5)


def test_more_than_a_slope_can_do_says_nothing() -> None:
    relief = measure(view(draw((0, 0), ground=0.25)), view(draw((90, 0))), (90, 0))
    assert isinstance(relief, Unusable)


def test_frames_of_different_places_say_nothing() -> None:
    other = np.random.default_rng(3).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    result = measure(view(draw((0, 0))), view(other), (90, 0))
    assert isinstance(result, Unusable)
    assert result.reason in (Reason.FEW_MATCHES, Reason.LITTLE_GROUND)


def test_a_frame_of_another_size_clears_the_map() -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    result = mapper.see(np.zeros((720, 1280, 3), np.uint8), Shift(0, 0), 9)
    assert isinstance(result, Unusable)
    assert result.reason is Reason.FRAME_SIZE
    assert not mapper.chart().cells.any()


# Adding up (criteria 1 and 3) ---------------------------------------------------------------------


def test_the_map_has_the_rock_the_ground_and_where_each_came_from(walked: Chart) -> None:
    assert walked.character.distance(WorldPoint(90, 0)) < 2
    # A top shows on ground further from the camera's foot, (90, 900).
    shows = WorldPoint(90 + 150 / 0.85, 900 - 930 / 0.85)
    assert walked.at(shows) == (Ground.OBSTACLE, Source.PARALLAX)
    assert walked.at(WorldPoint(-200, 100)) == (Ground.GROUND, Source.PARALLAX)
    assert walked.at(WorldPoint(9000, 0)) == (Ground.UNKNOWN, Source.NONE)


def test_the_map_converts_between_world_and_client(walked: Chart) -> None:
    place = walked.to_world((1200, 300))
    assert walked.to_client(place) == pytest.approx((1200, 300))
    assert walked.to_world(CHARACTER) == walked.character


def test_standing_still_measures_nothing_and_keeps_the_map() -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    before = mapper.chart().cells
    result = mapper.see(draw(STEPS[-1]), Shift(0, 0), 2)
    assert isinstance(result, Unusable)
    assert result.reason is Reason.SHORT_WALK
    assert np.array_equal(mapper.chart().cells, before)


def test_a_lost_position_and_a_new_zone_clear_the_map() -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    assert mapper.chart().cells.any()
    lost = mapper.see(draw(STEPS[-1]), None, 2)
    assert isinstance(lost, Unusable)
    assert lost.reason is Reason.LOST
    assert not mapper.chart().cells.any()

    mapper = TerrainMapper()
    walk(mapper, STEPS)
    mapper.see(draw(STEPS[-1]), Shift(0, 0), 2, "Fractured Ground")
    mapper.see(draw(STEPS[-1]), Shift(0, 0), 2, None)
    assert mapper.chart().cells.any()
    mapper.see(draw(STEPS[-1]), Shift(0, 0), 2, "Prospector's Hope")
    assert not mapper.chart().cells.any()


def test_a_gap_in_the_frames_is_bridged_when_the_ground_confirms_it() -> None:
    # On the run the shift is unknown after a frame or two were missed (`i190/s40-01`, #193).
    mapper = TerrainMapper()
    walk(mapper, STEPS, (ROCK_RIGHT,))
    mapper.stopped(WorldPoint(90, 400))
    seen = mapper.see(draw((60, -170), (ROCK_RIGHT,)), None, 2)
    assert isinstance(seen, Relief)
    assert mapper.cleared is None
    chart = mapper.chart()
    assert chart.character.distance(WorldPoint(60, -170)) < 5
    for place in (WorldPoint(0, 0), WorldPoint(90, 0), WorldPoint(75, -85)):
        assert chart.at(place) == (Ground.GROUND, Source.WALKED), place
    assert chart.at(WorldPoint(90, 100)) == (Ground.OBSTACLE, Source.STOPPED)


def test_a_wrong_shift_over_a_gap_is_put_right() -> None:
    # 1.25 s apart the shift was 200 px off (`20261224-082518-9ad6/f30574`), and sure of itself.
    mapper = TerrainMapper()
    walk(mapper, STEPS, (ROCK_RIGHT,))
    mapper.see(draw((60, -170), (ROCK_RIGHT,)), Shift(-60, 40), 2)
    assert mapper.cleared is None
    assert mapper.chart().character.distance(WorldPoint(60, -170)) < 5


@pytest.mark.parametrize("shift", [None, Shift(-60, 40)])
def test_standing_still_for_long_keeps_the_place(shift: Shift | None) -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    mapper.see(draw(STEPS[-1]), Shift(0, 0), 60)
    assert mapper.cleared is None
    assert mapper.chart().character.distance(WorldPoint(90, 0)) < 1
    mapper.see(draw(STEPS[-1]), shift, 120)  # nothing confirms this one
    assert mapper.cleared is not None


def test_a_gap_to_another_picture_clears_the_map() -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    lost = mapper.see(noise(7), None, 2)
    assert isinstance(lost, Unusable)
    assert lost.reason is Reason.LOST
    assert not mapper.chart().cells.any()


def test_the_reason_the_map_was_cleared_is_kept() -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    assert mapper.cleared is None
    mapper.see(draw(STEPS[-1]), Shift(0, 0), 2, "Fractured Ground")
    mapper.see(draw(STEPS[-1]), Shift(0, 0), 3, "Prospector's Hope")
    mapper.see(draw(STEPS[-1]), Shift(0, 0), 4)
    assert mapper.cleared is not None
    assert (mapper.cleared[0], mapper.cleared[1].reason) == (3, Reason.NEW_ZONE)


def noise(seed: int) -> Pixels:
    return np.random.default_rng(seed).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)


def test_one_failed_measurement_keeps_the_map_and_the_next_ones_go_on() -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    before = mapper.chart()
    failed = mapper.see(noise(3), Shift(-60, 0), 1)
    assert isinstance(failed, Unusable)
    assert mapper.cleared is None
    kept = mapper.chart()
    assert kept.at(WorldPoint(-200, 100))[0] is Ground.GROUND
    # Nothing measured is lost but the odd cell that the walk moved off the grid.
    assert (~np.isnan(kept.heights)).sum() > 0.99 * (~np.isnan(before.heights)).sum()
    # The bad frame is the only one left to compare with; from the next on it goes well again.
    seen = [mapper.see(draw((150 + 60.0 * i, 0)), Shift(-60, 0), 1 + i * 0.25) for i in range(1, 4)]
    assert isinstance(seen[0], Unusable)
    assert isinstance(seen[-1], Relief)
    assert mapper.cleared is None


def test_failures_in_a_row_clear_the_heights_but_not_the_way_walked() -> None:
    # Up a ramp the ground could not be measured, but the shift was known (`i188/s37-01`, #188).
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    for i in range(MAX_MISSES - 1):
        mapper.see(noise(i), Shift(-60, 0), 1 + i * 0.25)
        assert mapper.chart().cells.any()
    last = mapper.see(noise(99), Shift(-60, 0), 1.75)
    assert isinstance(last, Unusable)
    assert mapper.cleared == (1.75, last)
    chart = mapper.chart()
    assert np.isnan(chart.heights).all()
    assert chart.character.distance(WorldPoint(90 + 60 * MAX_MISSES, 0)) < 2
    for x in (0, 90, 200, 330):  # before the failures and during them
        assert chart.at(WorldPoint(x, 0)) == (Ground.GROUND, Source.WALKED), x
    assert set(np.unique(chart.sources)) <= {Source.NONE, Source.COLOUR, Source.WALKED}
    # It measures again from there on, and the way is marked without a gap.
    seen = [
        mapper.see(draw((330 + 60.0 * i, 0)), Shift(-60, 0), 1.75 + i * 0.25) for i in range(1, 4)
    ]
    assert isinstance(seen[-1], Relief)
    assert mapper.chart().at(WorldPoint(360, 0)) == (Ground.GROUND, Source.WALKED)
    # Without a shift the place is lost, and the way with it.
    mapper.see(noise(5), None, 20)
    assert not mapper.chart().cells.any()


def test_the_map_goes_on_up_a_slope_with_its_heights_above_the_new_ground() -> None:
    # Everything in sight lies on a plateau 0.06 high; the character climbs up to it.
    mapper = TerrainMapper()
    climbs = [0.06, 0.06, 0.06, 0.05, 0.03, 0.01, 0.0, 0.0]
    seen = [
        mapper.see(
            draw((30.0 * i, 0), (ROCK_RIGHT,), ground=ground),
            None if i == 0 else Shift(-30, 0),
            i * 0.25,
        )
        for i, ground in enumerate(climbs)
    ]
    measured = [relief for relief in seen if isinstance(relief, Relief)]
    assert any(relief.climb > 0.02 for relief in measured)
    assert mapper.cleared is None
    chart = mapper.chart()
    x, y = top_shows(ROCK_RIGHT, (210, 0))
    assert chart.at(WorldPoint(210 + x, y))[0] is Ground.OBSTACLE
    for place in (WorldPoint(-200, 100), WorldPoint(100, 200), WorldPoint(500, 200)):
        assert chart.at(place)[0] is Ground.GROUND, place
        row, column, _ = chart.index(np.array([place.x, place.y]))
        assert chart.heights[row, column] == pytest.approx(0, abs=0.03), place


def test_where_the_character_walked_is_ground_whatever_was_measured() -> None:
    # A low plate over the way stands for the shallow pit: it is not level, but can be walked on.
    plate: Box = (150, -150, 450, 150, 0.06)
    mapper = TerrainMapper()
    walk(mapper, STEPS, (plate,))
    ahead = WorldPoint(240, -10)
    assert mapper.chart().at(ahead)[0] is Ground.OBSTACLE
    at, i = 90.0, 0
    while at < 330:
        at, i = at + 30, i + 1
        mapper.see(draw((at, 0), (plate,)), Shift(-30, 0), 1 + i * 0.25)
    chart = mapper.chart()
    assert chart.at(ahead) == (Ground.GROUND, Source.WALKED)
    assert chart.at(WorldPoint(7, 7)) == (Ground.GROUND, Source.WALKED)
    assert chart.at(WorldPoint(240, -80))[0] is Ground.OBSTACLE  # beside the way: as measured


def test_a_shallow_pit_is_ground_and_a_drop_is_not() -> None:
    for depth, expected in ((-0.04, Ground.GROUND), (-0.12, Ground.OBSTACLE)):
        mapper = TerrainMapper()
        walk(mapper, STEPS, ((150, -150, 450, 150, depth),))
        chart = mapper.chart()
        assert chart.at(WorldPoint(260, 20)) == (expected, Source.PARALLAX), depth


def test_a_speck_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS, ((-300, 60, -270, 90, 0.15),))
    assert not (mapper.chart().cells == Ground.OBSTACLE).any()
    with monkeypatch.context() as patch:  # it is there, only small
        patch.setattr("agl_agent.terrain.chart.OBSTACLE_CELLS", 1)
        specks = mapper.chart().cells == Ground.OBSTACLE
    assert 0 < specks.sum() < OBSTACLE_CELLS * 9  # nine fine cells each
    assert (mapper.chart().cells[specks] == Ground.UNKNOWN).all()


def test_what_stopped_the_character_is_an_obstacle_until_the_map_is_cleared() -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    ahead, walked = WorldPoint(190, 0), WorldPoint(90, 0)
    before = mapper.chart()
    assert before.at(ahead)[0] is Ground.GROUND
    mapper.stopped(WorldPoint(140, 0))  # too near for anything to stand between
    assert np.array_equal(mapper.chart().cells, before.cells)

    mapper.stopped(WorldPoint(90, 110))  # a short walk: something small
    chart = mapper.chart()
    assert chart.at(WorldPoint(90, 60))[1] is Source.STOPPED
    assert chart.at(WorldPoint(90, 120))[1] is not Source.STOPPED

    mapper.stopped(WorldPoint(400, 0))
    chart = mapper.chart()
    assert chart.at(ahead) == (Ground.OBSTACLE, Source.STOPPED)
    assert chart.at(walked) == (Ground.GROUND, Source.WALKED)
    assert chart.at(WorldPoint(190, 120))[0] is Ground.GROUND  # beside it
    # Walking over the place shows that nothing stands there after all.
    for i in range(1, 5):
        mapper.see(draw((90 + 30.0 * i, 0)), Shift(-30, 0), 1 + i * 0.25)
    assert mapper.chart().at(ahead) == (Ground.GROUND, Source.WALKED)

    mapper.stopped(WorldPoint(600, 0))
    assert (mapper.chart().sources == Source.STOPPED).any()
    mapper.see(noise(5), None, 5)  # lost: the old places mean nothing any more
    assert not (mapper.chart().sources == Source.STOPPED).any()


def test_too_little_data_makes_an_obstacle_only_of_what_clearly_stands_out() -> None:
    low: Box = (*ROCK_RIGHT[:4], 0.06)
    shows = WorldPoint(240, -80)
    mapper = TerrainMapper()
    walk(mapper, [(0, 0), (55, 0)], (low,))
    assert (mapper.chart().cells == Ground.GROUND).any()
    assert mapper.chart().at(shows)[0] is Ground.UNKNOWN
    mapper.see(draw((110, 0), (low,)), Shift(-55, 0), 1)
    assert mapper.chart().at(shows) == (Ground.OBSTACLE, Source.PARALLAX)

    mapper = TerrainMapper()
    walk(mapper, [(0, 0), (55, 0)], (ROCK_RIGHT,))
    assert (mapper.chart().cells == Ground.OBSTACLE).any()


def test_old_cells_are_dropped() -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    mapper.see(draw(STEPS[-1]), Shift(0, 0), KEEP_S + 2)
    chart = mapper.chart()
    assert np.isnan(chart.heights).all()
    assert chart.at(WorldPoint(0, 0))[0] is Ground.UNKNOWN  # walked, but too long ago
    assert chart.at(WorldPoint(90, 0)) == (Ground.GROUND, Source.WALKED)  # it stands there


def test_the_map_and_the_kept_frames_stay_the_same_size() -> None:
    mapper = TerrainMapper()
    walk(mapper, [(30.0 * i, 0.0) for i in range(KEY_FRAMES + 6)])
    chart = mapper.chart()
    assert chart.cells.shape == (FINE_SIZE, FINE_SIZE)
    assert len(mapper._keys) == KEY_FRAMES  # pyright: ignore[reportPrivateUsage]
    # The character is in the middle, and what was left behind is still there.
    rows, columns, _ = chart.index(np.array([[chart.character.x, chart.character.y]]))
    assert abs(rows[0] - FINE_SIZE // 2) <= 3
    assert abs(columns[0] - FINE_SIZE // 2) <= 3
    assert chart.at(WorldPoint(-300, 100))[0] is Ground.GROUND


def test_colour_fills_only_what_parallax_left_open(walked: Chart) -> None:
    measured = ~np.isnan(walked.heights)
    assert (walked.sources[measured] != Source.COLOUR).all()
    assert (walked.sources[~measured] != Source.PARALLAX).all()
    by_colour = walked.sources == Source.COLOUR
    assert by_colour.any()
    assert (walked.cells[by_colour] != Ground.UNKNOWN).all()
    assert (walked.cells[walked.sources == Source.NONE] == Ground.UNKNOWN).all()


# Ores and outlines (Issue #184) -------------------------------------------------------------------


def no_outline(*_: object) -> None:
    return None


def test_the_foot_of_an_ore_is_an_obstacle_seen_again_or_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agl_agent.terrain.chart.ore_outline", no_outline)
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    before = mapper.chart()
    mapper.things([(1200, 300, 1246, 354)])
    chart = mapper.chart()
    ore = (Ground.OBSTACLE, Source.THING)
    for client in ((1223, 327), (1180, 327), (1266, 327), (1223, 377)):
        assert chart.at(chart.to_world(client)) == ore, client
    for client in ((1160, 327), (1286, 327), (1223, 275), (1223, 400)):
        assert chart.at(chart.to_world(client)) == before.at(before.to_world(client)), client

    place = chart.to_world((1223, 327))
    for i in range(1, 4):  # used up and never detected again, while the character walks away
        mapper.see(draw((90 - 30.0 * i, 0)), Shift(30, 0), 1 + i * 0.25)
        mapper.things([])
    assert mapper.chart().at(place) == ore
    mapper.see(draw((0, 0)), Shift(0, 0), KEEP_S + 3)
    assert mapper.chart().at(place)[1] is not Source.THING


def test_the_ores_are_forgotten_with_the_map() -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    mapper.things([(1200, 300, 1246, 354)])
    mapper.see(draw(STEPS[-1]), None, 5)
    assert not mapper.chart().cells.any()
    mapper.things([(1200, 300, 1246, 354)])  # on the first frame of the new map
    assert (mapper.chart().sources == Source.THING).any()


type Mask = NDArray[np.bool_]


def scene(rock: tuple[int, int, int, int]) -> tuple[View, Mask]:
    """Sand with one round rock (middle, half width, half height; view pixels), and the rock."""
    colours = SAND[:360, :640].copy()
    there = np.zeros((360, 640), np.uint8)
    cv2.ellipse(there, rock[:2], rock[2:], 0, 0, 360, 1, cv2.FILLED)
    colours[there > 0] = ROCK[:360, :640][there > 0]
    return View(colours, cv2.cvtColor(colours, cv2.COLOR_BGR2GRAY).astype(np.uint8)), there > 0


def judge(picture: View, raised: Mask) -> Mask:
    """What is raised when the parallax found `raised` and all the rest of it to be ground."""
    seen = picture.terrain
    region = closed_regions(picture.colours)
    found = raised_regions(picture.colours, region, raised, ~raised, seen, NO_HUD & ~seen)
    assert found is not None
    return found


def test_a_rock_is_filled_up_to_its_outline_and_no_further() -> None:
    picture, rock = scene((480, 180, 40, 30))
    middle = scene((480, 180, 31, 21))[1]  # what the parallax finds of it
    found = judge(picture, middle)
    assert (found & rock).sum() > 0.95 * rock.sum()
    assert (found & ~rock).sum() < 0.05 * rock.sum()
    assert np.array_equal(judge(picture, middle), found)  # the same picture, the same edge


def test_ground_measured_as_raised_goes_with_the_ground_around_it() -> None:
    picture, rock = scene((480, 180, 40, 30))
    patch_beside = scene((560, 180, 14, 10))[1] & ~rock
    found = judge(picture, rock | patch_beside)
    assert (found & rock).sum() > 0.95 * rock.sum()
    assert not (found & patch_beside).any()


def test_what_the_character_hides_goes_with_what_shows_of_the_region() -> None:
    picture, rock = scene((315, 110, 60, 40))  # shows above the name plate and on both sides
    picture.colours[rock] = (150, 110, 110)  # smooth, as the game's rocks are: one region
    behind = rock & NO_HUD & ~TERRAIN
    assert behind.sum() > 500
    found = judge(picture, rock & TERRAIN)
    assert (found & behind).sum() > 0.85 * behind.sum()
    assert (found & ~rock).sum() < 0.05 * rock.sum()


def test_closed_regions_cover_the_picture_and_keep_to_the_edges() -> None:
    picture, rock = scene((480, 180, 40, 30))
    region = closed_regions(picture.colours)
    count = region.max() + 1
    assert set(np.unique(region)) == set(range(count))
    inside = np.bincount(region[rock], minlength=count) / np.bincount(region.ravel())
    assert inside.max() > 0.9
    mixed = (inside > 0.1) & (inside < 0.9)
    assert np.bincount(region.ravel())[mixed].sum() < 0.2 * rock.sum()


def test_too_little_measured_gives_no_regions_and_leaves_the_map() -> None:
    picture, rock = scene((480, 180, 40, 30))
    nothing = np.zeros_like(rock)
    seen, region = picture.terrain, closed_regions(picture.colours)
    assert raised_regions(picture.colours, region, nothing, ~rock, seen, nothing) is None
    assert raised_regions(picture.colours, region, rock, nothing, seen, nothing) is None
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    before, after = mapper.chart(), mapper.outlined()
    known = before.cells != Ground.UNKNOWN
    assert np.array_equal(after.cells[known], before.cells[known])
    assert (after.cells[~known] != Ground.OBSTACLE).all()  # at most ground beside the way


def test_the_outline_leaves_the_ground_the_character_stands_on() -> None:
    # The rock lies across the picture, over the character's place too.
    wide: Box = (-150, -110, 330, 60, 0.15)
    mapper = TerrainMapper()
    walk(mapper, [(x, 40.0) for x, _ in STEPS], (wide,))
    before = mapper.chart()
    chart = mapper.outlined()
    assert (chart.sources == Source.OUTLINE).any()
    assert chart.at(chart.character) == (Ground.GROUND, Source.WALKED)
    walked = before.sources == Source.WALKED
    assert walked.any()
    assert (chart.cells[walked] == Ground.GROUND).all()
    # The live page draws `chart`, and shows what the way was planned on.
    assert np.array_equal(mapper.chart().cells, chart.cells)


def test_the_map_has_the_outline_finer_than_it_measures() -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS, (ROCK_RIGHT,))
    coarse, fine = mapper.chart(), mapper.outlined()
    assert coarse.cell_px == fine.cell_px == FINE_PX

    def in_blocks(chart: Chart) -> bool:
        cells = chart.cells
        return bool((np.repeat(np.repeat(cells[::3, ::3], 3, 0), 3, 1) == cells).all())

    assert in_blocks(coarse)
    assert not in_blocks(fine)
    # Its edge is within a cell or two of the real one, to the left of the top's middle.
    left = 90 + (150 - 90) / 0.85
    y = 900 - 930 / 0.85
    assert fine.at(WorldPoint(left + 12, y))[0] is Ground.OBSTACLE
    assert fine.at(WorldPoint(left - 12, y))[0] is Ground.GROUND


def test_outlines_are_drawn_again_only_when_something_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drawn: list[None] = []

    def counted(*args: Any) -> Mask | None:
        drawn.append(None)
        return raised_regions(*args)

    monkeypatch.setattr("agl_agent.terrain.chart.raised_regions", counted)
    mapper = TerrainMapper()
    mapper.outlined()  # no picture yet
    assert not drawn
    walk(mapper, STEPS, (ROCK_RIGHT,))
    first = mapper.outlined()
    mapper.see(draw(STEPS[-1], (ROCK_RIGHT,)), Shift(-0.2, 0), 2)
    assert (mapper.outlined().cells == first.cells).mean() > 0.99
    assert len(drawn) == 1
    mapper.see(draw((120, 0), (ROCK_RIGHT,)), Shift(-30, 0), 3)
    mapper.outlined()
    assert len(drawn) == 2


def test_a_region_is_walkable_near_the_way_through_it_and_no_other() -> None:
    region = np.zeros((360, 640), np.intp)
    region[:, 300:] = 1
    region[:, 420:] = 2
    walked = np.zeros((360, 640), np.bool_)
    walked[100:114, 310:400] = True  # a strip that only touches the third region with its rim
    walked[100:114, 400:422] = True
    free = walked_regions(region, walked)
    assert free[107, 350]
    assert free[107 + int(WAY_REACH) - 2, 350]
    assert not free[107 + int(WAY_REACH) + 6, 350]
    assert not free[region != 1].any()
    assert not walked_regions(region, np.zeros_like(walked)).any()


def test_a_ramp_the_character_walked_up_is_ground_beside_its_way_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A smooth plate that is measured as raised stands for the ramp; all of it counts as raised.
    def all_of_it(*args: Any) -> Mask:
        return np.ones((360, 640), np.bool_)

    monkeypatch.setattr("agl_agent.terrain.chart.raised_regions", all_of_it)
    mapper = TerrainMapper()
    plate: Box = (-900, -250, 900, 250, 0.06)
    walk(mapper, STEPS, (plate,))
    assert mapper._view is not None  # pyright: ignore[reportPrivateUsage]
    mapper._view.colours[:] = (110, 110, 150)  # pyright: ignore[reportPrivateUsage]
    beside, far = WorldPoint(45, 70), WorldPoint(45, 190)
    assert mapper.chart().at(beside)[0] is Ground.OBSTACLE
    chart = mapper.outlined()
    assert chart.at(beside) == (Ground.GROUND, Source.OUTLINE)
    assert chart.at(far)[0] is Ground.OBSTACLE


# The outline of an ore (Issue #188) ---------------------------------------------------------------

ORE: tuple[float, float, float, float] = (1200, 300, 1246, 354)
"""The detector's box: the crystals only."""


def with_ore(pixels: Pixels) -> tuple[Pixels, Mask]:
    """The frame with an ore: crystals in the box and a wider round foot below; and where it is."""
    there = np.zeros(pixels.shape[:2], np.uint8)
    cv2.ellipse(there, (1223, 356), (42, 20), 0, 0, 360, 1, cv2.FILLED)
    cv2.rectangle(there, (1206, 302), (1240, 354), 1, cv2.FILLED)
    pixels = pixels.copy()
    pixels[there > 0] = (110, 70, 60)
    return pixels, there > 0


def test_an_ore_is_cut_out_with_its_foot() -> None:
    pixels, ore = with_ore(draw((0, 0)))
    found = ore_outline(pixels, ORE)
    assert found is not None
    whole = np.zeros_like(ore)
    height, width = found.mask.shape
    whole[found.y : found.y + height, found.x : found.x + width] = found.mask
    assert (whole & ore).sum() > 0.9 * ore.sum()
    assert (whole & ~ore).sum() < 0.1 * ore.sum()


def test_what_does_not_stand_out_or_runs_away_has_no_outline() -> None:
    flat = np.full((1080, 1920, 3), 128, np.uint8)
    assert ore_outline(flat, ORE) is None
    everywhere = draw((0, 0))
    cv2.ellipse(everywhere, (1223, 350), (56, 52), 0, 0, 360, (110, 70, 60), cv2.FILLED)
    assert ore_outline(everywhere, ORE) is None
    assert ore_outline(flat, (1900, 300, 1919, 330)) is None  # at the edge of the picture


def test_the_map_has_the_ore_by_its_outline_and_remembers_it() -> None:
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    pixels, _ = with_ore(draw(STEPS[-1]))
    mapper.see(pixels, Shift(0, 0), 2)
    mapper.things([ORE])
    chart = mapper.chart()
    for client in ((1223, 327), (1190, 356), (1256, 356), (1223, 372)):  # crystals and foot
        assert chart.at(chart.to_world(client)) == (Ground.OBSTACLE, Source.THING), client
    for client in ((1185, 310), (1262, 310), (1223, 385)):  # inside the fixed margin, or nearly
        assert chart.at(chart.to_world(client))[1] is not Source.THING, client

    marked = (chart.sources == Source.THING).sum()
    place = chart.to_world((1223, 356))
    mapper.see(draw((60, 0)), Shift(30, 0), 3)
    mapper.things([(1235, 300, 1270, 354)])  # the box moves with the walk and is never quite equal
    chart = mapper.outlined()
    assert chart.at(place) == (Ground.OBSTACLE, Source.THING)
    assert (chart.sources == Source.THING).sum() == marked  # the same one, not a second


def test_an_ore_without_an_outline_keeps_the_fixed_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    tried: list[None] = []

    def fails(*_: object) -> None:
        tried.append(None)

    monkeypatch.setattr("agl_agent.terrain.chart.ore_outline", fails)
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    mapper.things([ORE])
    chart = mapper.outlined()
    for client in ((1180, 327), (1266, 327), (1223, 377)):
        assert chart.at(chart.to_world(client)) == (Ground.OBSTACLE, Source.THING), client
    assert len(tried) == 1  # not again from the same place
    mapper.see(draw((180, 0)), Shift(-90, 0), 3)
    mapper.things([(1110, 300, 1156, 354)])
    assert len(tried) == 2


def test_ores_get_their_outlines_one_a_frame_and_all_before_a_way_is_planned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tried: list[object] = []

    def fails(_: object, box: object) -> None:
        tried.append(box)

    monkeypatch.setattr("agl_agent.terrain.chart.ore_outline", fails)
    mapper = TerrainMapper()
    walk(mapper, STEPS)
    hidden = (930, 420, 980, 480)  # behind the character
    boxes = [hidden, ORE, (400, 300, 446, 354), (400, 600, 446, 654)]
    mapper.things(boxes)
    assert tried == [ORE]
    mapper.outlined()
    assert tried == boxes[1:]


# The character's name plate (Issue #188) ----------------------------------------------------------


def test_the_ground_behind_a_name_plate_that_is_off_is_used() -> None:
    pixels = draw((0, 0))
    plate = np.s_[325 // 3 : 355 // 3, 890 // 3 : 1030 // 3]
    without = view(pixels)
    assert without.terrain[plate].all()
    assert not without.terrain[470 // 3, 960 // 3]  # the body still hides it
    pixels[371:377, 918:1010] = (166, 93, 13)  # the energy bar
    assert not view(pixels).terrain[plate].any()
    mounted = shrink(draw((0, 0)), mounted=True)
    assert isinstance(mounted, View)
    assert not mounted.terrain[plate].any()


def test_the_character_hides_less_on_foot_than_on_a_mount() -> None:
    x1, y1, x2, y2 = (v // 3 for v in CHARACTER_AREA)
    area = np.s_[y1:y2, x1:x2]
    assert not TERRAIN_MOUNTED[area].any()
    assert TERRAIN[area].mean() > 0.2
    assert TERRAIN[540 // 3, 960 // 3]  # below its feet
    on_mount = shrink(draw((0, 0)), mounted=True)
    assert isinstance(on_mount, View)
    assert on_mount.terrain is TERRAIN_MOUNTED
    relief = measure(on_mount, view(draw((90, 0))), (90, 0))
    assert isinstance(relief, Relief)


# Routes (criterion 6) -----------------------------------------------------------------------------


def chart_of(*obstacles: tuple[int, int, int, int], unknown: tuple[int, ...] = ()) -> Chart:
    """Free ground, 121 cells a side with the character in the middle, and these obstacles
    (x1, y1, x2, y2 in world pixels)."""
    cells = np.full((121, 121), Ground.GROUND, np.uint8)
    for boxes, state in ((obstacles, Ground.OBSTACLE), ((unknown,), Ground.UNKNOWN)):
        for box in boxes:
            if box:
                x1, y1, x2, y2 = (v // CELL_PX + 60 for v in box)
                cells[y1:y2, x1:x2] = state
    heights = np.zeros((121, 121), np.float32)
    return Chart(cells, np.ones_like(cells), heights, (-60, -60), WorldPoint(7.5, 7.5), CELL_PX)


def path_of(chart: Chart, route: Route) -> list[WorldPoint]:
    """Points every few pixels along the route."""
    corners = [chart.character, *route.clicks]
    return [
        WorldPoint(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
        for a, b in pairwise(corners)
        for t in np.linspace(0, 1, 60)
    ]


def test_a_free_way_is_one_click() -> None:
    route = plan_route(chart_of(), WorldPoint(300, 100))
    assert isinstance(route, Route)
    assert len(route.clicks) == 1
    assert route.sure
    assert route.length_px == pytest.approx(math.hypot(292, 92), abs=CELL_PX)


def test_no_click_of_the_way_lands_on_the_character() -> None:
    # Up to the goal past a wall: the nearest place of the way shows on its own name plate.
    chart = chart_of((-30, -300, 300, -90), (-300, -300, -90, 300))
    route = plan_route(chart, WorldPoint(7, -400))
    assert isinstance(route, Route)
    here = chart.character
    for place in route.clicks:
        x, y = to_client(np.array([place.x - here.x, place.y - here.y]))
        assert not (880 <= x <= 1040 and 315 <= y <= 560)
        here = place


def test_beside_a_rock_the_first_click_is_not_on_the_character() -> None:
    # `recordings/i195/s42-01` at 272 s: clicks on itself were refused or did not walk (#197).
    chart = chart_of((15, -195, 180, 15))
    route = plan_route(chart, WorldPoint(195, -270))
    assert isinstance(route, Route)
    here, first = chart.character, route.clicks[0]
    x, y = to_client(np.array([first.x - here.x, first.y - here.y]))
    assert not (880 <= x <= 1040 and 315 <= y <= 560)


def test_with_the_way_hugging_a_rock_the_character_steps_out_first() -> None:
    # `recordings/i199/s44-01` at 154.5 s: no place of the way would do, the open ground beside it
    # would (#199).
    chart = chart_of((-210, -75, 30, -45))
    route = plan_route(chart, WorldPoint(-75, -390))
    assert isinstance(route, Route)
    here = chart.character
    for place in route.clicks:
        x, y = to_client(np.array([place.x - here.x, place.y - here.y]))
        assert not (880 <= x <= 1040 and 315 <= y <= 560)
        here = place
    assert route.clicks[-1].distance(WorldPoint(-75, -390)) <= 75
    assert all(chart.at(p)[0] is not Ground.OBSTACLE for p in path_of(chart, route))


def test_a_first_click_off_the_character_does_not_lead_through_the_rock() -> None:
    chart = chart_of((15, -120, 165, 45))
    route = plan_route(chart, WorldPoint(135, 105))
    assert isinstance(route, Route)
    first_leg = path_of(chart, route)[:60]
    assert all(chart.at(place)[0] is not Ground.OBSTACLE for place in first_leg)


def test_the_way_keeps_off_a_place_where_something_moves() -> None:
    goal, animal = WorldPoint(400, 7), WorldPoint(200, 7)
    route = plan_route(chart_of(), goal, [animal])
    assert isinstance(route, Route)
    assert min(p.distance(animal) for p in path_of(chart_of(), route)) > 60
    assert plan_route(chart_of(), goal, [WorldPoint(5000, 0)]) == plan_route(chart_of(), goal)


def test_the_way_keeps_off_other_ores_but_not_off_the_one_it_leads_to() -> None:
    def ore(chart: Chart) -> Chart:
        chart.sources[chart.cells == Ground.OBSTACLE] = Source.THING
        return chart

    goal = WorldPoint(300, 10)
    other = ore(chart_of((105, -30, 195, 60)))
    route = plan_route(other, goal)
    assert isinstance(route, Route)
    assert min(p.distance(WorldPoint(150, 15)) for p in path_of(other, route)) > 55
    foot = 255, -45, 345, 60
    assert plan_route(ore(chart_of(foot)), goal) == plan_route(chart_of(), goal)
    # A rock right there still counts.
    beside = plan_route(chart_of(foot), goal)
    assert isinstance(beside, Route)
    assert beside.clicks[-1].distance(goal) > 45


def test_the_way_leads_round_a_wall_with_room_for_the_character() -> None:
    chart = chart_of((150, -300, 180, 75))
    route = plan_route(chart, WorldPoint(350, 0))
    assert isinstance(route, Route)
    assert route.sure
    assert 2 <= len(route.clicks) <= 4
    for p in path_of(chart, route):
        beside = 150 - CELL_PX < p.x < 180 + CELL_PX
        assert not beside or p.y > 75 + CELL_PX
    # Each click shows on clickable ground when the character is at the one before.
    here = chart.character
    for click in route.clicks:
        x, y = to_client(np.array([click.x - here.x, click.y - here.y]))
        assert clickable(float(x), float(y))
        here = click


def test_a_far_goal_is_clicked_in_steps_within_the_picture() -> None:
    route = plan_route(chart_of(), WorldPoint(0, 850))
    assert isinstance(route, Route)
    assert len(route.clicks) > 1


def test_unknown_ground_is_avoided_and_reported_when_it_cannot_be() -> None:
    patch_right = (120, -60, 240, 75)
    round_it = plan_route(chart_of(unknown=patch_right), WorldPoint(400, 0))
    assert isinstance(round_it, Route)
    assert round_it.sure
    band = (120, -900, 240, 900)
    through = plan_route(chart_of(unknown=band), WorldPoint(400, 0))
    assert isinstance(through, Route)
    assert not through.sure
    assert through.unknown_px == pytest.approx(120, abs=2 * CELL_PX)


def test_a_way_is_found_on_fine_cells_as_on_coarse_ones() -> None:
    coarse = chart_of((150, -300, 180, 75))
    cells, sources = (np.repeat(np.repeat(g, 3, 0), 3, 1) for g in (coarse.cells, coarse.sources))
    fine = Chart(cells, sources, np.zeros(cells.shape, np.float32), (-180, -180), coarse.character)
    goal = WorldPoint(350, 0)
    route = plan_route(fine, goal)
    assert isinstance(route, Route)
    assert route.clicks[-1].distance(goal) <= 75
    assert min(p.distance(WorldPoint(165, 60)) for p in path_of(fine, route)) > 30
    # A gap a little wider than the character, off the coarse cells: only the fine ones have it.
    wall = np.full_like(cells, Ground.GROUND)
    wall[:, 210:216] = Ground.OBSTACLE
    wall[175:190, 210:216] = Ground.GROUND
    gap = Chart(wall, sources, fine.heights, fine.corner, fine.character)
    assert isinstance(plan_route(gap, goal), Route)


def test_no_way() -> None:
    inside_rock = plan_route(chart_of((150, -200, 550, 200)), WorldPoint(350, 0))
    assert inside_rock == NoRoute(Blocked.GOAL_BLOCKED)
    cut_off = plan_route(chart_of((150, -900, 210, 915)), WorldPoint(400, 0))
    assert cut_off == NoRoute(Blocked.CUT_OFF)
    assert plan_route(chart_of(), WorldPoint(5000, 0)) == NoRoute(Blocked.OFF_THE_MAP)


def test_an_ore_is_reached_although_it_is_an_obstacle_itself() -> None:
    route = plan_route(chart_of((270, -30, 315, 30)), WorldPoint(292, 0))
    assert isinstance(route, Route)
    assert route.clicks[-1].distance(WorldPoint(292, 0)) <= 75


def test_a_character_touching_a_rock_still_finds_a_way() -> None:
    route = plan_route(chart_of((30, -150, 180, 60)), WorldPoint(350, -50))
    assert isinstance(route, Route)


def test_already_there() -> None:
    route = plan_route(chart_of(), WorldPoint(20, 20))
    assert route == Route((), 0.0, 0.0)


# Evaluation ---------------------------------------------------------------------------------------


def test_the_label_file() -> None:
    rows = load_labels(Path(__file__).parent / "data" / "terrain_labels.csv")
    assert sum(row.group == "tuned_113" for row in rows) == 16
    assert len({row.picture for row in rows}) == len(rows)


def test_a_patch_is_read_where_it_shows(walked: Chart) -> None:
    known, obstacle = patch(walked, 8)
    assert known > 0.9
    assert obstacle < 0.1


def test_frames_are_ordered_by_number(tmp_path: Path) -> None:
    for i in (2, 10, 9, 11):
        (tmp_path / f"f{i}.png").touch()
    names = [p.stem for p in frames_for(tmp_path / "f10.png")]
    assert names == ["f2", "f9", "f10"]
    assert [p.stem for p in frames_for(tmp_path / "f9.png", backwards=True)] == ["f11", "f10", "f9"]


# On its own (Issue #183) --------------------------------------------------------------------------


@pytest.mark.parametrize("module", ["agl_agent.terrain", "agl_agent.policy"])
def test_either_package_can_be_imported_first(module: str) -> None:
    """In a new process: here the other tests have imported both already, which hides a circle."""
    done = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
