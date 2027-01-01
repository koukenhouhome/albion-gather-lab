"""The areas of skills, drawn on a made-up ground the way the game draws them (Issue #241)."""

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from agl_agent.telegraph import (
    CATALOGUE,
    FEET,
    Kind,
    Skill,
    Telegraph,
    TelegraphWatcher,
    outline,
    way_out,
)
from agl_contracts import ClientPoint

CASTER = ClientPoint(x=1090, y=440)
DAY, NIGHT = (72, 190, 250), (100, 120, 155)


def skill(name: str) -> Skill:
    return next(found for found in CATALOGUE if found.name == name)


def ground(colour: tuple[int, int, int]) -> NDArray[np.uint8]:
    noise = np.random.default_rng(1).normal(0, 12, (270, 480, 3))
    rough = np.clip(np.array(colour) + noise, 0, 255).astype(np.uint8)
    return np.asarray(cv2.resize(rough, (1920, 1080), interpolation=cv2.INTER_CUBIC), np.uint8)


def drawn(
    picture: NDArray[np.uint8], what: Skill, at: ClientPoint, angle: int
) -> NDArray[np.uint8]:
    """Filled a little, with a stronger edge."""
    points = outline(what, angle)[0] + (at.x, at.y)
    middle = points.mean(axis=0)
    around = np.argsort(np.arctan2(points[:, 1] - middle[1], points[:, 0] - middle[0]))
    shape = np.rint(points[around]).astype(np.int32)
    layer = picture.astype(np.float32)
    inside = np.zeros(picture.shape[:2], np.uint8)
    cv2.fillPoly(inside, [shape], 1)
    edge = np.zeros_like(inside)
    cv2.polylines(edge, [shape], True, 1, 5)
    layer[inside > 0] *= (0.85, 0.85, 1.0)
    layer[edge > 0] *= (0.6, 0.75, 1.0)
    return layer.astype(np.uint8)


def watch(pictures: list[NDArray[np.uint8]], creature: ClientPoint | None = CASTER) -> list[bool]:
    return [found is not None for found in seen(pictures, creature)]


def seen(
    pictures: list[NDArray[np.uint8]], creature: ClientPoint | None = CASTER
) -> list[Telegraph | None]:
    watcher = TelegraphWatcher()
    return [watcher.see(picture, k * 0.1, creature) for k, picture in enumerate(pictures)]


@pytest.mark.parametrize("colour", [DAY, NIGHT])
@pytest.mark.parametrize(
    ("name", "at", "angle"),
    [
        ("thrown circle", FEET, 0),
        ("circle around itself", CASTER, 0),
        ("wide sector", CASTER, 160),
        ("slow sector", CASTER, 160),
        ("fire circle", FEET, 0),
        ("strip", ClientPoint(x=1250, y=440), 175),
        ("arrow fan", ClientPoint(x=1250, y=440), 175),
    ],
)
def test_each_shape_is_found_where_it_is(
    colour: tuple[int, int, int], name: str, at: ClientPoint, angle: int
) -> None:
    before = ground(colour)
    shown = drawn(before, skill(name), at, angle)
    found = seen([before] * 8 + [shown] * 4, CASTER if at is FEET else at)
    assert found[:8] == [None] * 8
    for area in found[9:]:
        assert area is not None
        assert area.skill.name == name
        assert abs(area.x - at.x) <= 8
        assert abs(area.y - at.y) <= 8
        assert abs(area.angle - angle) <= 6
    last = found[-1]
    assert last is not None
    assert last.age_s == pytest.approx(0.4, abs=0.16)


def test_nothing_is_found_on_bare_ground_or_while_the_picture_moves() -> None:
    before = ground(DAY)
    assert not any(watch([before] * 12))
    shown = drawn(before, skill("thrown circle"), FEET, 0)
    moving = [np.roll(before, 9 * k, axis=1) for k in range(8)]
    assert not any(watch([*moving, np.roll(shown, 72, axis=1), np.roll(shown, 81, axis=1)]))


def test_smoke_over_everything_is_no_area() -> None:
    before = ground(DAY)
    smoke = before.copy()
    cv2.circle(smoke, (957, 477), 260, (40, 110, 180), -1)
    assert not any(watch([before] * 8 + [smoke] * 4))


def test_how_deep_a_place_lies_in_an_area() -> None:
    circle = Telegraph(skill("thrown circle"), 957, 477, 0, 1)
    assert circle.depth(957, 477) == 108
    assert circle.depth(957, 477 + 108 * 0.78) == pytest.approx(0, abs=0.01)
    assert circle.depth(957 + 150, 477) == pytest.approx(-42)
    sector = Telegraph(skill("wide sector"), 1000, 500, 180, 1)
    assert sector.depth(900, 500) == pytest.approx(76.6, abs=0.1)
    assert sector.depth(1100, 500) < 0  # behind it
    assert sector.depth(740, 500) == pytest.approx(-20)
    strip = Telegraph(Skill("s", Kind.STRIP, 400, 25), 1000, 500, 180, 1)
    assert strip.depth(900, 500) == 25
    assert strip.depth(900, 500 + 40 * 0.78) == pytest.approx(-15)


@pytest.mark.parametrize(
    "area",
    [
        Telegraph(skill("thrown circle"), 957, 477, 0, 1),
        Telegraph(skill("wide sector"), 1090, 440, 164, 1),
        Telegraph(skill("strip"), 1200, 477, 180, 1),
    ],
)
def test_the_way_out_ends_outside_and_the_nearest_comes_first(area: Telegraph) -> None:
    ways = list(way_out((area,), 25))
    assert ways
    assert all(area.depth(x, y) <= -25 for x, y, _ in ways)
    lengths = [far for _, _, far in ways]
    assert lengths == sorted(lengths)
    assert lengths[0] <= area.depth(FEET.x, FEET.y) + 25 + 21
