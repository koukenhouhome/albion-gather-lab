"""Casts and the areas on the ground, taken together (Issue #243)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from agl_agent.motion import Shift
from agl_agent.policy.casts import Casts
from agl_agent.state.combat import cast_bar as module
from agl_agent.state.combat.cast_bar import CastBar, cast_bars
from agl_agent.state.combat.target_bar import HealthBar
from agl_agent.telegraph import CATALOGUE, FEET, Telegraph, way_out
from agl_contracts import ClientPoint

STILL = Shift(0, 0)
CASTER = ClientPoint(x=1200, y=477)
PICTURES = Path(module.__file__).parent


def bar(filled: float, strong: bool = False) -> CastBar:
    return CastBar(strong, filled, 0.9, CASTER)


def watch(
    casts: Casts, fills: list[float], strong: bool = False, shift: Shift = STILL, start: float = 0
) -> tuple[Telegraph, ...]:
    """The last answer; 0.1 s between the frames."""
    found: tuple[Telegraph, ...] = ()
    for k, filled in enumerate(fills):
        found = casts.see((bar(filled, strong),), start + k * 0.1, shift, None)
    return found


def test_a_cast_without_an_area_is_walked_out_of_sideways() -> None:
    casts = Casts()
    assert watch(casts, [0.0, 0.05, 0.1]) == ()  # the area may still show
    areas = casts.see((bar(0.15),), 0.3, STILL, None)
    assert [area.skill.name for area in areas] == ["unseen circle", "unseen strip"]
    assert areas[0].left_s == pytest.approx(1.7)
    x, y, _ = next(way_out(areas, 15))
    assert abs(x - FEET.x) < 80
    assert abs(y - FEET.y) > 90


def test_an_area_that_is_seen_gets_its_time_from_the_bar() -> None:
    casts, area = Casts(), Telegraph(CATALOGUE[0], FEET.x, FEET.y, 0, 0.8, 0.1)
    watch(casts, [0.0, 0.1, 0.2])
    (timed,) = casts.see((bar(0.3),), 0.3, STILL, area)
    assert timed.left_s == pytest.approx(0.7)
    assert casts.see((bar(0.4),), 0.4, STILL, None) == ()  # it was seen: no guessing


def test_the_place_stays_on_the_ground_when_the_character_walks() -> None:
    casts = Casts()
    watch(casts, [0.0, 0.1], shift=Shift(-40, 0))
    circle, _ = casts.see((bar(0.2),), 0.2, Shift(-40, 0), None)
    assert circle.x == FEET.x - 80


def test_the_next_cast_is_another_one() -> None:
    casts = Casts()
    watch(casts, [0.2, 0.6, 0.9])
    assert casts.see((bar(0.02),), 0.3, STILL, None) == ()
    assert watch(casts, [0.1, 0.2], start=0.4) != ()


def test_a_bar_that_does_not_rise_is_no_cast() -> None:
    assert watch(Casts(), [0.3] * 8) == ()


def test_the_fireball_is_walked_away_from_only_when_wanted() -> None:
    fills = [0.5, 0.6, 0.7, 0.8, 0.9]
    assert watch(Casts(), fills, strong=True) == ()
    (ball,) = watch(Casts(follows=True), fills, strong=True)
    assert ball.left_s > 1.4


@pytest.mark.parametrize("filled", [0.0, 0.4, 1.0])
@pytest.mark.parametrize("strong", [False, True])
def test_a_bar_below_a_creature_is_read(filled: float, strong: bool) -> None:
    look = module.STRONG if strong else module.PLAIN
    picture = np.full((1080, 1920, 3), (80, 130, 150), np.uint8)
    picture += np.random.default_rng(3).integers(0, 30, picture.shape, np.uint8)
    creature = HealthBar(900, 300, 0.8, True)
    assert cast_bars(picture, (creature,)) == ()
    x, y = 885, 428
    for name, (dx, dy) in ((look.first, (0, 0)), (look.second, look.apart)):
        part = cv2.imread(str(PICTURES / name))
        assert part is not None
        picture[y + dy : y + dy + part.shape[0], x + dx : x + dx + part.shape[1]] = part
    start, end, down = look.filling
    to = round(start + (end - start - 3) * filled)
    picture[y + down - 1 : y + down + 2, x + start : x + to] = (20, 30, 190)
    (found,) = cast_bars(picture, (creature,))
    assert found.strong is strong
    assert found.filled == pytest.approx(filled, abs=0.07)
