"""Where to click to send W towards a creature (Issue #231)."""

import math

import pytest

from agl_agent.click_area import clickable
from agl_agent.policy.aim import FEET, NEAREST_PX, aim_at, turned
from agl_contracts import ClientPoint


def at(degrees: float, away: float) -> ClientPoint:
    turn = math.radians(degrees)
    return ClientPoint(
        x=round(FEET.x + away * math.cos(turn)), y=round(FEET.y + away * math.sin(turn))
    )


@pytest.mark.parametrize("away", [40, 160, 300, 900])
@pytest.mark.parametrize("degrees", range(0, 360, 30))
def test_the_click_lies_in_the_creatures_direction(degrees: int, away: int) -> None:
    creature = at(degrees, away)
    click = aim_at(creature)
    assert click is not None
    assert clickable(click.x, click.y)
    dx, dy = click.x - FEET.x, click.y - FEET.y
    assert math.hypot(dx, dy) >= NEAREST_PX - 1
    off = math.atan2(dy, dx) - math.atan2(creature.y - FEET.y, creature.x - FEET.x)
    assert abs(math.degrees(math.remainder(off, math.tau))) < 1


def test_a_creature_far_away_is_not_clicked_itself() -> None:
    click = aim_at(at(0, 600))
    assert click is not None
    assert 300 < click.x - FEET.x < 450


def test_no_direction_no_click() -> None:
    assert aim_at(FEET) is None


def test_whether_it_stands_another_way_now() -> None:
    assert not turned(at(175, 300), at(-175, 200))
    assert turned(at(0, 300), at(30, 300))
