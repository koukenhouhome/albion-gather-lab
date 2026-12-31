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


def test_the_click_goes_behind_the_creature() -> None:
    """Its own attacks fly in front of it; to the right nothing of it stands in the way."""
    assert aim_at(at(0, 300)) == ClientPoint(x=FEET.x + 410, y=FEET.y)


def test_above_the_character_it_goes_past_the_creatures_body() -> None:
    click = aim_at(at(-90, 150))
    assert click is not None
    assert FEET.y - click.y == 150 + 110 + 100


@pytest.mark.parametrize("degrees", [0, 90, 200])
def test_at_the_edge_of_the_picture_part_of_the_way_has_to_do(degrees: int) -> None:
    creature = at(degrees, 380 if degrees == 90 else 880)
    click = aim_at(creature)
    assert click is not None
    assert math.dist((click.x, click.y), (FEET.x, FEET.y)) <= 401


def test_no_direction_no_click() -> None:
    assert aim_at(FEET) is None


def test_whether_it_stands_another_way_now() -> None:
    assert not turned(at(175, 300), at(-175, 200))
    assert turned(at(0, 300), at(30, 300))
