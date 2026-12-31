"""The places to look for nodes from, around where a run began (Issue #227). The runs that use them
are in `test_revisit`."""

import math

from agl_agent.motion import WorldPoint
from agl_agent.policy.search import Lookouts

START = WorldPoint(0, 0)


def lookouts(radius: float = 1500) -> Lookouts:
    return Lookouts(START, radius, near_px=250, again_s=180)


def test_the_places_lie_within_the_radius_and_cover_it() -> None:
    places = lookouts()
    assert len(places) == 10
    seen: list[WorldPoint] = []
    here, now = START, 0
    places.at(here, now)
    while (lookout := places.next(here, now)) is not None and lookout.place != START:
        here, now = lookout.place, now + 1
        places.at(here, now)
        seen.append(here)
        assert here.distance(START) <= 1500
    assert len(seen) == 10
    for degrees in range(0, 360, 5):  # all the ground within 1400 px was in some picture
        x, y = (1400 * f(math.radians(degrees)) for f in (math.cos, math.sin))
        assert any(abs(x - at.x) <= 900 and abs(y - at.y) <= 410 for at in (START, *seen))


def test_no_radius_gives_no_places() -> None:
    assert len(lookouts(0)) == 0
    assert lookouts(0).next(WorldPoint(900, 0), 0) is None


def test_a_place_is_looked_at_again_after_a_while() -> None:
    places = lookouts()
    first = places.next(START, 0)
    assert first is not None
    places.at(first.place, 0)
    assert places.next(START, 0) is not first
    places.at(START, 0)
    assert places.next(first.place, round(181e9)) is first
