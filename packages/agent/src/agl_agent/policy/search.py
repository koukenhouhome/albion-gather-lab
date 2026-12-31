"""Where to look for nodes while a run knows of none to go to (Issue #227).

Places to stand at are laid out around where the run began, so far apart that the pictures seen from
them overlap, and none farther away than the radius the user allowed. The nearest one not visited
lately comes next. With all of them visited, the way leads back to the start, to wait there.

The places are world places (`agl_agent.motion`), whose errors add up on long walks, so a place
counts as visited from some way off.
"""

import math
from dataclasses import dataclass
from typing import Final

from agl_agent.motion import WorldPoint

ACROSS_PX: Final = 1200.0
DOWN_PX: Final = 700.0
"""How far apart the places are. Nodes are found in about 1800 x 880 px of the picture
(`IN_VIEW` in `agl_agent.policy.machine`)."""


@dataclass(slots=True, eq=False)
class Lookout:
    place: WorldPoint
    visited_ns: int | None = None
    rest_until_ns: int = 0
    """It could not be reached: leave it alone until then."""
    tries: int = 0
    """Walks towards it without coming nearer."""


class Lookouts:
    def __init__(self, start: WorldPoint, radius_px: float, near_px: float, again_s: float) -> None:
        """`near_px`: this close to a place it counts as visited. `again_s`: visit a place again
        after this long. A radius of 0 gives no places."""
        self._near = near_px
        self._again_ns = round(again_s * 1e9)
        self._start = start
        self._radius = radius_px
        columns, rows = int(radius_px // ACROSS_PX), int(radius_px // DOWN_PX)
        self._places = [
            Lookout(WorldPoint(start.x + column * ACROSS_PX, start.y + row * DOWN_PX))
            for row in range(-rows, rows + 1)
            for column in range(-columns, columns + 1)
            if (column, row) != (0, 0)
            and math.hypot(column * ACROSS_PX, row * DOWN_PX) <= radius_px
        ]
        self._home = Lookout(start)

    def __len__(self) -> int:
        return len(self._places)

    def within(self, place: WorldPoint) -> bool:
        return self._start.distance(place) <= self._radius

    def allowed(self, place: WorldPoint, here: WorldPoint) -> bool:
        """Whether the character may walk there from `here`. A node may have led it farther away
        than the radius: then every way back is allowed."""
        return self.within(place) or self._start.distance(place) < self._start.distance(here)

    def at(self, here: WorldPoint, now: int) -> None:
        """The character stands `here` and has looked around."""
        for lookout in (*self._places, self._home):
            if lookout.place.distance(here) <= self._near:
                lookout.visited_ns, lookout.tries = now, 0

    def is_at(self, lookout: Lookout, here: WorldPoint) -> bool:
        return lookout.place.distance(here) <= self._near

    def next(self, here: WorldPoint, now: int) -> Lookout | None:
        """The place to go to from `here`, or None: stay."""
        due = [
            lookout
            for lookout in self._places
            if now >= lookout.rest_until_ns
            and (lookout.visited_ns is None or now - lookout.visited_ns >= self._again_ns)
        ]
        if due:
            return min(due, key=lambda lookout: lookout.place.distance(here))
        if not self._places or self.is_at(self._home, here) or now < self._home.rest_until_ns:
            return None
        return self._home
