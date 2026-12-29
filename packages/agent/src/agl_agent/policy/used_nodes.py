"""Where nodes were used up, for a run that waits for them to come back (Issue #222).

A used node comes back where it was, mostly within two minutes, but the character sees it only when
the place is in the picture and not behind itself. This remembers the places, when each was last
seen clearly, and says which one to go and look at next: the one not seen for the longest.

The places are world places (`agl_agent.motion`) and drift, so one node may be remembered twice. A
place where twice no node was found, neither a live one nor a used one, is forgotten.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Final

from agl_agent.motion import WorldPoint

MISSES: Final = 2
"""Clear looks without any node there before the place is forgotten."""


@dataclass(slots=True, eq=False)
class UsedNode:
    place: WorldPoint
    done_ns: int
    """When it was used up."""
    seen_ns: int
    """When the place was last seen clearly."""
    rest_until_ns: int = 0
    """It could not be reached: leave it alone until then."""
    tries: int = 0
    """Walks towards it since it was last seen."""
    misses: int = 0


class UsedNodes:
    def __init__(self, age_s: float, radius_px: float) -> None:
        """`age_s`: go back only after this long since it was used up, and since it was last seen.
        `radius_px`: two places this close are the same node."""
        self._age_ns = round(age_s * 1e9)
        self._radius = radius_px
        self._nodes: list[UsedNode] = []

    def __len__(self) -> int:
        return len(self._nodes)

    def done(self, place: WorldPoint, now: int) -> None:
        self._nodes = [node for node in self._nodes if node.place.distance(place) > self._radius]
        self._nodes.append(UsedNode(place, now, now))

    def at(self, place: WorldPoint, now: int) -> UsedNode:
        """The one remembered there; a live node never gathered yet is remembered from now on."""
        for node in self._nodes:
            if node.place.distance(place) <= self._radius:
                node.place = place
                return node
        node = UsedNode(place, now, now)
        self._nodes.append(node)
        return node

    def look(
        self, clear: Callable[[WorldPoint], bool], found: Iterable[WorldPoint], now: int
    ) -> None:
        """Take in a picture from a character that stands: `clear` says whether a place can be
        seen, `found` are the nodes in it, live or used."""
        there = tuple(found)
        kept: list[UsedNode] = []
        for node in self._nodes:
            if clear(node.place):
                if now - node.seen_ns >= self._age_ns:  # a new look, not the last one going on
                    near = any(other.distance(node.place) <= self._radius for other in there)
                    node.misses = 0 if near else node.misses + 1
                node.seen_ns, node.tries = now, 0
            if node.misses < MISSES:
                kept.append(node)
        self._nodes = kept

    def next(self, now: int) -> UsedNode | None:
        """The place to go and look at, or None."""
        due = [
            node
            for node in self._nodes
            if now - node.done_ns >= self._age_ns
            and now - node.seen_ns >= self._age_ns
            and now >= node.rest_until_ns
        ]
        return min(due, key=lambda node: node.seen_ns, default=None)
