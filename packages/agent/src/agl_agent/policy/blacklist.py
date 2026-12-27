"""Targets the agent gave up on, by world position, for a while (Issue #89, criterion 8).

A node the character cannot reach stays unreachable from the same side, so the agent must not
pick it again at once. Screen positions move as the character walks, so entries are kept in
world pixels (`agl_agent.motion`). They expire: nodes grow back one to two minutes after
being gathered (docs/game/gathering.md), and the way may be clear from elsewhere later.
"""

from dataclasses import dataclass

from agl_agent.motion import WorldPoint


@dataclass(frozen=True, slots=True)
class Entry:
    place: WorldPoint
    until_ns: int
    """Monotonic time the entry expires."""


class Blacklist:
    """World places to leave alone until they expire. Not thread safe."""

    def __init__(self, ttl_s: float, radius_px: float) -> None:
        if ttl_s <= 0 or radius_px <= 0:
            raise ValueError("ttl and radius must be positive")
        self._ttl_ns = round(ttl_s * 1e9)
        self._radius = radius_px
        self._entries: list[Entry] = []

    def add(self, place: WorldPoint, now_ns: int, ttl_s: float | None = None) -> None:
        """Leave `place` alone, for `ttl_s` seconds instead of the usual time when given."""
        ttl_ns = self._ttl_ns if ttl_s is None else round(ttl_s * 1e9)
        self._entries.append(Entry(place, now_ns + ttl_ns))

    def blocks(self, place: WorldPoint, now_ns: int) -> bool:
        """Whether `place` is within the radius of an entry that has not expired."""
        self._entries = [e for e in self._entries if e.until_ns > now_ns]
        return any(e.place.distance(place) <= self._radius for e in self._entries)

    def entries(self, now_ns: int) -> tuple[Entry, ...]:
        self._entries = [e for e in self._entries if e.until_ns > now_ns]
        return tuple(self._entries)
