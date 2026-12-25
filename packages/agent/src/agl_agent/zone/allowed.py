"""Where the agent may defend itself (Issues #92 and #140).

The list is code on purpose: a change to it is reviewed and tested like any other safety limit
(ADR 0014, decision 3), and nothing the program learns by itself can add to it.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Final

from agl_contracts import ZoneReading

SELF_DEFENCE_ZONES: Final = frozenset({"Prospector's Hope"})
"""The names exactly as the game writes them."""


def in_allowed_zone(
    reading: ZoneReading | None, allowed: Collection[str] = SELF_DEFENCE_ZONES
) -> bool:
    """Whether the player is known to be in one of `allowed`. An unknown zone is not."""
    return reading is not None and reading.name is not None and reading.name in allowed
