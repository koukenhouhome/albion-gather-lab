"""What the casts of the creatures say about the skills to come (Issue #243).

The area of a skill on the ground (`agl_agent.telegraph`) says where not to stand, but leaves and
smoke may hide it, and it is not seen while the character walks. The bar under the creature
(`agl_agent.state.combat.cast_bar`) is always seen and says when the skill goes out, but not where.
Together:

- an area that is seen gets its time from the bar;
- a cast without one, once the bar has been rising for a moment, counts as the largest circle
  around the place where the character stood when it began and a strip from the creature to there.
  A walk out of both leads out of every shape measured so far but the arrow fan.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final

from agl_agent.motion import Shift
from agl_agent.state.combat.cast_bar import CastBar
from agl_agent.telegraph import FEET, SQUASH, Kind, Skill, Telegraph

UNSEEN_CIRCLE_PX: Final = 132.0
UNSEEN_STRIP: Final = (600.0, 34.0)
"""Length and half the width."""
BLIND_FROM: Final = 0.15
"""A bar filled this far, and no area seen: it is not going to be."""
GONE_S: Final = 0.5
"""A bar not seen for this long: that cast is over."""
USUAL_S: Final = 2.0
"""How long a cast takes, until the bar has been seen rising."""
FOLLOWS_FROM: Final = 0.8
FOLLOWS_PX: Final = 300.0
FLIES_S: Final = 1.4
"""The fireball of the strong bar: from when to walk, how far, and how long it flies."""


@dataclass(slots=True)
class _Cast:
    strong: bool
    since_s: float
    first: float
    seen_s: float
    filled: float
    moved: tuple[float, float] | None = (0.0, 0.0)
    """How far the picture has moved since; None when that is not known."""
    shown: bool = False
    """Its area has been seen."""


class Casts:
    """One step per new frame of a fight. Not thread safe."""

    def __init__(self, follows: bool = False) -> None:
        """`follows`: walk away from the fireball of the strong bar too."""
        self._follows = follows
        self._cast: _Cast | None = None

    def reset(self) -> None:
        self._cast = None

    def see(
        self,
        bars: Sequence[CastBar],
        at_s: float,
        shift: Shift | None,
        area: Telegraph | None,
    ) -> tuple[Telegraph, ...]:
        """The areas not to stand in. `shift`: how the picture moved since the last frame;
        `area`: the one seen on the ground."""
        cast = self._cast
        if cast is not None and cast.moved is not None:
            x, y = cast.moved
            cast.moved = None if shift is None else (x + shift.dx, y + shift.dy)
        bar = max(bars, key=lambda bar: bar.score, default=None)
        if bar is not None:
            cast = self._take_in(bar, at_s)
        elif cast is not None and at_s - cast.seen_s > GONE_S:
            cast = self._cast = None
        if cast is None:
            return () if area is None else (area,)
        left_s = self._left_s(cast, at_s)
        if area is not None:
            cast.shown = True
            if left_s is None:
                return (area,)
            return (replace(area, age_s=area.skill.lasts_s - left_s),)
        if cast.shown or cast.moved is None or left_s is None or bar is None:
            return ()
        x, y = FEET.x + cast.moved[0], FEET.y + cast.moved[1]
        if cast.strong:
            if not self._follows or cast.filled < FOLLOWS_FROM:
                return ()
            ball = Skill("fireball", Kind.CIRCLE, FOLLOWS_PX, lasts_s=left_s + FLIES_S)
            return (Telegraph(ball, x, y, 0.0, bar.score),)
        if cast.filled < BLIND_FROM:
            return ()
        circle = Skill("unseen circle", Kind.CIRCLE, UNSEEN_CIRCLE_PX, lasts_s=left_s)
        strip = Skill("unseen strip", Kind.STRIP, *UNSEEN_STRIP, lasts_s=left_s)
        aim = math.degrees(math.atan2((y - bar.feet.y) / SQUASH, x - bar.feet.x))
        return (
            Telegraph(circle, x, y, 0.0, bar.score),
            Telegraph(strip, bar.feet.x, bar.feet.y, aim, bar.score),
        )

    def _take_in(self, bar: CastBar, at_s: float) -> _Cast:
        cast = self._cast
        if (
            cast is None
            or cast.strong != bar.strong
            or at_s - cast.seen_s > GONE_S
            or bar.filled < cast.filled - 0.15
        ):
            cast = self._cast = _Cast(bar.strong, at_s, bar.filled, at_s, bar.filled)
        cast.seen_s, cast.filled = at_s, max(cast.filled, bar.filled)
        return cast

    @staticmethod
    def _left_s(cast: _Cast, at_s: float) -> float | None:
        """Until the skill goes out; None for a bar that does not rise."""
        if cast.filled <= cast.first:
            return None
        took_s, rose = cast.seen_s - cast.since_s, cast.filled - cast.first
        whole_s = took_s / rose if took_s >= 0.15 and rose >= 0.05 else USUAL_S
        return max(0.0, (1 - cast.filled) * min(whole_s, 3.0) - (at_s - cast.seen_s))
