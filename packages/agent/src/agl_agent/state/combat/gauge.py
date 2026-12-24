"""From the figures on a bar to numbers, or to the reason why there are none (Issue #135).

What was read has to look like `current/maximum`, sit in the middle of the bar without a hole in
it, not exceed the maximum, agree with how far the bar is filled, and keep the maximum of the
looks before. Anything else is unknown and says why; a number is never guessed. The one repair:
when only the slash was missed and the maximum is known, `62543` can be nothing but 62 of 543, at
half the confidence.
"""

import re
from dataclasses import dataclass
from typing import Final

from agl_agent.state.combat.figures import TEXT_CENTRE, Figures
from agl_contracts import Gauge, GaugeProblem

CENTRE_SLACK: Final = 2.5
"""How far the text's middle may lie from `TEXT_CENTRE`, in pixels. The 216 lines of
`state_obs_tune_v5` stay within 1; a lost figure at one end moves it by 4 (half a figure)."""
WIDEST_HOLE: Final = 5
"""The widest gap between two characters; a lost figure between them leaves 7 or more."""
FILL_SLACK: Final = 0.06
"""How far current / maximum may lie from the filled share. Where no figure hides the end of the
fill the two agree within 0.03 (`state_obs_tune_v5`, `s24-22`, `s20-04`)."""
MAXIMUM_LOOKS: Final = 3
"""How many looks in a row must read the same new maximum before it is believed (0.15 s)."""
REPAIRED: Final = 0.5
"""What a repaired slash multiplies the confidence by."""

_FORMAT: Final = re.compile(r"(0|[1-9]\d*)/(0|[1-9]\d*)")
"""`0/0` is real: a groundhog has no energy (`recordings/i60/s14-04` frame 911)."""


@dataclass(frozen=True, slots=True)
class Bar:
    """One bar as measured in one frame: its figures and its filled share."""

    figures: Figures | None
    filled: tuple[float, float]
    """The least and the greatest share of the bar that may be filled. They are apart when figures
    cover the end of the fill."""


def unknown(problem: GaugeProblem, text: str = "") -> Gauge:
    return Gauge(confidence=0.0, problem=problem, text=text)


def judge(bar: Bar, known_maximum: int | None = None) -> Gauge:
    """The numbers on the bar. `known_maximum` only repairs a missed slash; whether a new maximum
    is to be believed is for `GaugeMemory`."""
    figures = bar.figures
    if figures is None:
        return unknown(GaugeProblem.NOT_READ)
    text = figures.text
    numbers, factor = _numbers(text), 1.0
    if numbers is None and known_maximum is not None:
        numbers, factor = _with_slash(text, known_maximum), REPAIRED
    if numbers is None:
        return unknown(GaugeProblem.BAD_FORMAT, text)
    if abs(figures.centre - TEXT_CENTRE) > CENTRE_SLACK:
        return unknown(GaugeProblem.OFF_CENTRE, text)
    if factor == 1.0 and figures.hole > WIDEST_HOLE:  # a missed slash leaves one by itself
        return unknown(GaugeProblem.HOLE, text)
    current, maximum = numbers
    if current > maximum:
        return unknown(GaugeProblem.OVER_MAXIMUM, text)
    share = 0.0 if maximum == 0 else current / maximum
    least, greatest = bar.filled
    if not least - FILL_SLACK <= share <= greatest + FILL_SLACK:
        return unknown(GaugeProblem.BAR_DISAGREES, text)
    confidence = round(max(0.0, min(1.0, figures.likeness)) * factor, 3)
    return Gauge(current=current, maximum=maximum, confidence=confidence, text=text)


def _numbers(text: str) -> tuple[int, int] | None:
    match = _FORMAT.fullmatch(text)
    return None if match is None else (int(match[1]), int(match[2]))


def _with_slash(text: str, maximum: int) -> tuple[int, int] | None:
    """`62543` with a maximum of 543 is 62/543; None when the text does not end in the maximum."""
    tail = str(maximum)
    if not text.isdecimal() or not text.endswith(tail):
        return None
    return _numbers(f"{text[: -len(tail)]}/{tail}")


class GaugeMemory:
    """One bar across looks: a maximum never seen on it before has to be read `MAXIMUM_LOOKS` times
    in a row before its numbers count. Changing back to an earlier one counts at once: the player's
    maximum energy goes to and fro as the gathering tool comes and goes (352 and 319)."""

    def __init__(self) -> None:
        self._maximum: int | None = None
        self._believed: set[int] = set()
        self._candidate: int | None = None
        self._seen = 0

    @property
    def maximum(self) -> int | None:
        """The maximum believed now; None before the first one."""
        return self._maximum

    def look(self, bar: Bar) -> Gauge:
        gauge = judge(bar, self._maximum)
        if gauge.maximum is None:
            return gauge  # says nothing about the maximum: neither for nor against a new one
        if gauge.maximum in self._believed:
            self._maximum, self._candidate, self._seen = gauge.maximum, None, 0
            return gauge
        if gauge.maximum != self._candidate:
            self._candidate, self._seen = gauge.maximum, 0
        self._seen += 1
        if self._seen < MAXIMUM_LOOKS:
            return unknown(GaugeProblem.NEW_MAXIMUM, gauge.text)
        self._believed.add(gauge.maximum)
        self._maximum, self._candidate, self._seen = gauge.maximum, None, 0
        return gauge

    def forget(self) -> None:
        """Start over, e.g. when the target frame went away."""
        self._believed.clear()
        self._maximum, self._candidate, self._seen = None, None, 0
