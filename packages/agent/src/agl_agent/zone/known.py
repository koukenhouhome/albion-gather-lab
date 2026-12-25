"""The zones with a kept picture, and telling which of them a line names (Issue #92).

The name is compared window by window, each about two letters wide, and the least alike window
decides: over a whole name one other word would hardly show. The windows slide by quarter pixels,
because the name does not stand on whole pixels, and over the whole field, because its place
depends on the number of players online.

Measured on the recordings i46 to i106 (docs/trials/2026-12-25-zone-line.md): the right name scores
0.85 or more in 99.6 % of the lines and 0.68 at least, another name 0.26 at most. Two names that
differ in one rounded letter (o for u, c for e) would score up to 0.92 and be taken for each other.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.nodes.detector import BgrImage
from agl_agent.zone.line import NAME_END, NAME_ROWS, Ink, ZoneLine, load_line_picture, read_line

_FINE: Final = 4
"""Steps per pixel when two names are laid over each other."""
_WINDOW: Final = 12
"""Pixels: about two letters."""
_MARGIN: Final = 3
"""Blank columns kept on both sides of a name."""
_EXTRA_WINDOW: Final = 12
_EXTRA_INK: Final = 8.0
"""More ink than this in so many columns outside the known name is another word."""
_ROUGH: Final = 0.5
"""Names less alike than this as a whole are not compared window by window."""


@dataclass(frozen=True, slots=True)
class KnownZone:
    """A zone's name with a picture of the line that shows it."""

    name: str
    tier: int | None
    picture: BgrImage
    """The whole strip, as `ZoneLine.picture`."""


@dataclass(frozen=True, slots=True)
class ZoneMatch:
    zone: KnownZone
    likeness: float
    """Of the least alike window, 0 to 1."""


@dataclass(frozen=True, slots=True)
class _Name:
    """A known name's ink, cut out and stretched to `_FINE` steps per pixel."""

    zone: KnownZone
    ink: Ink
    fine: Ink


_BUILT_IN: Final = (
    ("Prospector's Hope", 3, "prospectors_hope.png"),
    ("Prospector's Hope", 3, "prospectors_hope_2.png"),
    ("Fractured Ground", 3, "fractured_ground.png"),
    ("Fractured Ground", 3, "fractured_ground_2.png"),
    ("Steppe Cross", 2, "steppe_cross.png"),
)
"""Checked by eye against the recordings (docs/trials/2026-12-25-zone-line.md), so these zones are
known without the text recogniser. The second pictures are from lines laid out for a player count
of one digit: there Prospector's Hope stands on other fractions of a pixel, and Fractured Ground is
written larger."""


def built_in_zones() -> tuple[KnownZone, ...]:
    folder = Path(__file__).parent / "zones"
    return tuple(
        KnownZone(name, tier, load_line_picture(folder / file)) for name, tier, file in _BUILT_IN
    )


class KnownZones:
    """Every zone that can be told by its picture; `add` one more at any time."""

    def __init__(self, zones: Iterable[KnownZone] = ()) -> None:
        """Pictures whose name cannot be found are left out."""
        self._names: list[_Name] = []
        for zone in zones:
            self.add(zone)

    def __iter__(self) -> Iterator[KnownZone]:
        return (entry.zone for entry in self._names)

    def add(self, zone: KnownZone) -> bool:
        """A zone may have several pictures. False: this one shows no name."""
        line = read_line(zone.picture)
        ink = None if line is None else _cut_name(line)
        if ink is None:
            return False
        self._names.append(_Name(zone, ink, _stretch(ink)))
        return True

    def match(self, line: ZoneLine, at_least: float, name: str | None = None) -> ZoneMatch | None:
        """The zone whose picture is most alike, and at least so much. With `name` only that zone's
        pictures are compared."""
        field = np.pad(line.ink[NAME_ROWS, line.name_from - _MARGIN : NAME_END], ((0, 0), (0, 4)))
        best: ZoneMatch | None = None
        for entry in self._names:
            if name is not None and entry.zone.name != name:
                continue
            likeness = _compare(field, entry)
            if likeness >= at_least and (best is None or likeness > best.likeness):
                best = ZoneMatch(entry.zone, likeness)
        return best


def _cut_name(line: ZoneLine) -> Ink | None:
    span = line.name_span
    if span is None or span[1] - span[0] < _WINDOW:
        return None
    return line.ink[NAME_ROWS, span[0] - _MARGIN : span[1] + _MARGIN].copy()


def _stretch(ink: Ink) -> Ink:
    fine = cv2.resize(ink, None, fx=_FINE, fy=1, interpolation=cv2.INTER_LINEAR)
    return np.asarray(fine, dtype=np.float32)


def _compare(field: Ink, known: _Name) -> float:
    width = known.ink.shape[1]
    if field.shape[1] < width:
        return 0.0
    rough = cv2.matchTemplate(field, known.ink, cv2.TM_CCOEFF_NORMED)[0]
    at = int(rough.argmax())
    if rough[at] < _ROUGH:
        return 0.0
    if _outside(field, at, width) > _EXTRA_INK:
        return 0.0
    start = max(at - 1, 0)
    near = _stretch(field[:, start : at + width + 1])
    shifts = range(near.shape[1] - known.fine.shape[1] + 1)
    likeness = max(
        _worst_window(near[:, shift : shift + known.fine.shape[1]], known.fine) for shift in shifts
    )
    return min(max(likeness, 0.0), 1.0)


def _outside(field: Ink, at: int, width: int) -> float:
    """The most ink in `_EXTRA_WINDOW` columns before or after the name."""
    columns = field.sum(axis=0)
    sides = (columns[: max(at - 1, 0)], columns[at + width + 1 :])
    window = np.ones(_EXTRA_WINDOW)
    return max(float(np.convolve(side, window).max()) if side.size else 0.0 for side in sides)


def _worst_window(a: Ink, b: Ink) -> float:
    """The lowest correlation of `a` and `b` in any `_WINDOW`."""
    kernel = np.ones(_WINDOW * _FINE)
    count = a.shape[0] * kernel.size

    def total(values: Ink) -> NDArray[np.float64]:
        return np.convolve(values.sum(axis=0, dtype=np.float64), kernel, "valid")[::_FINE]

    sum_a, sum_b = total(a), total(b)
    spread_a = total(a * a) - sum_a * sum_a / count
    spread_b = total(b * b) - sum_b * sum_b / count
    together = total(a * b) - sum_a * sum_b / count
    return float((together / np.sqrt(np.maximum(spread_a * spread_b, 1e-9))).min())
