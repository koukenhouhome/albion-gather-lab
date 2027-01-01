"""The box that tells about a skill while the pointer is on it (Issue #252).

The box is dark and see-through, 360 pixels wide, and stands left or right of the pointer at any
height. The figures of an active skill always have the same two labels at the first and the last
line, so those are searched for as pictures; everything else has a fixed place from there. The box
of a passive skill has no figures and is found by its two sides. Where the box is needs no text
recogniser, what it says does (docs/modules/gear-details.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr import TextRecognizer
from agl_agent.state import CALIBRATED_SIZE, ClientRect
from agl_io.capture import Frame

type Grey = NDArray[np.uint8]

MIN_CONFIDENCE: Final = 0.7
"""A text with a less certain character than this is unknown."""
_EFFECT_CONFIDENCE: Final = 0.6
"""The long text is for people only, so it may be a little less certain."""

_WIDTH: Final = 360
_LABEL_X: Final = 8
"""From the left edge of the box to the labels, which begin at the edge of their pictures."""
_LABEL_LIKE: Final = 0.85
"""The lowest label of 6 boxes was 0.89; the next best place in the same pictures 0.77."""
_LINE: Final = 22.7
"""From one line of figures to the next."""
_LINE_HEIGHT: Final = 22
_MOST_LINES: Final = 8
_VALUE_X: Final = 140
"""From the left edge of the box to just before the figures."""
_VALUE_WIDTH: Final = 88
_BELOW: Final = 29
"""From the top of the last label to the lower edge of the box."""
_TALLEST: Final = 400
_TOP_EDGE: Final = 30
"""The picture gets this much darker at the upper edge of the box."""
_EDGE_CHECK: Final = 20
"""So many rows above the upper edge must be outside the box."""
_NAME: Final = (10, 25)
"""The name's line: from the upper edge of the box, and its height."""
_KIND: Final = (44, 22)
_KIND_X: Final = 25
"""Past the first kind's little picture, which is read as a letter."""
_EFFECT_Y: Final = 77
_EFFECT_LINE: Final = 22.3
_INK: Final = 90
"""Text in the box is this much brighter than the box; the panel shining through is not."""

_SIDE: Final = 25
"""The picture is this much darker just inside the left and right sides of a box."""
_SIDE_ROWS: Final = 56
"""The lowest box seen, one line of text, is 72 rows high."""
_SIDE_PART: Final = 0.85
"""In so many of these rows both sides must show: what is behind the box may be dark itself."""
_DARK: Final = 90
"""Almost no column inside a box is brighter than this in the middle."""
_PLAIN_EFFECT_Y: Final = 39

_SECONDS: Final = re.compile(r"(\d+(?:\.\d+)?)秒")
_METRES: Final = re.compile(r"(\d+(?:\.\d+)?)米")
_ENERGY: Final = re.compile(r"(\d+(?:\.\d+)?)(%?)")
_KINDS: Final = re.compile(
    r"伤害|治疗|增益|[\u4e00-\u9fff]{2,}?(?=伤害|治疗|增益|[^\u4e00-\u9fff]|$)"
)
"""The three kinds seen so far, which may follow each other without a gap, or any other word."""


@dataclass(frozen=True, slots=True)
class Tooltip:
    """A skill's box. Every text is None when it was not read for certain."""

    rect: ClientRect
    """The whole box. When its upper edge was not found it begins at the first line of figures."""
    name: str | None = None
    kinds: tuple[str, ...] = ()
    """Such as "伤害" or "治疗", as written; empty when unknown."""
    effect: str | None = None
    """The text of what it does, its lines joined. For people: single characters may be wrong."""
    energy: float | None = None
    energy_is_percent: bool | None = None
    """True: `energy` is a percentage of all energy; None when `energy` is unknown."""
    cast_s: float | None = None
    channel_s: float | None = None
    """Also None when the box has no such line: see `has_channel`."""
    has_channel: bool | None = None
    range_m: float | None = None
    cooldown_s: float | None = None


@dataclass(frozen=True, slots=True)
class _Place:
    """Where the parts of a box are; `top` is None when the upper edge was not found."""

    left: int
    top: int | None
    first: int
    last: int

    @property
    def rect(self) -> ClientRect:
        top = self.first if self.top is None else self.top
        return ClientRect(self.left, top, _WIDTH, self.last + _BELOW - top)


def find_tooltip(frame: Frame) -> ClientRect | None:
    """Where the box is, without reading it; None when there is none."""
    place = _find(frame)
    return _find_plain(frame) if place is None else place.rect


def read_tooltip(frame: Frame, recognizer: TextRecognizer) -> Tooltip | None:
    """What the box says; None when there is no box in the picture."""
    place = _find(frame)
    picture = np.max(frame.pixels[..., :3], axis=2).astype(np.uint8)
    if place is None:
        plain = _find_plain(frame)
        return None if plain is None else _read_plain(plain, picture, recognizer)

    def read(x: int, y: float, width: int, height: int) -> str | None:
        left, top = place.left + x, round(y)
        part = picture[top : top + height, left : left + width]
        return read_text(part, recognizer, bright=True, ink=_INK)

    def figure(line: int) -> str:
        y = place.first + line * (place.last - place.first) / (lines - 1)
        return read(_VALUE_X, y, _VALUE_WIDTH, _LINE_HEIGHT) or ""

    lines = round((place.last - place.first) / _LINE) + 1
    energy = _ENERGY.fullmatch(figure(0))
    # Only boxes of four lines and, with a channelled skill, five have been seen. Of any other the
    # middle lines are unknown.
    known = lines in (4, 5)
    name, kinds, effect = None, (), None
    if place.top is not None:
        name = read(_LABEL_X, place.top + _NAME[0], _WIDTH - 2 * _LABEL_X, _NAME[1])
        kind = read(_KIND_X, place.top + _KIND[0], _WIDTH - _KIND_X - _LABEL_X, _KIND[1])
        kinds = tuple(_KINDS.findall(kind or ""))
        start = place.top + _EFFECT_Y
        count = round((place.first - start) / _EFFECT_LINE)
        effect = _read_effect(place.left, start, count, picture, recognizer)
    return Tooltip(
        rect=place.rect,
        name=name,
        kinds=kinds,
        effect=effect,
        energy=None if energy is None else float(energy[1]),
        energy_is_percent=None if energy is None else bool(energy[2]),
        cast_s=_number(_SECONDS, figure(1)) if known else None,
        channel_s=_number(_SECONDS, figure(2)) if lines == 5 else None,
        has_channel=lines == 5 if known else None,
        range_m=_number(_METRES, figure(lines - 2)) if known else None,
        cooldown_s=_number(_SECONDS, figure(lines - 1)),
    )


def read_text(
    part: Grey,
    recognizer: TextRecognizer,
    *,
    bright: bool,
    ink: int = 45,
    min_confidence: float = MIN_CONFIDENCE,
) -> str | None:
    """One line of text without spaces, or None when it is empty or not certain.

    The recogniser misreads short lines with a lot of room around them, so the room is cut off and
    the contrast stretched first. `bright`: the text is brighter than what is behind it."""
    levels = part.astype(np.int16)
    behind = int(np.median(levels))
    marks = (levels - behind if bright else behind - levels) > ink
    columns = np.flatnonzero(marks.any(axis=0))
    if columns.size == 0:
        return None
    line = part[:, max(0, int(columns[0]) - 3) : int(columns[-1]) + 4].astype(np.float32)
    low, high = np.percentile(line, (1, 99.5))
    spread = max(float(high - low), 1.0)
    stretched: Grey = np.clip((line - float(low)) * 255 / spread, 0, 255).astype(np.uint8)
    image: BgrImage = np.asarray(cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    found = recognizer.recognize(image)
    if found.confidence < min_confidence:
        return None
    return "".join(found.text.split()) or None


def grey_of(frame: Frame) -> Grey:
    picture = np.ascontiguousarray(frame.pixels[..., :3])
    return np.asarray(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), dtype=np.uint8)


@cache
def gear_reference(name: str) -> Grey:
    """One of this package's reference pictures, in grey."""
    file = Path(__file__).with_name(name)
    picture = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    if picture is None:
        raise FileNotFoundError(f"a reference picture is missing: {file}")
    return np.asarray(picture, dtype=np.uint8)


def _find(frame: Frame) -> _Place | None:
    if (frame.meta.width, frame.meta.height) != CALIBRATED_SIZE:
        return None
    grey = grey_of(frame)
    found = _best(grey, "tooltip_energy.png")
    if found is None:
        return None
    x, first = found
    # The other label stands in the same column, a few lines below.
    below = grey[first + _LINE_HEIGHT : first + round(_MOST_LINES * _LINE), x - 1 : x + 75]
    last = _best(below, "tooltip_cooldown.png")
    left = x - _LABEL_X
    if last is None or left < 0:
        return None
    top = _top_edge(grey, left, first)
    return _Place(left, top, first, first + _LINE_HEIGHT + last[1])


def _best(grey: Grey, name: str) -> tuple[int, int] | None:
    label = gear_reference(name)
    if grey.shape[0] < label.shape[0] or grey.shape[1] < label.shape[1]:
        return None
    _, likeness, _, place = cv2.minMaxLoc(cv2.matchTemplate(grey, label, cv2.TM_CCOEFF_NORMED))
    return (int(place[0]), int(place[1])) if likeness >= _LABEL_LIKE else None


def _top_edge(grey: Grey, left: int, first: int) -> int | None:
    """Where the picture gets darker across the whole width of the box."""
    start = max(0, first - _TALLEST)
    part = grey[start:first, left : left + _WIDTH].astype(np.int16)
    drop = np.median(part[:-3] - part[3:], axis=1)
    if drop.size == 0 or drop.max() < _TOP_EDGE:
        return None
    # Three rows apart, the drop is complete in the rows just above the edge.
    top = start + int(np.flatnonzero(drop >= drop.max() * 0.9)[-1]) + 1
    # When the upper edge is above the picture, an edge of the panel behind the box may look like
    # it; the sides of the box then go on above it.
    if top > 2 and _has_sides(grey[max(0, top - _EDGE_CHECK) : top - 2], left):
        return None
    return top


def _has_sides(part: Grey, left: int) -> bool:
    """Whether most of these rows are darker inside both sides of a box that begins at `left`."""
    right = left + _WIDTH
    if left < 2 or right + 2 > part.shape[1]:
        return False
    rows = part.astype(np.int16)
    into = rows[:, left - 2] - rows[:, left + 1] > _SIDE
    out = rows[:, right + 1] - rows[:, right - 2] > _SIDE
    return bool((into & out).mean() > 0.5)


def _find_plain(frame: Frame) -> ClientRect | None:
    """A box by its two sides, as far apart as a box is wide, and darker inside."""
    if (frame.meta.width, frame.meta.height) != CALIBRATED_SIZE:
        return None
    grey = grey_of(frame).astype(np.int16)
    darker = grey[:, :-3] - grey[:, 3:]  # at x: how much darker x + 3 is than x
    # The left side of a box at x + 2 and its right side: x + 1 + _WIDTH is the last column inside.
    sides = (darker[:, :-_WIDTH] > _SIDE) & (darker[:, _WIDTH:] < -_SIDE)
    part = cv2.boxFilter(sides.astype(np.float32), -1, (1, _SIDE_ROWS))
    _, most, _, (x, y) = cv2.minMaxLoc(part)
    if most < _SIDE_PART:
        return None
    # A sharp side shows at three columns in a row; the middle one is two before the box.
    x = round(float(np.flatnonzero(part[y, x : x + 3] >= most).mean())) + int(x)
    rows = np.flatnonzero(part[:, x] >= _SIDE_PART)
    rows = rows[np.abs(rows - y) <= _TALLEST]
    half = _SIDE_ROWS // 2
    top, bottom = max(0, int(rows[0]) - half), int(rows[-1]) + half
    inside = np.flatnonzero(sides[top:bottom, x])
    top, bottom = top + int(inside[0]), top + int(inside[-1]) + 1
    # A row of things in the bag has such sides, too, but bright gaps, and not every panel has an
    # upper and a lower edge at the ends of its sides.
    strip = grey[:, x + 2 : x + 2 + _WIDTH]
    brightest = np.percentile(np.median(strip[top:bottom], axis=0), 95)
    if brightest > _DARK or not (_edge(strip, top) and _edge(-strip, bottom)):
        return None
    return ClientRect(x + 2, top, _WIDTH, bottom - top)


def _edge(strip: NDArray[np.int16], y: int) -> bool:
    """Whether the strip gets darker downwards at about y, across most of its width."""
    part = strip[max(0, y - 6) : y + 6]
    return bool(np.median(part[:-3] - part[3:], axis=1).max() >= _TOP_EDGE)


def _read_plain(box: ClientRect, picture: Grey, recognizer: TextRecognizer) -> Tooltip:
    """A box without figures. Only one has been seen, a passive skill's: a name and the effect."""
    left, width = box.x + _LABEL_X, _WIDTH - 2 * _LABEL_X
    top = box.y + _NAME[0]
    name = picture[top : top + _NAME[1], left : left + width]
    lines = round((box.height - _PLAIN_EFFECT_Y) / _EFFECT_LINE - 0.3)
    return Tooltip(
        rect=box,
        name=read_text(name, recognizer, bright=True, ink=_INK),
        effect=_read_effect(box.x, box.y + _PLAIN_EFFECT_Y, lines, picture, recognizer),
    )


def _read_effect(
    left: int, top: int, lines: int, picture: Grey, recognizer: TextRecognizer
) -> str | None:
    """All lines or nothing: half a description would mislead."""
    texts: list[str] = []
    x = slice(left + _LABEL_X - 2, left + _WIDTH - 4)
    for line in range(lines):
        y = round(top + line * _EFFECT_LINE)
        part = picture[y : y + _LINE_HEIGHT, x]
        if (part.astype(np.int16) - int(np.median(part))).max() <= _INK:
            continue  # an empty line between two paragraphs
        text = read_text(part, recognizer, bright=True, ink=_INK, min_confidence=_EFFECT_CONFIDENCE)
        if text is None:
            return None
        texts.append(text)
    return "".join(texts) or None


def _number(pattern: re.Pattern[str], text: str) -> float | None:
    found = pattern.fullmatch(text)
    return None if found is None else float(found[1])
