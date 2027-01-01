"""The panel that opens on a click on a piece of gear: which skills it offers (Issue #252).

The panel always stands in the same place. Its skills are rows of round cells at fixed distances;
only the height of the first row differs a little between items, and the content can be scrolled,
so the rows are searched for along the columns of the cells. Cells, the chosen one and locks are
told by their shapes, without a text recogniser; only `ItemText` needs one
(docs/modules/gear-details.md).

Nothing here sends input. `UNEQUIP_RECT` is the button that takes the item off: whoever clicks in
the panel must keep out of it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.gear.tooltip import Grey, find_tooltip, gear_reference, grey_of, read_text
from agl_agent.ocr import TextRecognizer
from agl_agent.state import CALIBRATED_SIZE, ClientRect
from agl_contracts import ClientPoint
from agl_io.capture import Frame

PANEL_RECT: Final = ClientRect(698, 278, 524, 524)
"""The whole panel."""
UNEQUIP_RECT: Final = ClientRect(714, 366, 117, 42)
"""The button under the item's picture, "卸下" on worn gear, with two pixels around it."""
CLOSE_POINT: Final = ClientPoint(x=1189, y=310)
"""The cross that closes the panel."""

SLOTS: Final = {
    "头部": "head",
    "披风": "cape",
    "主手": "main_hand",
    "胸甲": "chest",
    "鞋子": "shoes",
}
"""What the panel calls a slot and its name in Issue #249. Only the ones seen so far."""

_CELL_X: Final = 878
_CELL_STEP: Final = 54
_MOST_CELLS: Final = 6
_ROW_STEP: Final = 72
_ROWS_Y: Final = (441, 724)
"""Between these a whole row fits into the part of the panel that scrolls."""
_CELL_HALF: Final = 25
_SKILLS_AREA: Final = (760, 414, 413, 343)
"""The part of the panel that scrolls: x, y, width, height."""
_RING: Final = (18, 25)
"""The metal ring of a cell lies between these radii; inside is the skill's own picture."""
_SELECTED_AT: Final = ((-12, -32), (-12, 17))
"""The two arrow heads of the chosen cell, from its centre."""
_LOCK_AT: Final = (-8, 8)
_RING_LIKE: Final = 0.75
"""0.84 to 1.00 on 36 cells in full view; anything else in the same columns was at most 0.63."""
_SELECTED_LIKE: Final = 0.6
"""The better arrow head had 0.77 to 1.00 on 15 chosen cells, and at most 0.46 elsewhere."""
_LOCK_LIKE: Final = 0.8
"""1.00 on the locks (all of one item), at most 0.55 elsewhere."""

_CLOSE_AT: Final = (1176, 297)
_BUTTON_AT: Final = (716, 368)
_BUTTON_TEXT: Final = ClientRect(34, 6, 46, 26)
"""The word on the button, left out of the comparison: it may differ for gear in the bag."""
_PANEL_LIKE: Final = 0.85

_PASSIVE: Final = "-"
_KEYS: Final = "QWERDF" + _PASSIVE
"""What `details_keys.png` shows, from the left, `_KEY_WIDTH` pixels each: the letters, and the bare
frame at their place in a passive row."""
_KEY_WIDTH: Final = 11
_KEY_AT: Final = (797, 8)
"""Where the letter is: client x, and y from the row's centre."""
_KEY_LIKE: Final = 0.85
_KEY_CLEAR: Final = 0.03
_BADGE: Final = ClientRect(760, -25, 52, 50)
"""The small picture left of a row with its key, y from the row's centre."""

_SCROLL_X: Final = 1184
_SCROLL_Y: Final = (405, 760)
_SCROLL_TOP: Final = 412
"""Where the upper arrow's picture begins when nothing is scrolled."""
_SCROLL_LIKE: Final = 0.75

_NAME_RECT: Final = ClientRect(849, 300, 320, 21)
_LINES_Y: Final = (358, 376, 393)
_LINE_SIZE: Final = (165, 18)
_COLUMNS_X: Final = (849, 1019)
_DURABILITY_RECT: Final = ClientRect(1022, 765, 133, 22)
"""Wide enough for 100 %, which begins further left."""
_POWER: Final = re.compile(r"物品强度[：:](\d+)")
_QUALITY: Final = re.compile(r"品质[：:](\S+)")
_SLOT: Final = re.compile(r"槽位[：:](\S+)")
_WEIGHT: Final = re.compile(r"重量[：:](\d+\.\d)公斤.*")
_DURABILITY: Final = re.compile(r"耐久度[：:](\d{1,3})%")


@dataclass(frozen=True, slots=True)
class SkillCell:
    """One skill of a row. None means that the skill's box hides what would tell."""

    center: ClientPoint
    """Where to point or click."""
    selected: bool | None
    locked: bool | None


@dataclass(frozen=True, slots=True)
class SkillRow:
    """The skills of one key, from left to right."""

    key: str | None
    """One of "QWERDF"; None for a passive row and when the letter was not read for certain."""
    passive: bool | None
    """Whether the row has no key; None when that is not known."""
    cells: tuple[SkillCell, ...]
    complete: bool
    """False when a skill's box may hide further cells at the right end."""

    @property
    def selected(self) -> int | None:
        """The index in `cells` of the chosen skill, or None when it is not seen."""
        return next((i for i, cell in enumerate(self.cells) if cell.selected), None)


@dataclass(frozen=True, slots=True)
class ItemText:
    """What the panel's fixed lines say; None for what is absent or was not read for certain."""

    name: str | None
    quality: str | None
    slot: str | None
    """As in Issue #249, for example "main_hand"; None also for a word not in `SLOTS`."""
    power: int | None
    weight_kg: float | None
    durability: int | None
    """In percent."""


@dataclass(frozen=True, slots=True)
class ItemDetails:
    """The open panel."""

    rows: tuple[SkillRow, ...]
    """The rows in full view, from the top. Unless `at_top` is True there may be more above."""
    at_top: bool | None
    """Whether the content is scrolled to its top; None when the scroll bar is not recognised."""
    covered: bool
    """A skill's box lies over the skills and may hide whole rows: move the pointer away."""
    text: ItemText | None
    """None without a text recogniser."""


def read_details(frame: Frame, recognizer: TextRecognizer | None = None) -> ItemDetails | None:
    """What the panel shows, or None when no panel is recognised."""
    if (frame.meta.width, frame.meta.height) != CALIBRATED_SIZE:
        return None
    grey = grey_of(frame)
    if not _is_open(grey):
        return None
    box = find_tooltip(frame)
    rows = (_row(grey, y, box) for y in _row_heights(grey))
    return ItemDetails(
        # A mark with neither a cell nor a skill's box to its left is no row.
        rows=tuple(row for row in rows if row.cells),
        at_top=_at_top(grey),
        covered=_overlaps(box, *_SKILLS_AREA),
        text=None if recognizer is None else _read_item(grey, box, recognizer),
    )


def _is_open(grey: Grey) -> bool:
    """One of the two is enough: a skill's box may cover the other."""
    close = gear_reference("details_close.png")
    button = gear_reference("details_button.png")
    return (
        _likeness(grey, close, *_CLOSE_AT, 1) >= _PANEL_LIKE
        or _likeness(grey, button, *_BUTTON_AT, 1, _button_mask()) >= _PANEL_LIKE
    )


def _at_top(grey: Grey) -> bool | None:
    arrow = gear_reference("details_scroll.png")
    part = grey[slice(*_SCROLL_Y), _SCROLL_X - 1 : _SCROLL_X + arrow.shape[1] + 1]
    _, likeness, _, place = cv2.minMaxLoc(cv2.matchTemplate(part, arrow, cv2.TM_CCOEFF_NORMED))
    if likeness < _SCROLL_LIKE:
        return None
    return abs(int(place[1]) + _SCROLL_Y[0] - _SCROLL_TOP) <= 2


def _row_heights(grey: Grey) -> Iterator[int]:
    """The centres of the rows, from the top. Any cell of a row will do: a skill's box may cover
    the first ones."""
    first, last = _ROWS_Y
    scores = np.zeros(last - first + 1, dtype=np.float32)
    left, right = _CELL_X, _CELL_X + (_MOST_CELLS - 1) * _CELL_STEP
    # Each mark is compared everywhere at once, the way `_is_cell` does it at one place.
    for picture, (dx, dy), mask, alike in _marks():
        height, width = picture.shape
        part = grey[first + dy : last + dy + height, left + dx - 1 : right + dx + width + 1]
        found = _compare(part, picture, mask)
        for i in range(_MOST_CELLS):
            column = found[:, i * _CELL_STEP : i * _CELL_STEP + 3].max(axis=1)
            scores = np.maximum(scores, column / alike)
    y = 0
    while y < scores.size:
        if scores[y] >= 1:
            best = y + int(scores[y : y + _ROW_STEP // 2].argmax())
            yield first + best
            y = best + _ROW_STEP // 2
        else:
            y += 1


def _marks() -> tuple[tuple[Grey, tuple[int, int], NDArray[np.float32] | None, float], ...]:
    """What tells a cell: the picture, its corner from the cell's centre, its mask and the
    likeness it needs."""
    return (
        (gear_reference("details_cell.png"), (-_CELL_HALF, -_CELL_HALF), _ring_mask(), _RING_LIKE),
        (gear_reference("details_selected_top.png"), _SELECTED_AT[0], None, _SELECTED_LIKE),
        (gear_reference("details_selected_bottom.png"), _SELECTED_AT[1], None, _SELECTED_LIKE),
        (gear_reference("details_lock.png"), _LOCK_AT, None, _LOCK_LIKE),
    )


def _is_cell(grey: Grey, x: int, y: int) -> bool:
    """One mark is enough: a skill's box may cover the others."""
    return any(
        _likeness(grey, picture, x + dx, y + dy, 1, mask) >= alike
        for picture, (dx, dy), mask, alike in _marks()
    )


def _row(grey: Grey, y: int, box: ClientRect | None) -> SkillRow:
    xs = [_CELL_X + i * _CELL_STEP for i in range(_MOST_CELLS)]
    seen = [_is_cell(grey, x, y) for x in xs]
    hidden = [_overlaps(box, x - _CELL_HALF, y - 32, 2 * _CELL_HALF, 65) for x in xs]
    # A row has no gaps: what is left of a seen cell is a cell, too, seen or not.
    count = max(
        (
            i + 1
            for i in range(_MOST_CELLS)
            if seen[i] and all(seen[j] or hidden[j] for j in range(i))
        ),
        default=0,
    )
    chosen = [_selected(grey, x, y) >= _SELECTED_LIKE for x in xs[:count]]
    cells: list[SkillCell] = []
    for i, x in enumerate(xs[:count]):
        locked = _lock(grey, x, y) >= _LOCK_LIKE
        lock_hidden = _overlaps(box, x - 8, y + 8, 18, 25)
        cells.append(
            SkillCell(
                center=ClientPoint(x=x, y=y),
                # Only one skill of a row is active, so a seen one settles the others.
                selected=chosen[i] if any(chosen) or not hidden[i] else None,
                locked=True if locked else None if lock_hidden else False,
            )
        )
    key, passive = _read_key(grey, y, box)
    complete = count == _MOST_CELLS or not hidden[count]
    return SkillRow(key=key, passive=passive, cells=tuple(cells), complete=complete)


def _read_key(grey: Grey, y: int, box: ClientRect | None) -> tuple[str | None, bool | None]:
    if _overlaps(box, _BADGE.x, y + _BADGE.y, _BADGE.width, _BADGE.height):
        return None, None
    sheet = gear_reference("details_keys.png")
    x, below = _KEY_AT
    scores = {
        key: _likeness(grey, sheet[:, i * _KEY_WIDTH : (i + 1) * _KEY_WIDTH], x, y + below, 1)
        for i, key in enumerate(_KEYS)
    }
    best, second = sorted(scores, key=lambda key: -scores[key])[:2]
    if scores[best] < _KEY_LIKE or scores[best] - scores[second] < _KEY_CLEAR:
        return None, None
    return (None, True) if best == _PASSIVE else (best, False)


def _selected(grey: Grey, x: int, y: int) -> float:
    """One arrow head is enough: a skill's box may cover the other."""
    names = ("details_selected_top.png", "details_selected_bottom.png")
    return max(
        _likeness(grey, gear_reference(name), x + dx, y + dy, 1)
        for name, (dx, dy) in zip(names, _SELECTED_AT, strict=True)
    )


def _lock(grey: Grey, x: int, y: int) -> float:
    return _likeness(grey, gear_reference("details_lock.png"), x + _LOCK_AT[0], y + _LOCK_AT[1], 1)


def _likeness(
    grey: Grey, picture: Grey, x: int, y: int, reach: int, mask: NDArray[np.float32] | None = None
) -> float:
    """How alike the picture is to the frame around (x, y), its top left corner, at best within
    `reach` pixels (normalised correlation, -1 to 1)."""
    height, width = picture.shape
    part = grey[y - reach : y + height + reach, x - reach : x + width + reach]
    return float(_compare(part, picture, mask).max())


def _compare(part: Grey, picture: Grey, mask: NDArray[np.float32] | None) -> NDArray[np.float32]:
    found = cv2.matchTemplate(
        part.astype(np.float32), picture.astype(np.float32), cv2.TM_CCOEFF_NORMED, mask=mask
    )
    # A part without any contrast gives no number, or an infinite one.
    return np.nan_to_num(found, nan=-1, posinf=-1, neginf=-1).astype(np.float32)


@cache
def _ring_mask() -> NDArray[np.float32]:
    away = np.arange(-_CELL_HALF, _CELL_HALF + 1)
    radius = np.hypot(*np.meshgrid(away, away))
    return ((radius >= _RING[0]) & (radius <= _RING[1])).astype(np.float32)


@cache
def _button_mask() -> NDArray[np.float32]:
    mask = np.ones(gear_reference("details_button.png").shape, dtype=np.float32)
    word = _BUTTON_TEXT
    mask[word.y : word.y + word.height, word.x : word.x + word.width] = 0
    return mask


def _overlaps(box: ClientRect | None, x: int, y: int, width: int, height: int) -> bool:
    return (
        box is not None
        and x < box.x + box.width
        and box.x < x + width
        and y < box.y + box.height
        and box.y < y + height
    )


def _read_item(grey: Grey, box: ClientRect | None, recognizer: TextRecognizer) -> ItemText:
    def read(rect: ClientRect) -> str:
        if _overlaps(box, rect.x, rect.y, rect.width, rect.height):
            return ""
        part = grey[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]
        bright = rect is _DURABILITY_RECT  # light on the dark frame; the rest dark on light
        return read_text(part, recognizer, bright=bright) or ""

    # Which line says what differs: a potion has neither quality nor slot and its strength lower.
    lines = [read(ClientRect(x, y, *_LINE_SIZE)) for x in _COLUMNS_X for y in _LINES_Y]

    def find(pattern: re.Pattern[str]) -> str | None:
        return next((str(found[1]) for line in lines if (found := pattern.fullmatch(line))), None)

    power, weight = find(_POWER), find(_WEIGHT)
    durability = _DURABILITY.fullmatch(read(_DURABILITY_RECT))
    return ItemText(
        name=read(_NAME_RECT) or None,
        quality=find(_QUALITY),
        slot=SLOTS.get(find(_SLOT) or ""),
        power=None if power is None else int(power),
        weight_kg=None if weight is None else float(weight),
        durability=None if durability is None else int(durability[1]),
    )
