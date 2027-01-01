"""What lies in the inventory panel: the ten equipment slots and the cells below (Issue #251).

The panel always stands at the same place and the interface is drawn pixel for pixel the same, so
every slot is read at a fixed place. An item carries a round badge at its lower right corner with
its number; an item that wears out has a coloured rim round the badge, green or, when it is nearly
worn out, red. Only a broken item also has a red glow round its whole tile: a red rim alone is not
broken. An empty cell is bare parchment.

Whatever covers a slot (a tooltip, a dragged item) fits none of these, and then the answer is None,
"not known", never a guess. The numbers are compared with `count_figures.png`: badges cut from
saved frames, one below the other, with their numbers in `_BADGES`. Three figures are drawn smaller
than one or two, and no frame with a 4 or an 8 among three has been found yet: such a number is not
known. When one turns up, cut its badge with `badge_text` and add it.
"""

from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.state.chat import reference
from agl_agent.state.feature import ClientRect
from agl_agent.state.screen import CALIBRATED_SIZE, INVENTORY
from agl_io.capture import Frame


class SlotName(StrEnum):
    """The ten equipment slots, named as agreed in Issue #249."""

    BAG = "bag"
    HEAD = "head"
    CAPE = "cape"
    MAIN_HAND = "main_hand"
    CHEST = "chest"
    OFF_HAND = "off_hand"
    POTION = "potion"
    SHOES = "shoes"
    FOOD = "food"
    MOUNT = "mount"


class Rim(StrEnum):
    """The colour round an item's number."""

    WHITE = "white"
    """It wears out and is as good as new: all equipment and tools after a repair."""
    GREEN = "green"
    """The item wears out and is in good repair."""
    RED = "red"
    """It is nearly worn out, or broken: `Slot.broken` tells which."""
    GREY = "grey"
    """It does not wear out (ore, food), or it is the mount while it is out."""


@dataclass(frozen=True, slots=True)
class Slot:
    """One place for an item. None always means "could not be told"."""

    rect: ClientRect
    """The tile in `client_px`; its middle is where a click would go."""
    occupied: bool | None
    broken: bool | None = None
    """None for an empty place too."""
    rim: Rim | None = None
    count: int | None = None
    """How many; None for an empty place too."""


@dataclass(frozen=True, slots=True)
class Inventory:
    """The open panel, as one frame shows it."""

    equipment: dict[SlotName, Slot]
    cells: tuple[tuple[Slot, ...], ...] | None
    """The cells in view, by row and column, or None when the list is not at its top. The last row
    shows only its upper part, without the numbers: it can be empty or not known."""


_TILE: Final = 72
_EQUIPMENT: Final[dict[SlotName, tuple[int, int]]] = {
    SlotName.BAG: (1630, 199),
    SlotName.HEAD: (1720, 188),
    SlotName.CAPE: (1810, 198),
    SlotName.MAIN_HAND: (1630, 279),
    SlotName.CHEST: (1720, 269),
    SlotName.OFF_HAND: (1810, 279),
    SlotName.POTION: (1630, 360),
    SlotName.SHOES: (1720, 349),
    SlotName.FOOD: (1810, 360),
    SlotName.MOUNT: (1720, 430),
}
"""The middle of each tile, to the pixel: the badges lie at the same place from it in all."""
_FIRST_CELL: Final = (1587, 537)
_PITCH: Final = 81
_COLUMNS: Final = 4
_WHOLE_ROWS: Final = 5
_VIEW_END: Final = 938
"""The list fades out below this line, in the middle of the sixth row."""

_TITLE_RECT: Final = ClientRect(1632, 110, 54, 32)
_ARROW_RECT: Final = ClientRect(1873, 498, 22, 22)
"""The upper end of the scroll bar's handle, which is there when the list is at its top."""
_SETTLED: Final = 0.9
"""How like its picture the title must be at its very place. The settled panels read 1.00; opening
and closing ones at most 0.2 (`recordings/i142/s27-01` 200 and 222)."""
_AT_TOP: Final = 0.85
"""The settled panels read at least 0.91 for the arrow."""

_WHITE: Final = 150
"""A pixel of the white rim is brighter than this, without a colour; the mount's is not while it is
out. The rim is a pixel wide and not always at the same distance, so one beside the place counts."""
_INSIDE: Final = 7.5
"""The white rim is as bright as the number, so only what is nearer to the middle is the number."""
_BADGE: Final = (24, 22)
"""The middle of the badge, from the middle of the tile."""
_RIM_SHARE: Final = 0.7
"""The share of the rim that must have the colour. Of the rim only the right half is looked at,
because pictures of items reach over the left one."""
_GLOW: Final = 90
"""How much redder than green the strip just outside a tile is when the item is broken: at least
113 on broken items, at most 29 on others."""
_NO_GLOW: Final = 55
_SHADE: Final = 5
"""Parchment in a tile's shadow is at least this much redder than green (8 measured); a tooltip or
the white border of a tile under the pointer is not."""
_BARE_SPREAD: Final = 6.0
"""The standard deviation per channel inside an empty cell: at most 3; of an item at least 20."""

_TEXT: Final = ClientRect(14, 16, 21, 11)
"""The number, from the middle of the tile."""
_FIGURE: Final = 6
"""How wide a place is."""
_PLACES: Final = {1: (7,), 2: (4, 10), 3: (2, 7, 13)}
"""By how many figures there are: where each place begins in `_TEXT`. Three are drawn smaller."""
_DARK: Final = 100
"""The number's pixels are brighter than this in every channel, and the badge is not."""
_LIT_AFTER: Final = 145
_LIT_BEFORE: Final = 170
"""Next to the number, a pixel brighter than this belongs to another figure. On the left the
badge's own edge reads up to 147, on the right up to 137 (the mount while it is out)."""
_LIKE: Final = 0.9
"""A place less alike than this is no figure."""
_CLEAR: Final = 0.05
"""And this much more alike than the next best figure."""
_BADGES: Final[tuple[int, ...]] = (
    1,  # 20261219-001019-f39984-i45-s1-a, the first cell
    1,  # the same, the bag: every 1 falls a little differently between the pixels
    1,  # the same, the head
    1,  # the same, the mount
    2,  # 20261219-001019-f39984-i45-s1-a
    5,  # 20261219-001019-f39984-i45-s1-a
    8,  # 20261219-001019-f39984-i45-s1-a
    9,  # 20261222-204537-f3918-i60
    12,  # 20261222-204537-f3918-i60
    18,  # 20261222-204537-f3918-i60
    36,  # 20261219-001019-f39984-i45-s1-a
    45,  # 20261219-001750-f66991-i45-s1-b
    50,  # 20261222-204537-f3918-i60
    72,  # 20261219-012451-f305976-i45-s2-b
    90,  # 20261219-230139-f0-i46-s3-a
    135,  # 20261220-170338-472-s11-01-3585
    207,  # 20261222-204537-f3918-i60
    771,  # s27-01-00210
    960,  # 20261229-221822-8847/f3731
)
"""The number of each badge in `count_figures.png`, from the top, and the frame it is from."""

type _Patch = NDArray[np.float32]
type _Ints = NDArray[np.int16]


def read_inventory(frame: Frame) -> Inventory | None:
    """What the open panel shows, or None when it is not open or still moving."""
    if (frame.meta.width, frame.meta.height) != CALIBRATED_SIZE:
        return None
    if not INVENTORY.holds(INVENTORY.measure(frame)):
        return None
    if _alike(_TITLE_RECT.cut(frame), reference("inventory_title.png")) < _SETTLED:
        return None
    equipment = {name: _slot(frame, x, y) for name, (x, y) in _EQUIPMENT.items()}
    at_top = _alike(_ARROW_RECT.cut(frame), _picture("list_top.png")) >= _AT_TOP
    return Inventory(equipment, _cells(frame) if at_top else None)


def _cells(frame: Frame) -> tuple[tuple[Slot, ...], ...]:
    x, y = _FIRST_CELL
    rows = [
        tuple(_slot(frame, x + _PITCH * column, y + _PITCH * row) for column in range(_COLUMNS))
        for row in range(_WHOLE_ROWS)
    ]
    last = y + _PITCH * _WHOLE_ROWS
    rows.append(tuple(_cut_off(frame, x + _PITCH * column, last) for column in range(_COLUMNS)))
    return tuple(rows)


def _slot(frame: Frame, x: int, y: int) -> Slot:
    half = _TILE // 2
    rect = ClientRect(x - half, y - half, _TILE, _TILE)
    if _bare(ClientRect(x - 28, y - 28, 57, 57).cut(frame)):
        return Slot(rect, occupied=False)
    rim = _rim(frame, x, y)
    if rim is None:
        return Slot(rect, occupied=None)
    text = ClientRect(x + _TEXT.x, y + _TEXT.y, _TEXT.width, _TEXT.height).cut(frame)
    number = badge_text(text)
    if rim is Rim.WHITE:
        number = np.where(_inside(), number, 0).astype(np.uint8)
    return Slot(rect, True, _broken(frame, x, y, rim), rim, read_count(number))


def _cut_off(frame: Frame, x: int, y: int) -> Slot:
    """A cell of the last row, of which only the upper part is in view."""
    top = y - _TILE // 2
    rect = ClientRect(x - _TILE // 2, top, _TILE, _VIEW_END - top)
    bare = _bare(ClientRect(x - 28, y - 28, 57, _VIEW_END - (y - 28)).cut(frame))
    return Slot(rect, occupied=False if bare else None)


def _bare(pixels: NDArray[np.uint8]) -> bool:
    """Whether this is nothing but parchment: even, and redder than green than blue."""
    flat = pixels[..., :3].reshape(-1, 3).astype(np.float32)
    blue, green, red = flat.mean(axis=0).tolist()
    return (
        float(flat.std(axis=0).max()) <= _BARE_SPREAD
        and 15 <= red - green <= 50
        and 10 <= green - blue <= 40
        and red >= 130
    )


def _rim(frame: Frame, x: int, y: int) -> Rim | None:
    reach = 12
    square = ClientRect(x + _BADGE[0] - reach, y + _BADGE[1] - reach, 2 * reach + 1, 2 * reach + 1)
    pixels: _Ints = square.cut(frame)[..., :3].astype(np.int16)
    blue, green, red = (pixels[..., channel] for channel in range(3))
    bright = pixels.max(axis=-1)
    even = (bright - pixels.min(axis=-1) <= 12) & (bright >= 45) & (bright <= 120)
    thin, wide = _rim_masks(reach)
    if float(((green - red >= 25) & (green - blue >= 50))[thin].mean()) >= _RIM_SHARE:
        return Rim.GREEN
    if float(((red - green >= 100) & (red - blue >= 100))[thin].mean()) >= _RIM_SHARE:
        return Rim.RED
    white = ((bright - pixels.min(axis=-1) <= 30) & (bright >= _WHITE)).astype(np.uint8)
    beside = cv2.dilate(white, np.ones((3, 3), dtype=np.uint8))
    if float(beside[thin].mean()) >= _RIM_SHARE:
        return Rim.WHITE
    return Rim.GREY if float(even[wide].mean()) >= _RIM_SHARE else None


@cache
def _inside() -> NDArray[np.bool_]:
    """The part of `_TEXT` within the rim."""
    down, across = np.mgrid[: _TEXT.height, : _TEXT.width]
    return np.hypot(down + _TEXT.y - _BADGE[1], across + _TEXT.x - _BADGE[0]) < _INSIDE


@cache
def _rim_masks(reach: int) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """The right half of the coloured rim, and of the whole band round the number."""
    down, across = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    distance = np.hypot(down, across)
    right = across >= 0
    return (np.abs(distance - 9) <= 0.8) & right, (distance >= 8) & (distance <= 11) & right


def _broken(frame: Frame, x: int, y: int, rim: Rim) -> bool | None:
    """Whether a red glow surrounds the tile, looked for next to the badge."""
    strips = (ClientRect(x + 37, y + 5, 2, 22), ClientRect(x + 2, y + 37, 22, 2))
    glows = [
        float(np.median(pixels[..., 2] - pixels[..., 1]))
        for pixels in (strip.cut(frame).astype(np.int16) for strip in strips)
    ]
    if max(glows) >= _GLOW:
        return True if rim is Rim.RED else None
    if rim is Rim.RED and min(glows) < _SHADE:
        return None  # covered, so a glow would not show
    return False if max(glows) <= _NO_GLOW else None


def badge_text(pixels: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """The white number of a badge: each pixel's least colour channel."""
    return np.asarray(pixels[..., :3].min(axis=-1), dtype=np.uint8)


def read_count(text: NDArray[np.uint8]) -> int | None:
    """The number on a badge's text, `_TEXT` in size, or None when it is not clear."""
    found = {number for count in _PLACES if (number := _read_places(text, count)) is not None}
    return found.pop() if len(found) == 1 else None


def _read_places(text: NDArray[np.uint8], count: int) -> int | None:
    characters, pictures = _figures()[count == 3]
    starts = _PLACES[count]
    # A longer number is none of these. Left of a single figure, pictures of items may show.
    before = text[:, starts[0] - 2 : starts[0]]
    after = text[:, starts[-1] + _FIGURE + 1 :]
    if int(after.max()) > _LIT_AFTER or (count > 1 and int(before.max()) > _LIT_BEFORE):
        return None
    number = ""
    for start in starts:
        # Up to a pixel to either side.
        patches = np.stack([_patch(text, at) for at in (start - 1, start, start + 1)])
        likeness = (patches @ pictures).max(axis=0)
        first = characters[int(likeness.argmax())]
        others = likeness[[character != first for character in characters]]
        if likeness.max() < _LIKE or likeness.max() - others.max() < _CLEAR:
            return None
        number += first
    return None if number[0] == "0" else int(number)


def _patch(text: NDArray[np.uint8], start: int) -> _Patch:
    part = np.maximum(text[:, start : start + _FIGURE], _DARK).astype(np.float32).ravel()
    part -= part.mean()
    return part / max(float(np.linalg.norm(part)), 150.0)  # a dark place is like nothing


@cache
def _figures() -> dict[bool, tuple[tuple[str, ...], NDArray[np.float32]]]:
    """The figures and their pictures, one a column, by whether they are of the smaller kind."""
    sheet = _picture("count_figures.png")
    found: dict[bool, list[tuple[str, _Patch]]] = {False: [], True: []}
    for row, number in enumerate(_BADGES):
        text = sheet[row * _TEXT.height : (row + 1) * _TEXT.height]
        characters = str(number)
        small = len(characters) == 3
        for character, start in zip(characters, _PLACES[len(characters)], strict=True):
            found[small].append((character, _patch(text, start)))
    return {
        small: (tuple(character for character, _ in some), np.stack([p for _, p in some], axis=1))
        for small, some in found.items()
    }


@cache
def _picture(name: str) -> NDArray[np.uint8]:
    file = Path(__file__).with_name(name)
    picture = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    if picture is None:
        raise FileNotFoundError(f"a reference picture is missing: {file}")
    return np.asarray(picture, dtype=np.uint8)


def _alike(pixels: NDArray[np.uint8], picture: NDArray[np.uint8]) -> float:
    grey = cv2.cvtColor(pixels[..., :3], cv2.COLOR_BGR2GRAY)
    return float(cv2.matchTemplate(grey, picture, cv2.TM_CCOEFF_NORMED)[0, 0])
