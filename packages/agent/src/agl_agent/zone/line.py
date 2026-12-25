"""Finding the line under the minimap and turning it into ink on blank paper (Issue #92).

The line reads, from left to right: a globe, the number of players online, the zone's tier as a
Roman numeral, a diamond, the zone's name and the game's clock, e.g. "13 III <> Prospector's Hope
14:32". The strip of paper it stands on is translucent, so the scene behind shows through, and
only the globe, the strip and the clock have a fixed place: the numeral and the diamond move with
the number of digits before them. The name follows only the next time the game lays the line out,
so until then it stands 10 px too far right, or so far left that it touches the diamond.

`find_line` answers whether the line is there at all: the globe and the diamond's frame must be.
Loading screens, black and panels have neither, so no other check of the screen's state is needed.
`ZoneLine.ink` is the line without what shines through: how much darker each pixel is than the
paper around it, which changes little with the scene, the light or a map that dims the picture.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.nodes.detector import BgrImage
from agl_agent.state import CALIBRATED_SIZE, ClientRect
from agl_io.capture import Frame

ZONE_LINE_RECT: Final = ClientRect(1628, 1038, 270, 25)
"""The strip of paper, on a 1920x1080 client area."""

type Ink = NDArray[np.float32]
"""0 where the paper is blank, about 0.3 in the middle of a letter's stroke."""

_ANCHORS: Final = Path(__file__).parent / "zones" / "fractured_ground.png"
"""The line the globe and the diamond's frame are cut from."""
_GLOBE: Final = (slice(4, 24), slice(7, 26))
_DIAMOND: Final = (slice(2, 24), slice(73, 104))
_DIAMOND_SEARCH: Final = slice(30, 172)
"""Columns the diamond can be in: after one digit and "I", up to after four digits and "VIII"."""
MIN_ANCHOR: Final = 0.7
"""How alike the globe and the diamond's frame must be to their pictures (normalised correlation).
In recordings i46 to i106 they are at 0.88 or more while the line can be read, and at 0.1 or less
when it is not there."""
MIN_BRIGHT: Final = 40
"""The brightest pixel must reach this (0-255). In the last frames of a fade to black the globe is
still told apart, but the name is only a few grey levels deep."""

_PAPER: Final = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
"""Wider than any stroke, so that closing the picture with it leaves only paper."""
NAME_ROWS: Final = slice(5, 20)
"""From the capitals' top to the descenders' end; the strip's torn edges are above and below."""
_NAME_GAP: Final = 22
"""From the diamond's left corner to where a name can start, over the diamond's right corner."""
NAME_END: Final = 220
"""Where the clock starts."""
_COLON: Final = (slice(6, 22), slice(239, 245))
"""The clock's colon, the one part of the right end that never changes."""
MIN_COLON: Final = 0.8
"""How alike its ink must be to the reference's. On 4,437 labelled lines it is at 0.88 or more, but
for 10 with a busy scene behind it (0.63 or less) and 20 with a tooltip over it (0.21 or less)."""
_COLUMN_INK: Final = 1.0
"""A column with less ink than this is blank; the thinnest letter has about twice as much."""

_STROKE_ROWS: Final = slice(8, 18)
"""Rows a numeral's upright stroke fills completely."""
_STROKE_INK: Final = 0.35
"""An upright stroke is two to three columns wide and adds up to about 0.55 across them."""
_STROKE_PITCH: Final = 8
"""The strokes of "III" are 6 px apart; the player count ends 7 px or more before the first."""
_NUMERAL_SEARCH: Final = 24
"""How far left of the diamond the numeral's last stroke can be: like the name, the numeral may
stand where it was before the player count got another digit."""
_BLANK_INK: Final = 2.5
"""More ink than this next to the strokes means that there is more to the numeral than they are:
a "V", a stroke too faint to count, or strokes half hidden by the diamond."""


def _load(path: Path) -> BgrImage:
    data = np.fromfile(path, dtype=np.uint8)  # imread cannot open every Windows path
    picture = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if picture is None:
        raise ValueError(f"cannot decode {path}")
    return np.asarray(picture, dtype=np.uint8)


def load_line_picture(path: Path) -> BgrImage:
    """A kept picture of the whole line. Raises `OSError` or `ValueError`."""
    picture = _load(path)
    if picture.shape != (ZONE_LINE_RECT.height, ZONE_LINE_RECT.width, 3):
        raise ValueError(f"{path} is {picture.shape}, not the size of the line")
    return picture


_reference = load_line_picture(_ANCHORS)
_globe = _reference[_GLOBE]
_diamond = _reference[_DIAMOND]
_blot = cv2.dilate(
    (
        np.abs(np.mgrid[-11:11, -15:16] / np.array([11.0, 15.0])[:, None, None]).sum(axis=0) <= 1.0
    ).astype(np.uint8),
    np.ones((3, 3), dtype=np.uint8),
).astype(bool)
"""The pixels the diamond and its shadow cover."""
_frame_only = np.where(_diamond[..., 0] > _diamond[..., 2], 0.0, 1.0).astype(np.float32)
"""Leaves the diamond's blue inside out of the comparison: other kinds of zones may have another
colour there (a guess; only blue has been seen)."""


@dataclass(frozen=True, slots=True)
class ZoneLine:
    """The line as one frame shows it."""

    picture: BgrImage
    """The whole strip, as captured."""
    ink: Ink
    """The same size as `picture`, the diamond wiped out."""
    diamond: int
    """The column of the diamond's left corner."""

    @property
    def name_from(self) -> int:
        """The first column the name can be in."""
        return min(self.diamond + _NAME_GAP, NAME_END)

    @property
    def name_span(self) -> tuple[int, int] | None:
        """The first column of the name and the one after its last; None when there is none."""
        columns = self.ink[NAME_ROWS, self.name_from : NAME_END].sum(axis=0)
        inked = np.flatnonzero(columns > _COLUMN_INK)
        if inked.size == 0:
            return None
        return self.name_from + int(inked[0]), self.name_from + int(inked[-1]) + 1

    @property
    def clock_shown(self) -> bool:
        """Whether the clock behind the name is in the picture. When it is not, a tooltip may cover
        the end of the name too, and what is left can look like a whole name ("Fractured")."""
        rows, columns = _COLON
        area = self.ink[rows, columns.start - 1 : columns.stop + 1]
        return float(_likeness(area, _colon).max()) >= MIN_COLON

    @property
    def tier(self) -> int | None:
        """The Roman numeral left of the diamond, when it is made of upright strokes alone: I, II
        or III. None for the others, which nobody has seen yet, and when it cannot be read."""
        solid = self.ink[_STROKE_ROWS].min(axis=0)
        strokes = np.convolve(solid, np.ones(3), "same") >= _STROKE_INK
        last = _last(strokes, max(self.diamond - _NUMERAL_SEARCH, 0), self.diamond)
        count, left, found = 0, 0, last
        while found is not None:
            left = found
            while left > 0 and strokes[left - 1]:
                left -= 1
            count += 1
            found = _last(strokes, max(left - _STROKE_PITCH, 0), left)
        if last is None or count > 3:
            return None
        columns = self.ink[NAME_ROWS].sum(axis=0)
        before = columns[max(left - 6, 0) : max(left - 1, 0)]
        after = columns[last + 2 : self.diamond + _blot.shape[1] // 2]
        if max(float(before.sum()), float(after.sum())) > _BLANK_INK:
            return None
        return count


def _last(flags: NDArray[np.bool_], start: int, stop: int) -> int | None:
    found = np.flatnonzero(flags[start:stop])
    return start + int(found[-1]) if found.size else None


def ink_of(picture: BgrImage) -> Ink:
    """How much darker each pixel is than the paper around it, 0 to 1."""
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32)
    paper = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, _PAPER)
    return np.asarray(1.0 - grey / np.maximum(paper, 1.0), dtype=np.float32)


_colon = ink_of(_reference)[_COLON]


def read_line(picture: BgrImage) -> ZoneLine | None:
    """The line in a cut-out of `ZONE_LINE_RECT`; None when it is not there."""
    if int(picture.max()) < MIN_BRIGHT:
        return None
    if _likeness(picture[_GLOBE], _globe)[0] < MIN_ANCHOR:
        return None
    found = _likeness(picture[_DIAMOND[0], _DIAMOND_SEARCH], _diamond, _frame_only)
    best = int(found.argmax())
    if found[best] < MIN_ANCHOR:
        return None
    diamond = _DIAMOND_SEARCH.start + best
    ink = ink_of(picture)
    ink[diamond_pixels(diamond)] = 0.0
    return ZoneLine(picture, ink, diamond)


def diamond_pixels(diamond: int) -> NDArray[np.bool_]:
    """Which pixels of the strip a diamond with its left corner in this column covers."""
    covered = np.zeros((ZONE_LINE_RECT.height, ZONE_LINE_RECT.width), dtype=np.bool_)
    covered[_DIAMOND[0], diamond : diamond + _blot.shape[1]] = _blot
    return covered


def find_line(frame: Frame) -> ZoneLine | None:
    """The line in a frame; None when it is not shown or the client size is not calibrated."""
    if (frame.meta.width, frame.meta.height) != CALIBRATED_SIZE:
        return None
    # A copy, so that a line that is kept does not hold on to the whole frame.
    return read_line(np.array(ZONE_LINE_RECT.cut(frame)[..., :3], dtype=np.uint8, order="C"))


def _likeness(
    area: BgrImage | Ink, template: BgrImage | Ink, mask: NDArray[np.float32] | None = None
) -> NDArray[np.float32]:
    """Normalised correlation at every column the template fits in; 0 where the area is flat."""
    if mask is None:
        result = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
    else:
        result = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED, mask=mask)
    row = np.nan_to_num(result[0], nan=0.0, posinf=0.0, neginf=0.0)
    return np.asarray(np.where(np.abs(row) > 1.01, 0.0, row), dtype=np.float32)
