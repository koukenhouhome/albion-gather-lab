"""Reading the numbers on the health and energy bars by comparing glyphs (Issue #135).

The game draws `current/maximum` in one font at one size, centred on the bar, so a line is read by
comparing every place with pictures of the eleven characters and taking the best row of them; no
OCR. The least of the three colour channels makes the white text stand out from the red and blue
fill, and from the scene that shows through the empty part of a bar.

The pictures come from `hud_figures.png`: real lines cut from recordings, one below the other, with
the text of each written down in `_LINES`. A line falls apart into its characters where columns
have no bright pixel, so the picture and the table are all there is to maintain: when the game
changes its font, cut new lines and write their text down. The same figure is drawn a little
differently depending on where it falls between two pixels, so a character has several pictures.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cache, lru_cache
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

LINE_SIZE: Final = (104, 13)
"""Width and height of a line's rectangle, in client pixels."""
TEXT_CENTRE: Final = 55.0
"""Where the middle of the text lies, from the rectangle's left edge: 54.5 to 56.0 on the 216
lines of `state_obs_tune_v5` with a target frame."""
SLASH: Final = "/"

type Line = NDArray[np.uint8]
"""A line's least colour channel, `LINE_SIZE[1]` rows by `LINE_SIZE[0]` columns."""

_LINES: Final[tuple[str, ...]] = (
    # recordings/i106/s24-22 (2026-12-24), the player's bars; the number is the file.
    "2307/2307",  # hp 128
    "352/352",  # mp 128
    "2278/2307",  # hp 152
    "2249/2307",  # hp 160
    "2220/2307",  # hp 168
    "2191/2307",  # hp 176
    "2162/2307",  # hp 192
    "2176/2307",  # hp 196
    "339/352",  # mp 196
    "2205/2307",  # hp 198
    "341/352",  # mp 198
    "311/352",  # mp 200
    "2264/2307",  # hp 202
    "313/352",  # mp 202
    "316/352",  # mp 204
    "318/352",  # mp 206
    "323/352",  # mp 210
    "326/352",  # mp 212
    "328/352",  # mp 214
    "335/352",  # mp 219
    "345/352",  # mp 227
    "347/352",  # mp 229
    "350/352",  # mp 231
    # The same recording, the target's bars.
    "171/171",  # hp 134
    "71/71",  # mp 134
    "143/171",  # hp 138
    "127/171",  # hp 140
    "95/171",  # hp 148
    "65/71",  # mp 193
    "66/71",  # mp 194
    # recordings/i106/s20-04 (2026-12-24).
    "2208/2307",  # the player's hp 29
    "98/119",  # the target's mp 47
)
"""The text of each line in `hud_figures.png`, from the top."""

INK: Final = 170
"""A pixel at least this bright in every channel belongs to the text."""
_FLOOR: Final = 0.7
"""A place less alike than this is no figure. The worst true figure in the fights recorded so far
reads 0.72 (`61/1302` over sunlit sand, `recordings/i60/s14-03` 0925); the edge between the filled
and the empty part of a bar resembles a 1 at up to 0.63."""
_SLASH_FLOOR: Final = 0.4
"""The slash is thin, so the edge of the fill crossing it hurts it more: `62/543` and `130/480` in
`state_obs_tune_v5` lost it in the first trial (#135). There is only one place it can be, and the
format is checked afterwards, so it may be less alike."""
_FLAT: Final = 60.0
"""The least contrast (norm) a place is scaled by, so that flat ground never looks like a figure."""
_NEW_PICTURE: Final = 6.0
"""Two pictures of a character closer than this mean difference count as the same."""


@dataclass(frozen=True, slots=True)
class Figures:
    """The characters read off one line."""

    text: str
    likeness: float
    """The worst character's likeness to its picture (normalised correlation)."""
    centre: float
    """The middle of the text, in pixels from the line's left edge."""
    hole: int
    """The widest gap between two neighbouring characters, in pixels: at most 4 (round the slash) on
    the 216 lines of `state_obs_tune_v5` with a target frame."""


@dataclass(frozen=True, slots=True)
class _Pictures:
    """Every picture of one width, normalised, so one matrix product compares them all."""

    width: int
    matrix: NDArray[np.float32]
    """One column per picture."""
    characters: tuple[str, ...]
    floors: NDArray[np.float32]


def read_figures(line: Line) -> Figures | None:
    """The best row of characters on the line, or None when there is none."""
    if line.shape != (LINE_SIZE[1], LINE_SIZE[0]):
        raise ValueError(f"a line is {LINE_SIZE}, not {line.shape}")
    return _read(line.tobytes())


@lru_cache(maxsize=64)
def _read(pixels: bytes) -> Figures | None:
    """A full bar shows nothing of the scene, so the same line comes again and again.

    A shortest-path search from left to right: a character earns its likeness above a base times
    its width, and a column of text left unexplained costs."""
    line = np.frombuffer(pixels, dtype=np.uint8).reshape(LINE_SIZE[1], LINE_SIZE[0])
    ink = (line >= INK).any(axis=0)
    columns = np.flatnonzero(ink)
    if columns.size == 0:
        return None
    first = max(0, int(columns[0]) - 1)
    end = min(int(line.shape[1]), int(columns[-1]) + 2)
    places = _places(line[:, first:end].astype(np.float32))
    inked: list[bool] = ink[first:end].tolist()
    length = end - first
    best: list[_Row | None] = [None] * (length + 1)
    best[0] = _Row(0.0, "", 1.0, -1, -1, 0)
    for x in range(length + 1):
        row = best[x]
        if row is None:
            continue
        # A picture has a margin of one pixel on each side, so neighbours overlap by up to two.
        for start in range(max(0, x - 2), min(x + 1, length)):
            for stop, likeness, character in places[start]:
                if stop <= x:
                    continue
                base = 0.3 if character == SLASH else 0.5
                value = row.value + (likeness - base) * (stop - start)
                _keep(
                    best,
                    stop,
                    _Row(
                        value,
                        row.text + character,
                        min(row.likeness, likeness),
                        start if row.first < 0 else row.first,
                        stop,
                        row.hole if row.first < 0 else max(row.hole, start - row.last),
                    ),
                )
        if x < length:
            skipped = row.value - 0.01 - (0.6 if inked[x] else 0.0)
            _keep(best, x + 1, replace(row, value=skipped))
    found = best[length]
    if found is None or not found.text:
        return None
    centre = first + (found.first + found.last) / 2
    return Figures(found.text, round(found.likeness, 3), centre, found.hole)


@dataclass(frozen=True, slots=True)
class _Row:
    """The best way to explain the columns up to some place."""

    value: float
    text: str
    likeness: float
    first: int
    """Where the text starts; -1 before the first character."""
    last: int
    hole: int


def _keep(best: list[_Row | None], at: int, row: _Row) -> None:
    held = best[at]
    if held is None or row.value > held.value:
        best[at] = row


def _places(line: NDArray[np.float32]) -> list[list[tuple[int, float, str]]]:
    """By start column: (end column, likeness, character) of the best picture of each width."""
    height, length = int(line.shape[0]), int(line.shape[1])
    places: list[list[tuple[int, float, str]]] = [[] for _ in range(length)]
    for pictures in _pictures():
        width = pictures.width
        if width > length:
            continue
        every: NDArray[np.float32] = sliding_window_view(line, (height, width))[0]
        windows = every.reshape(-1, height * width)
        windows = windows - windows.mean(axis=1, keepdims=True)
        scale = np.maximum(np.linalg.norm(windows, axis=1, keepdims=True), _FLAT)
        likeness = (windows @ pictures.matrix) / scale
        likeness[likeness < pictures.floors] = 0.0
        which = likeness.argmax(axis=1)
        top = likeness[np.arange(len(which)), which]
        for start in np.flatnonzero(top).tolist():
            character = pictures.characters[int(which[start])]
            places[start].append((start + width, min(1.0, float(top[start])), character))
    return places


def reference_lines() -> tuple[tuple[str, Line], ...]:
    """The lines of `hud_figures.png` with their texts."""
    file = Path(__file__).with_name("hud_figures.png")
    sheet = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    if sheet is None:
        raise FileNotFoundError(f"a reference picture is missing: {file}")
    width, height = LINE_SIZE
    if sheet.shape != (height * len(_LINES), width):
        raise ValueError(f"{file.name} is {sheet.shape}, not {len(_LINES)} lines of {LINE_SIZE}")
    return tuple(
        (text, np.asarray(sheet[height * i : height * (i + 1)], dtype=np.uint8))
        for i, text in enumerate(_LINES)
    )


@cache
def _pictures() -> tuple[_Pictures, ...]:
    """The characters of the reference lines, by width; read once."""
    return _by_width(cut_characters(reference_lines()))


def cut_characters(lines: Iterable[tuple[str, Line]]) -> dict[str, list[NDArray[np.float32]]]:
    """Every line cut into its characters, without near copies."""
    found: dict[str, list[NDArray[np.float32]]] = {}
    for text, line in lines:
        spans = _ink_spans(line)
        if len(spans) != len(text):
            raise ValueError(f"the line {text!r} falls into {len(spans)} pieces")
        for (start, end), character in zip(spans, text, strict=True):
            picture = line[:, start - 1 : end + 1].astype(np.float32)
            known = found.setdefault(character, [])
            if all(
                other.shape != picture.shape or float(np.abs(other - picture).mean()) > _NEW_PICTURE
                for other in known
            ):
                known.append(picture)
    return found


def _ink_spans(line: Line) -> list[tuple[int, int]]:
    """The runs of columns with text in them, as [start, end)."""
    padded = np.concatenate([[False], (line > INK).any(axis=0), [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1]).tolist()
    return list(zip(edges[::2], edges[1::2], strict=True))


def _by_width(characters: dict[str, list[NDArray[np.float32]]]) -> tuple[_Pictures, ...]:
    widths: dict[int, list[tuple[str, NDArray[np.float32]]]] = {}
    for character, pictures in characters.items():
        for picture in pictures:
            flat = (picture - picture.mean()).ravel()
            flat = np.asarray(flat / np.linalg.norm(flat), dtype=np.float32)
            widths.setdefault(picture.shape[1], []).append((character, flat))
    return tuple(
        _Pictures(
            width=width,
            matrix=np.stack([flat for _, flat in members], axis=1),
            characters=tuple(character for character, _ in members),
            floors=np.array(
                [_SLASH_FLOOR if character == SLASH else _FLOOR for character, _ in members],
                dtype=np.float32,
            ),
        )
        for width, members in sorted(widths.items())
    )
