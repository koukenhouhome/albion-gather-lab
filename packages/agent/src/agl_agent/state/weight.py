"""How much the character carries: the percentage under the figure at the top right (Issue #218).

The game writes it on a dark opaque plate, green below 100 % and yellow from there on. Every
figure is equally wide and the text is centred, so where they stand depends only on how many there
are: the "%" tells how many, and then each place is compared with pictures of the ten figures.

The pictures come from `weight_figures.png`: real lines cut from saved frames, one below the other,
with their numbers in `_LINES`. When the game changes its font, cut new lines and write them down.
"""

from collections.abc import Iterator
from functools import cache
from typing import Final

import numpy as np
from numpy.typing import NDArray

from agl_agent.state.chat import reference
from agl_agent.state.feature import ClientRect
from agl_agent.state.screen import CALIBRATED_SIZE
from agl_io.capture import Frame

WEIGHT_RECT: Final = ClientRect(1551, 39, 33, 13)
"""The text with one pixel of plate above and below."""
_FIGURE: Final = 7
"""How wide a place is, the gap to the next one included."""
_SIGN: Final = 11
_STARTS: Final = {1: ((7,), 14), 2: ((3, 10), 17), 3: ((0, 7, 14), 21)}
"""By how many figures there are: where each place and the "%" begin."""
_LIT: Final = 110
"""The text's brightest pixel is at least this green; behind a panel or a fade it is darker."""
_LIKE: Final = 0.85
"""A place less alike than this is no figure. The lowest one of 515 frames read was
0.96: see `tests/test_weight_real.py`."""
_CLEAR: Final = 0.04
"""And this much more alike than the next best figure."""
_LINES: Final[tuple[int, ...]] = (
    2,  # 20261227-215126-d9a3/f583
    6,  # 20261227-231418-6756/f9496
    8,  # 20261227-231418-6756/f13958
    9,  # 20261226-123719-1c58/f5960
    14,  # 20261226-123719-1c58/f18038
    27,  # 20261222-010555-6e30/f4314
    32,  # 20261229-132947-b959/f8156
    33,  # 20261226-154126-f7df/f31943
    46,  # 20261226-231940-8c0a/f16022
    59,  # 20261227-012057-5afa/f8691
    69,  # 20261224-225347-97d6/f108624
    75,  # 20261224-225347-97d6/f164175
    78,  # 20261225-002744-58b4/f18057
    80,  # 20261225-233301-bb46/f8653
    91,  # 20261226-004204-2bf6/f12401
    100,  # 20261226-110242-d017/f1239
    101,  # 20261226-110242-d017/f3271
    102,  # 20261226-110242-d017/f6424
    104,  # 20261227-114135-202e/f73483
    115,  # 20261227-114135-202e/f107888
)
"""The number of each line in `weight_figures.png`, from the top, and the frame it is from."""

type _Patch = NDArray[np.float32]


def read_weight(frame: Frame) -> int | None:
    """The percentage of what the character can carry, or None when it cannot be read."""
    if (frame.meta.width, frame.meta.height) != CALIBRATED_SIZE:
        return None
    return read_line(text_of(WEIGHT_RECT.cut(frame)))


def text_of(pixels: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """How much greener than blue each pixel is: the text, green or yellow, without the plate."""
    line = pixels[..., 1].astype(np.int16) - pixels[..., 0]
    return np.clip(line, 0, 255).astype(np.uint8)


def read_line(line: NDArray[np.uint8]) -> int | None:
    if int(line.max()) < _LIT:
        return None
    signs, figures = _pictures()
    likeness, count = max((_like(line, _STARTS[n][1], _SIGN, signs), n) for n in _STARTS)
    if likeness < _LIKE:
        return None
    text = ""
    for start in _STARTS[count][0]:
        ranked = sorted(
            ((_like(line, start, _FIGURE, some), figure) for figure, some in figures.items()),
            reverse=True,
        )
        if ranked[0][0] < _LIKE or ranked[0][0] - ranked[1][0] < _CLEAR:
            return None
        text += ranked[0][1]
    return None if text[0] == "0" and count > 1 else int(text)


def _like(line: NDArray[np.uint8], start: int, width: int, pictures: list[_Patch]) -> float:
    """The best normalised correlation with one of `pictures`, up to a pixel to either side."""
    return max(
        float(np.vdot(patch, picture))
        for at in (start - 1, start, start + 1)
        if at >= 0 and at + width <= line.shape[1]
        for patch in (_patch(line, at, width),)
        for picture in pictures
    )


def _patch(line: NDArray[np.uint8], start: int, width: int) -> _Patch:
    part = line[:, start : start + width].astype(np.float32)
    part -= part.mean()
    norm = float(np.linalg.norm(part))
    return part / max(norm, 200.0)  # a flat place is like nothing


@cache
def _pictures() -> tuple[list[_Patch], dict[str, list[_Patch]]]:
    signs: list[_Patch] = []
    figures: dict[str, list[_Patch]] = {str(figure): [] for figure in range(10)}
    for number, line in _lines():
        starts, sign = _STARTS[len(str(number))]
        signs.append(_patch(line, sign, _SIGN))
        for character, start in zip(str(number), starts, strict=True):
            figures[character].append(_patch(line, start, _FIGURE))
    return signs, figures


def _lines() -> Iterator[tuple[int, NDArray[np.uint8]]]:
    picture = reference("weight_figures.png")
    height = WEIGHT_RECT.height
    for row, number in enumerate(_LINES):
        yield number, picture[row * height : (row + 1) * height]
