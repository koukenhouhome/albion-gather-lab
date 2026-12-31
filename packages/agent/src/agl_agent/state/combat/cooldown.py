"""The seconds left on an icon that cools down (Issue #224).

The game writes them in white, centred on the icon, in one size: one or two figures, each at a
fixed place. The icon shows through and some of its own pixels are as white as the text, so only
the places where the icon at rest is dark are compared with the pictures of the figures.

The pictures are `cooldown_figures.png`, one below the other in the order of `_FIGURES`: left the
figure, right where it is clean of the icon it was cut from. There is none of a 5 yet: a number
with one is not read (None), never read wrongly.
"""

from functools import cache
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_io.capture import Pixels

_FIGURES: Final = "012346789"
_TOP: Final = 11
_WIDTH: Final = 11
_HEIGHT: Final = 18
_PLACES: Final = ((15,), (10, 20))
"""Where the figures begin in the icon's square: a single one, and two."""
_DARK: Final = 70
"""The least channel of the icon at rest is below this where the text can be told from it."""
_LIKE: Final = 0.88
"""A place less alike than this is no figure: 0.94 and more on the ones read right, 0.5 and less
on an icon without a number."""
_CLEAR: Final = 0.05
"""And this much more alike than the next best figure."""
_LEAST_PIXELS: Final = 70

type _Grey = NDArray[np.float32]
type _Mask = NDArray[np.bool_]


def read_seconds(icon: Pixels, rest: Pixels) -> int | None:
    """The number on `icon`, a square of `SkillBar`'s; `rest` is the same icon without one."""
    grey = icon.min(axis=2).astype(np.float32)
    dark = np.asarray(rest.min(axis=2) < _DARK, dtype=np.bool_)
    likeness, text = max(_read(grey, dark, places) for places in _PLACES)
    return int(text) if likeness >= _LIKE and not text.startswith("0") else None


def _read(grey: _Grey, dark: _Mask, places: tuple[int, ...]) -> tuple[float, str]:
    """The figures at `places` and the likeness of the worst; 0 when one is not clear."""
    worst, text = 1.0, ""
    for place in places:
        ranked = sorted(
            (
                (
                    max(_like(grey, dark, place + aside, *picture) for aside in (-1, 0, 1)),
                    figure,
                )
                for figure, picture in _pictures().items()
            ),
            reverse=True,
        )
        (best, figure), (second, _) = ranked[:2]
        if best - second < _CLEAR:
            return 0.0, ""
        worst, text = min(worst, best), text + figure
    return worst, text


def _like(grey: _Grey, dark: _Mask, left: int, picture: _Grey, clean: _Mask) -> float:
    """Normalised correlation over the pixels that are clean in both."""
    at = np.s_[_TOP : _TOP + _HEIGHT, left : left + _WIDTH]
    mask = dark[at] & clean
    if int(mask.sum()) < _LEAST_PIXELS:
        return 0.0
    here, there = grey[at][mask], picture[mask]
    here = here - here.mean()
    there = there - there.mean()
    norm = float(np.linalg.norm(here) * np.linalg.norm(there))
    return float(np.vdot(here, there)) / norm if norm > 0 else 0.0


@cache
def _pictures() -> dict[str, tuple[_Grey, _Mask]]:
    file = Path(__file__).with_name("cooldown_figures.png")
    sheet = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    if sheet is None:
        raise FileNotFoundError(f"the reference pictures are missing: {file}")
    rows = (sheet[at * _HEIGHT : (at + 1) * _HEIGHT] for at in range(len(_FIGURES)))
    return {
        figure: (row[:, :_WIDTH].astype(np.float32), np.asarray(row[:, _WIDTH:] > 0, np.bool_))
        for figure, row in zip(_FIGURES, rows, strict=True)
    }
