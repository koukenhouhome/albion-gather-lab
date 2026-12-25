"""What the text recogniser says a line's name is, and whether to believe it (Issue #92).

One reading proves little: on the ink picture of "Steppe Cross" the recogniser read "Crpss" in most
frames, the same mistake every time. So each line is read three times, cut out a little
differently, and all three must agree; and what they say must look like a name of the game. Reading
it again behind other scenery is the reader's part (`agl_agent.zone.reader`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np

from agl_agent.nodes.detector import BgrImage
from agl_agent.ocr import TextRecognizer
from agl_agent.ocr.spelling import edit_distance
from agl_agent.zone.line import NAME_END, NAME_ROWS, ZoneLine, diamond_pixels

_CUTS: Final = ((0, 24, 4), (1, 25, 2), (2, 23, 6))
"""First row, last row and the blank columns kept before the name, for the three readings."""
MIN_CONFIDENCE: Final = 0.3
"""Right names in poor light go down to 0.37. A high confidence is no proof: "Fractured Ground."
with a full stop that is not there came out at 0.8."""

_WORD: Final = r"[A-Z][a-z]+(?:'s|s'|')?(?:-[A-Z]?[a-z]+)*"
_NAME: Final = re.compile(rf"{_WORD}(?: (?:{_WORD}|of|the|and))*")
"""Capitalised English words, as every zone seen so far. The names of player islands and of zones
written in another way are refused, and stay unknown."""
_SHORTEST: Final = 4
_ALIKE: Final = 2
"""Two names this few letters apart are the same name, read once wrongly."""


@dataclass(frozen=True, slots=True)
class NameReading:
    name: str | None
    """None when the readings disagree, are too uncertain, or are no name."""
    confidence: float
    """Of the least certain character in all three readings."""
    text: str
    """What the first reading said, for diagnosis."""


def name_pictures(line: ZoneLine) -> list[BgrImage]:
    """The name in grey, cut out in three ways; none when there is nothing to read.

    The cuts start close to the name: with more blank paper before it, the recogniser leaves out
    the space between two words."""
    span = line.name_span
    if span is None:
        return []
    grey = cv2.cvtColor(line.picture, cv2.COLOR_BGR2GRAY)
    diamond = diamond_pixels(line.diamond)
    grey[diamond] = np.median(grey[NAME_ROWS, line.name_from : NAME_END])  # blank paper
    return [
        np.asarray(
            cv2.cvtColor(
                np.ascontiguousarray(grey[top:bottom, max(span[0] - blank, 0) : NAME_END]),
                cv2.COLOR_GRAY2BGR,
            ),
            dtype=np.uint8,
        )
        for top, bottom, blank in _CUTS
    ]


def read_name(recognizer: TextRecognizer, line: ZoneLine) -> NameReading:
    readings = [recognizer.recognize(picture) for picture in name_pictures(line)]
    if not readings:
        return NameReading(None, 0.0, "")
    texts = [reading.text.strip().replace("\u2019", "'") for reading in readings]
    confidence = min(reading.confidence for reading in readings)
    agreed = len(set(texts)) == 1 and confidence >= MIN_CONFIDENCE and plausible(texts[0])
    return NameReading(texts[0] if agreed else None, confidence, texts[0])


def plausible(text: str) -> bool:
    """Whether the text is written like a zone's name."""
    return len(text) >= _SHORTEST and _NAME.fullmatch(text) is not None


def misread_of(name: str, known: Iterable[str]) -> str | None:
    """The known name this one is probably a misreading of; None when it is one of them or like
    none of them."""
    others = set(known)
    if name in others:
        return None
    return next(
        (other for other in sorted(others) if edit_distance(_bare(name), _bare(other)) <= _ALIKE),
        None,
    )


def _bare(name: str) -> str:
    return "".join(char for char in name.lower() if char.isalpha())
