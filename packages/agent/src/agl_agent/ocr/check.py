"""Reading a name several ways, so that a wrong reading shows (Issue #127).

The name plate is opaque: one name gives identical pixels in every frame, so reading it again in
the next frame proves nothing. Two other checks do:

- **steady**: the rectangle is moved by one and two pixels in each direction and every cut has to
  read the same. The names seen so far stand this, and a name the model is unsure of does not
  (docs/trials/2026-12-25-name-ocr.md).
- **fits**: Chinese characters are all equally wide, so the width of the ink says how many there
  are. A missed character does not lower the confidence; it shows here. So does a plate that is
  partly covered, e.g. by a tooltip: what is left of a name can look like a whole one (three of
  six characters), and it reads the same every time. The game writes names in the middle of the
  plate, and the plate's edge is the same for all of them.

The confidence is only kept for the record: a name read right had 0.85.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np

from agl_agent.ocr.name_plate import TARGET_NAME_RECT, prepare_name
from agl_agent.ocr.recognizer import TextRecognizer
from agl_agent.state import ClientRect
from agl_io.capture import Pixels

NAME_SHIFT: Final = 2
"""How far the rectangle is moved, in pixels; pictures to check have this margin on every side."""
_SHIFTS: Final = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-2, 0), (2, 0), (0, -2), (0, 2))
NAME_READINGS: Final = len(_SHIFTS)
"""How many times `check_name` reads a picture."""

CHAR_PITCH: Final = 16
"""From one Chinese character to the next, in pixels."""
CHAR_GAP: Final = 3
"""What the last character leaves of its pitch. The five names measured are 45, 46 and 93 pixels
wide with 3, 3 and 6 characters: 16 n - 3 or one more."""
WIDTH_SLACK: Final = 5
"""Well under half a character: strokes do not fill the same part of every character's box."""
CENTRE_SLACK: Final = 2.0
"""How far the ink's middle may lie from the plate's, in pixels. The nine names seen are within 1
of it; a hidden character at one end moves it by 8."""
EDGE_SLACK: Final = 4
"""How much a pixel of the plate's edge may differ from `_BLANK` in any channel (0-255). The nine
plates do not differ there at all; a cover in the paper's own middle colour differs by about 10."""
INK: Final = 40
"""How much darker than the plate a pixel of a character is (grey, 0-255)."""


def _with_margin(rect: ClientRect) -> ClientRect:
    return ClientRect(
        rect.x - NAME_SHIFT,
        rect.y - NAME_SHIFT,
        rect.width + 2 * NAME_SHIFT,
        rect.height + 2 * NAME_SHIFT,
    )


TARGET_NAME_PICTURE: Final = _with_margin(TARGET_NAME_RECT)
"""What to cut out and keep of the target's name plate, on a 1920x1080 client area."""
_BLANK_FILE: Final = "target_plate_blank.png"


def blank_plate() -> Pixels:
    """A cut of `TARGET_NAME_PICTURE` without a name (BGR). The edge is as on the nine plates of
    `target_names_v1`, which are all the same there; the rest of each row is its median colour."""
    file = Path(__file__).with_name(_BLANK_FILE)
    picture = cv2.imread(str(file), cv2.IMREAD_COLOR)
    if picture is None:
        raise FileNotFoundError(f"a reference picture is missing: {file}")
    if picture.shape != (TARGET_NAME_PICTURE.height, TARGET_NAME_PICTURE.width, 3):
        raise ValueError(f"{file.name} is {picture.shape}, not the size of its rectangle")
    return np.asarray(picture, dtype=np.uint8)


_BLANK: Final = blank_plate()
PLAYER_NAME_PICTURE: Final = _with_margin(ClientRect(88, 22, 100, 18))
"""The same of the player's own plate, up to the round badge at its right end."""


@dataclass(frozen=True, slots=True)
class CheckedName:
    text: str
    """As read from the middle position; may be wrong unless `sure`."""
    confidence: float
    steady: bool
    """Every position read the same text."""
    fits: bool | None
    """The ink is as wide as so many characters, in the middle of a plate that nothing covers; None
    when that cannot be told, because they are not all Chinese."""
    model: str
    model_version: str

    @property
    def sure(self) -> bool:
        return bool(self.text) and self.steady and self.fits is True


def check_name(recognizer: TextRecognizer, picture: Pixels) -> CheckedName:
    """Read `picture`, a cut of `TARGET_NAME_PICTURE` or `PLAYER_NAME_PICTURE`, at nine positions
    (about 0.2 s with the real model). The caller keeps the answer: the same picture gives it
    again."""
    height, width = picture.shape[0] - 2 * NAME_SHIFT, picture.shape[1] - 2 * NAME_SHIFT
    if height <= 0 or width <= 0:
        raise ValueError(f"the picture {picture.shape} has no margin of {NAME_SHIFT} pixels")
    readings = [
        recognizer.recognize(
            prepare_name(
                picture[NAME_SHIFT + dy :, NAME_SHIFT + dx :][:height, :width],
            )
        )
        for dx, dy in _SHIFTS
    ]
    text = readings[0].text.strip()
    return CheckedName(
        text=text,
        confidence=readings[0].confidence,
        steady=all(reading.text.strip() == text for reading in readings),
        fits=name_fits(text, picture),
        model=readings[0].model,
        model_version=readings[0].model_version,
    )


def name_fits(text: str, picture: Pixels) -> bool | None:
    """`CheckedName.fits`, also for a text read earlier: this only looks at the pixels."""
    if not text or not all("\u4e00" <= char <= "\u9fff" for char in text):
        return None
    if picture.shape[:2] == _BLANK.shape[:2] and not _edge_shown(picture):
        return False
    grey = cv2.cvtColor(np.ascontiguousarray(picture[..., :3]), cv2.COLOR_BGR2GRAY)
    columns = np.flatnonzero((grey < float(np.median(grey)) - INK).any(axis=0))
    if columns.size == 0 or columns[0] == 0 or columns[-1] == picture.shape[1] - 1:
        return False  # no ink, or it runs out of the picture: the name is longer than that
    if abs((columns[0] + columns[-1]) - (picture.shape[1] - 1)) > 2 * CENTRE_SLACK:
        return False  # a part of the name is hidden
    width = int(columns[-1] - columns[0]) + 1
    return abs(width - (CHAR_PITCH * len(text) - CHAR_GAP)) <= WIDTH_SLACK


def _edge_shown(picture: Pixels) -> bool:
    """Whether the edge of the target's plate, which no name reaches, is as it always is. A tooltip
    is higher than the plate, so one that hides a character hides a part of the edge too."""
    apart = cv2.absdiff(np.ascontiguousarray(picture[..., :3]), _BLANK)
    off = np.asarray(apart, dtype=np.uint8).max(axis=2)
    off[NAME_SHIFT:-NAME_SHIFT, NAME_SHIFT:-NAME_SHIFT] = 0
    return int(off.max()) <= EDGE_SLACK
