"""Where the target's name is and how its picture is prepared for the recogniser (Issue #136).

Says nothing about whether there is a target: the caller asks the state tree first (`engaged`)
and only then cuts the name out.
"""

from __future__ import annotations

from typing import Final

import cv2
import numpy as np

from agl_agent.nodes.detector import BgrImage
from agl_agent.state import CALIBRATED_SIZE, ClientRect
from agl_io.capture import Frame, Pixels

TARGET_NAME_RECT: Final = ClientRect(340, 22, 108, 18)
"""The inside of the target name plate on a 1920x1080 client area: room for the six-character
names seen so far, without the plate's frame, which the recogniser takes for letters."""


def prepare_name(part: Pixels) -> BgrImage:
    """The plate's cut-out in grey, as three equal channels.

    Without the plate's brown the recogniser is surer of its characters and stands a shift of
    the rectangle by two pixels (docs/trials/2026-12-25-name-ocr.md). It scales the picture to
    48 pixels high itself; enlarging it before did not help.
    """
    grey = cv2.cvtColor(np.ascontiguousarray(part[..., :3]), cv2.COLOR_BGR2GRAY)
    return np.asarray(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR), dtype=np.uint8)


def target_name_image(frame: Frame) -> BgrImage | None:
    """The picture to hand to `TextReader.read`; None when the client size is not calibrated."""
    if (frame.meta.width, frame.meta.height) != CALIBRATED_SIZE:
        return None
    return prepare_name(TARGET_NAME_RECT.cut(frame))
