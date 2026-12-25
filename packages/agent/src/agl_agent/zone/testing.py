"""Drawing the line under the minimap for tests: no recording needed (Issue #92).

Known zones are drawn with their kept pictures, others by writing any text on the same paper. The
drawn line is read by the same code as a real one.
"""

from __future__ import annotations

from typing import Final

import cv2
import numpy as np

from agl_agent.nodes.detector import BgrImage
from agl_agent.state import CALIBRATED_SIZE
from agl_agent.zone.known import built_in_zones
from agl_agent.zone.line import ZONE_LINE_RECT
from agl_io.capture import Pixels

GROUND: Final = (60, 110, 170)
_TEXT_FROM: Final = 106
_CLOCK_FROM: Final = 220
_SEEN_THROUGH: Final = 0.2
"""How much of the scene shows through the paper."""

_PICTURES: Final = {zone.name: zone.picture for zone in reversed(built_in_zones())}
"""The first picture of each zone."""


def draw_line(name: str, scene: int = 0) -> BgrImage:
    """The strip with a zone's name. Another `scene` shows other scenery through the paper."""
    kept = _PICTURES.get(name)
    line = _write(name) if kept is None else kept
    if scene == 0:
        return line.copy()
    noise = np.random.default_rng(scene).integers(0, 256, (2, 7, 3), dtype=np.uint8)
    behind = cv2.resize(noise, (line.shape[1], line.shape[0]), interpolation=cv2.INTER_CUBIC)
    mixed = line * (1 - _SEEN_THROUGH) + behind * _SEEN_THROUGH
    return np.asarray(mixed.round(), dtype=np.uint8)


def draw_zone(name: str | None, scene: int = 0, *, brightness: float = 1.0) -> Pixels:
    """A BGRA client area with the line, or without it when `name` is None (loading, a panel)."""
    width, height = CALIBRATED_SIZE
    image = np.zeros((height, width, 4), dtype=np.uint8)
    image[..., 3] = 255
    if name is not None:
        rect = ZONE_LINE_RECT
        image[..., :3] = GROUND
        strip = draw_line(name, scene) * brightness
        image[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, :3] = strip.round()
    return image


def _write(name: str) -> BgrImage:
    """The paper of a kept picture with another name on it."""
    line = _PICTURES["Fractured Ground"].copy()
    field = line[:, _TEXT_FROM:_CLOCK_FROM]
    paper = cv2.morphologyEx(
        field, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    )
    scale = 4
    ink = np.zeros((paper.shape[0] * scale, paper.shape[1] * scale), dtype=np.uint8)
    font, size, thickness = cv2.FONT_HERSHEY_SIMPLEX, 1.4, 5
    (width, _), _ = cv2.getTextSize(name, font, size, thickness)
    size *= min(1.0, (ink.shape[1] - 4 * scale) / width)
    cv2.putText(ink, name, (scale, 17 * scale), font, size, 255, thickness, cv2.LINE_AA)
    small = cv2.resize(ink, (paper.shape[1], paper.shape[0]), interpolation=cv2.INTER_AREA)
    shade = 1.0 - 0.35 * (small.astype(np.float32) / 255.0)[..., None]
    line[:, _TEXT_FROM:_CLOCK_FROM] = (paper * shade).round().astype(np.uint8)
    return line
