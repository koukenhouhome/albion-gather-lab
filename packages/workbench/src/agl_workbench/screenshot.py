"""Cut, encode and optionally save a screenshot of the newest frame (Issue #7, decisions 7 and 8).

Always the original resolution: a region that does not fit the frame is refused, never clipped or
scaled, so pixel (x, y) of the picture is client-area pixel (region.x + x, region.y + y).
"""

import datetime
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from agl_contracts import CoordinateSpace, Timestamp
from agl_io.capture import Frame, Pixels

JPEG_QUALITY: Final = 90
_PNG_LEVEL: Final = 1
"""Fastest: about 0.2 s for a 1080p game frame; higher levels save little (measured for #7)."""
MAX_IMAGE_BYTES: Final = 7_000_000
"""The Claude API takes at most 10 MB of base64 per image, i.e. 7.5 MB of data."""
_NAME: Final = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")

type ImageFormat = Literal["png", "jpeg"]


class ScreenshotError(ValueError):
    """The screenshot cannot be taken as asked; the message says why."""


class Region(BaseModel):
    """A rectangle in client-area pixels (`client_px`): (0, 0) is the top-left of the game."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: Annotated[int, Field(ge=0)]
    y: Annotated[int, Field(ge=0)]
    width: Annotated[int, Field(ge=1)]
    height: Annotated[int, Field(ge=1)]


class ScreenshotInfo(BaseModel):
    """What the picture shows and when it was captured."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_id: int
    ts: Timestamp
    """When the frame was captured; `monotonic_ns` is on the same clock as the audit log."""
    age_ms: int
    """How old the frame was when it was picked. Large while the game is minimized."""
    space: Literal[CoordinateSpace.CLIENT_PX] = CoordinateSpace.CLIENT_PX
    region: Region
    frame_width: int
    frame_height: int
    source: str
    format: ImageFormat
    saved_path: str | None = None


@dataclass(frozen=True, slots=True)
class Screenshot:
    data: bytes
    info: ScreenshotInfo


def take(
    frame: Frame,
    now_ns: int,
    directory: Path,
    region: Region | None = None,
    image_format: ImageFormat | None = None,
    save_as: str | None = None,
) -> Screenshot:
    """Encode `region` of `frame` (all of it by default).

    Without `image_format` a region is PNG (lossless, for detail) and a whole frame is JPEG (for
    the overview). With `save_as` a PNG also goes to `directory`.
    """
    # A plain name only: it becomes part of a file name and must not leave the directory.
    if save_as is not None and not _NAME.fullmatch(save_as):
        raise ScreenshotError(
            f"save_as {save_as!r} must be 1-64 lowercase letters, digits or hyphens, "
            "e.g. 'mining-bar-before'"
        )
    height, width = frame.pixels.shape[:2]
    area = region or Region(x=0, y=0, width=width, height=height)
    if area.x + area.width > width or area.y + area.height > height:
        raise ScreenshotError(
            f"region x={area.x} y={area.y} {area.width}x{area.height} does not fit into the "
            f"{width}x{height} client area"
        )
    pixels = frame.pixels[area.y : area.y + area.height, area.x : area.x + area.width]
    chosen: ImageFormat = image_format or ("jpeg" if region is None else "png")
    data = encode(pixels, chosen)
    if len(data) > MAX_IMAGE_BYTES:
        raise ScreenshotError(
            f"the {chosen} image is too large ({len(data) / 1e6:.1f} MB); "
            "ask for a smaller region or for jpeg"
        )
    saved_path = None
    if save_as is not None:
        png = data if chosen == "png" else encode(pixels, "png")
        saved_path = str(_save(png, directory, frame.meta.frame_id, save_as))
    info = ScreenshotInfo(
        frame_id=frame.meta.frame_id,
        ts=frame.meta.ts,
        age_ms=max(0, (now_ns - frame.meta.ts.monotonic_ns) // 1_000_000),
        region=area,
        frame_width=width,
        frame_height=height,
        source=frame.meta.source,
        format=chosen,
        saved_path=saved_path,
    )
    return Screenshot(data=data, info=info)


def encode(pixels: Pixels, image_format: ImageFormat) -> bytes:
    """Encode BGRA pixels without the alpha channel, which capture leaves meaningless."""
    bgr = np.ascontiguousarray(pixels[..., :3])
    if image_format == "png":
        ok, buffer = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, _PNG_LEVEL])
    else:
        ok, buffer = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError(f"could not encode a {image_format} image")
    return buffer.tobytes()


def _save(png: bytes, directory: Path, frame_id: int, name: str) -> Path:
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = directory / f"{stamp}-f{frame_id}-{name}.png"
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as file:  # never overwrite an earlier screenshot
            file.write(png)
    except FileExistsError:
        raise ScreenshotError(f"{path.name} already exists; use another name") from None
    return path
