"""Screen capture behind one frame source interface (ADR 0005, Issue #5).

Two backends: `WgcFrameSource` (Windows Graphics Capture, one window) and `DxcamFrameSource`
(DXGI Desktop Duplication, the primary monitor). Both crop to the game's client area, publish
BGRA frames and keep only the newest one.
"""

from typing import Literal

from agl_contracts import SessionClock
from agl_io.capture._base import FrameSourceBase, crop_to_client
from agl_io.capture.dxgi import DxcamFrameSource
from agl_io.capture.frame import (
    CaptureError,
    CaptureStats,
    Frame,
    FrameSource,
    LatestFrameSlot,
    Pixels,
)
from agl_io.capture.wgc import WgcFrameSource
from agl_io.window import WindowSystem

type Backend = Literal["wgc", "dxcam"]
BACKENDS: tuple[Backend, ...] = ("wgc", "dxcam")


def open_frame_source(
    backend: Backend,
    hwnd: int,
    system: WindowSystem,
    clock: SessionClock,
    *,
    capture_cursor: bool = False,
) -> FrameSource:
    """Create a frame source for the game window `hwnd`; call `start()` (or use `with`) next.

    `capture_cursor` only applies to WGC; DXGI Desktop Duplication never draws the pointer.
    """
    match backend:
        case "wgc":
            return WgcFrameSource(hwnd, system, clock, capture_cursor=capture_cursor)
        case "dxcam":
            return DxcamFrameSource(hwnd, system, clock)


__all__ = [
    "BACKENDS",
    "Backend",
    "CaptureError",
    "CaptureStats",
    "DxcamFrameSource",
    "Frame",
    "FrameSource",
    "FrameSourceBase",
    "LatestFrameSlot",
    "Pixels",
    "WgcFrameSource",
    "crop_to_client",
    "open_frame_source",
]
