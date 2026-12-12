"""Frames, the frame source interface and the single-slot latest-frame buffer (ADR 0005).

A frame source keeps only the newest frame. A slow consumer skips frames instead of falling
behind: `frame_id` grows by one per published frame, so a gap tells the consumer how many it
missed. Nothing queues.
"""

import threading
import time
from dataclasses import dataclass
from types import TracebackType
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray

from agl_contracts import FrameMeta

type Pixels = NDArray[np.uint8]
"""BGRA pixels, shape (height, width, 4), C-contiguous and read-only."""


class CaptureError(RuntimeError):
    """A capture backend could not start or lost its target."""


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    """One captured frame: metadata (a contract) plus the pixels (not a contract)."""

    meta: FrameMeta
    pixels: Pixels
    """Covers exactly the client area: `pixels[y, x]` is `ClientPoint(x=x, y=y)`."""
    present_ns: int | None = None
    """When the backend says the frame was presented, on the same clock as
    `meta.ts.monotonic_ns` (QueryPerformanceCounter); None if the backend does not say."""

    def __post_init__(self) -> None:
        expected = (self.meta.height, self.meta.width, 4)
        if self.pixels.shape != expected or self.pixels.dtype != np.uint8:
            raise ValueError(
                f"pixels are {self.pixels.dtype} {self.pixels.shape}, expected uint8 {expected}"
            )
        if self.pixels.flags.writeable:
            raise ValueError("frame pixels must be read-only; consumers share them")

    @property
    def latency_ns(self) -> int | None:
        """Time from presentation to capture, if the backend reports presentation time."""
        if self.present_ns is None:
            return None
        return self.meta.ts.monotonic_ns - self.present_ns


@dataclass(frozen=True, slots=True)
class CaptureStats:
    """Counters of one frame source since it started."""

    published: int
    """Frames handed to the slot."""
    rejected: int
    """Frames the backend delivered but that could not be cropped to the client area, e.g.
    while the window was being resized or was partly off the captured monitor."""
    last_error: str | None
    """The last error raised on the capture thread, if any."""


class FrameSource(Protocol):
    """Where frames come from. Implementations: `WgcFrameSource`, `DxcamFrameSource`."""

    @property
    def source(self) -> str:
        """Backend name written into `FrameMeta.source`."""
        ...

    def start(self) -> None:
        """Start capturing in the background. A source starts once."""
        ...

    def stop(self) -> None:
        """Stop capturing and wake every waiter. Safe to call twice."""
        ...

    def latest(self) -> Frame | None:
        """The newest frame, or None before the first one. Never blocks."""
        ...

    def wait_newer(self, after: int | None, timeout: float) -> Frame | None:
        """Block until a frame with `frame_id > after` exists (any frame if `after` is None)
        and return the newest one; None on timeout or after `stop`."""
        ...

    def stats(self) -> CaptureStats: ...

    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...


class LatestFrameSlot:
    """Holds one frame. `put` replaces it; waiters see only the newest. Thread-safe."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._frame: Frame | None = None
        self._closed = False

    def put(self, frame: Frame) -> None:
        with self._changed:
            self._frame = frame
            self._changed.notify_all()

    def latest(self) -> Frame | None:
        with self._changed:
            return self._frame

    def wait_newer(self, after: int | None, timeout: float) -> Frame | None:
        deadline = time.monotonic() + timeout
        with self._changed:
            while not self._is_newer(self._frame, after):
                remaining = deadline - time.monotonic()
                if self._closed or remaining <= 0:
                    return None
                self._changed.wait(remaining)
            return self._frame

    def close(self) -> None:
        """Wake every waiter; later waits return at once unless a newer frame is already there."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    @staticmethod
    def _is_newer(frame: Frame | None, after: int | None) -> bool:
        return frame is not None and (after is None or frame.meta.frame_id > after)
