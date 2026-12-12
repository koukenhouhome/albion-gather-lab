"""What every capture backend shares: crop, stamp, number and publish frames."""

import threading
from abc import ABC, abstractmethod
from types import TracebackType
from typing import ClassVar, Self

import numpy as np

from agl_contracts import ClientGeometry, FrameMeta, SessionClock
from agl_io.capture.frame import CaptureStats, Frame, LatestFrameSlot, Pixels
from agl_io.window import Rect, WindowSystem


def client_rect(geometry: ClientGeometry) -> Rect:
    """The client area as a screen rectangle."""
    left, top = geometry.origin.x, geometry.origin.y
    return Rect(left=left, top=top, right=left + geometry.width, bottom=top + geometry.height)


def crop_to_client(image: Pixels, covers: Rect, geometry: ClientGeometry) -> Pixels | None:
    """Cut the client area out of `image`, which shows the screen rectangle `covers`.

    Return a view (no copy), or None if `image` does not match `covers` or does not contain the
    whole client area.
    """
    if image.shape[:2] != (covers.height, covers.width):
        return None
    client = client_rect(geometry)
    if not covers.contains(client):
        return None
    x, y = client.left - covers.left, client.top - covers.top
    return image[y : y + client.height, x : x + client.width]


class FrameSourceBase(ABC):
    """Common lifecycle and publishing; subclasses only start, stop and feed `_publish`."""

    source: ClassVar[str]

    def __init__(self, hwnd: int, system: WindowSystem, clock: SessionClock) -> None:
        self._hwnd = hwnd
        self._system = system
        self._clock = clock
        self._slot = LatestFrameSlot()
        self._lock = threading.Lock()
        self._next_id = 0
        self._rejected = 0
        self._last_error: str | None = None
        self._started = False
        self._stopped = False

    @property
    def hwnd(self) -> int:
        return self._hwnd

    def start(self) -> None:
        with self._lock:
            if self._started or self._stopped:
                raise RuntimeError(f"{self.source} frame source was already started or stopped")
            self._started = True
        self._start()

    def stop(self) -> None:
        with self._lock:
            if self._stopped or not self._started:
                self._stopped = True
                self._slot.close()
                return
            self._stopped = True
        try:
            self._stop()
        finally:
            self._slot.close()

    @property
    def stopping(self) -> bool:
        return self._stopped

    def latest(self) -> Frame | None:
        return self._slot.latest()

    def wait_newer(self, after: int | None, timeout: float) -> Frame | None:
        return self._slot.wait_newer(after, timeout)

    def stats(self) -> CaptureStats:
        with self._lock:
            return CaptureStats(
                published=self._next_id, rejected=self._rejected, last_error=self._last_error
            )

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    @abstractmethod
    def _start(self) -> None: ...

    @abstractmethod
    def _stop(self) -> None: ...

    def _publish(
        self, client_pixels: Pixels, geometry: ClientGeometry, present_ns: int | None
    ) -> None:
        """Stamp, number and publish one frame. `client_pixels` may be a view of a buffer the
        backend reuses; it is copied here, once."""
        ts = self._clock.stamp()
        pixels = np.array(client_pixels, dtype=np.uint8, order="C", copy=True)
        pixels.flags.writeable = False
        with self._lock:
            frame_id = self._next_id
            self._next_id += 1
        meta = FrameMeta(frame_id=frame_id, ts=ts, source=self.source, geometry=geometry)
        self._slot.put(Frame(meta=meta, pixels=pixels, present_ns=present_ns))

    def _reject(self) -> None:
        with self._lock:
            self._rejected += 1

    def _record_error(self, error: BaseException) -> None:
        with self._lock:
            self._last_error = f"{type(error).__name__}: {error}"
