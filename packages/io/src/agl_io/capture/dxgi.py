"""DXGI Desktop Duplication backend through `dxcam` (MIT, Issue #5).

Duplicates the whole primary monitor as composed on screen and crops the game's client area out
of it, so whatever covers the game window is captured too. The mouse pointer is never drawn:
Desktop Duplication reports it separately and dxcam does not composite it.
"""

import importlib
import threading
import time
from typing import Final, Protocol, cast

from agl_contracts import SessionClock
from agl_io.capture._base import FrameSourceBase, client_rect
from agl_io.capture.frame import CaptureError, Pixels
from agl_io.window import WindowSystem, client_geometry

_NS_PER_S: Final = 1_000_000_000


class _Duplicator(Protocol):
    latest_frame_ticks: int
    performance_frequency: int


class _Camera(Protocol):
    width: int
    height: int
    _duplicator: _Duplicator

    def grab(
        self,
        region: tuple[int, int, int, int] | None = None,
        copy: bool = True,
        new_frame_only: bool = True,
    ) -> Pixels | None: ...

    def release(self) -> None: ...


class _DxcamModule(Protocol):
    def create(self, *, output_color: str, processor_backend: str) -> _Camera: ...


class DxcamFrameSource(FrameSourceBase):
    """Capture the game's client area from the primary monitor with DXGI Desktop Duplication.

    dxcam polls (`AcquireNextFrame` with a zero timeout), so a thread asks for a new frame every
    `poll_interval` seconds and the crop region follows the window on every grab.
    """

    source = "dxcam"

    def __init__(
        self,
        hwnd: int,
        system: WindowSystem,
        clock: SessionClock,
        *,
        poll_interval: float = 0.001,
    ) -> None:
        super().__init__(hwnd, system, clock)
        self._poll_interval = poll_interval
        self._camera: _Camera | None = None
        self._thread: threading.Thread | None = None

    def _start(self) -> None:
        monitor = self._system.monitor_rect(self._hwnd)
        if monitor is None:
            raise CaptureError(f"window {self._hwnd:#x} is on no monitor")
        _, primary = monitor
        if not primary:
            raise CaptureError("the dxcam backend captures the primary monitor only (Issue #5)")
        module = cast(_DxcamModule, importlib.import_module("dxcam"))
        try:
            self._camera = module.create(output_color="BGRA", processor_backend="numpy")
        except Exception as error:
            raise CaptureError(f"dxcam could not start: {error}") from error
        self._thread = threading.Thread(target=self._run, name="agl-dxcam", daemon=True)
        self._thread.start()

    def _stop(self) -> None:
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._camera is not None:
            self._camera.release()

    def _run(self) -> None:
        camera = self._camera
        assert camera is not None
        while not self.stopping:
            try:
                if not self._grab_once(camera):
                    time.sleep(self._poll_interval)
            except Exception as error:  # keep capturing; the stats show the last error
                self._record_error(error)
                time.sleep(self._poll_interval)

    def _grab_once(self, camera: _Camera) -> bool:
        """Grab one new frame if there is one; return whether a frame arrived."""
        geometry = client_geometry(self._system, self._hwnd)
        monitor = self._system.monitor_rect(self._hwnd)
        if geometry is None or monitor is None:
            return False
        monitor_rect, _ = monitor
        client = client_rect(geometry)
        if not monitor_rect.contains(client):
            self._reject()
            return False
        region = (
            client.left - monitor_rect.left,
            client.top - monitor_rect.top,
            client.right - monitor_rect.left,
            client.bottom - monitor_rect.top,
        )
        # copy=False: a view of dxcam's reusable buffer; _publish copies it once.
        pixels = camera.grab(region=region, copy=False, new_frame_only=True)
        if pixels is None:
            return False
        duplicator = camera._duplicator  # pyright: ignore[reportPrivateUsage]
        ticks, frequency = duplicator.latest_frame_ticks, duplicator.performance_frequency
        present_ns = ticks * _NS_PER_S // frequency if ticks > 0 and frequency > 0 else None
        self._publish(pixels, geometry, present_ns=present_ns)
        return True
