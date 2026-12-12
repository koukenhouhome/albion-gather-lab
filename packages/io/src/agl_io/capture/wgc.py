"""Windows Graphics Capture backend: captures one window, even when other windows cover it.

Uses the `windows-capture` package (MIT, Issue #5). WGC delivers the whole window including
its title bar and borders; the frame is cropped to the client area here.
"""

import importlib
from typing import Any, Final, Protocol, cast

from agl_contracts import SessionClock
from agl_io.capture._base import FrameSourceBase, crop_to_client
from agl_io.capture.frame import CaptureError, Pixels
from agl_io.window import Rect, WindowSystem, client_geometry

_TICK_NS: Final = 100
"""WGC frame times (`SystemRelativeTime`) count 100-ns ticks of QueryPerformanceCounter time."""


class _NativeFrame(Protocol):
    frame_buffer: Pixels
    width: int
    height: int
    timespan: int


class _InternalControl(Protocol):
    def stop(self) -> None: ...


class _CaptureControl(Protocol):
    def stop(self) -> None: ...

    def wait(self) -> None: ...


class _WindowsCapture(Protocol):
    frame_handler: Any
    closed_handler: Any

    def start_free_threaded(self) -> _CaptureControl: ...


class _WindowsCaptureModule(Protocol):
    def WindowsCapture(  # noqa: N802 - mirrors the library's class name
        self,
        *,
        cursor_capture: bool | None,
        draw_border: bool | None,
        window_hwnd: int | None,
    ) -> _WindowsCapture: ...


def window_capture_bounds(system: WindowSystem, hwnd: int, width: int, height: int) -> Rect | None:
    """The screen rectangle a WGC window frame of `width` x `height` shows.

    WGC captures the visible window bounds (DWM extended frame bounds); fall back to the window
    rectangle and the client area in case a window reports them differently. None if no
    candidate has the frame's size, e.g. while the window is being resized.
    """
    candidates = (
        system.frame_bounds(hwnd),
        system.window_rect(hwnd),
        system.client_rect_on_screen(hwnd),
    )
    for rect in candidates:
        if rect is not None and (rect.width, rect.height) == (width, height):
            return rect
    return None


class WgcFrameSource(FrameSourceBase):
    """Capture one window with Windows Graphics Capture."""

    source = "wgc"

    def __init__(
        self,
        hwnd: int,
        system: WindowSystem,
        clock: SessionClock,
        *,
        capture_cursor: bool = False,
        draw_border: bool | None = None,
    ) -> None:
        super().__init__(hwnd, system, clock)
        self._capture_cursor = capture_cursor
        self._draw_border = draw_border
        self._control: _CaptureControl | None = None
        self._closed = False

    @property
    def closed(self) -> bool:
        """Whether WGC ended the session on its own, usually because the window closed."""
        return self._closed

    def _start(self) -> None:
        module = cast(_WindowsCaptureModule, importlib.import_module("windows_capture"))
        try:
            capture = module.WindowsCapture(
                cursor_capture=self._capture_cursor,
                draw_border=self._draw_border,
                window_hwnd=self._hwnd,
            )
            capture.frame_handler = self._on_frame_arrived
            capture.closed_handler = self._on_closed
            self._control = capture.start_free_threaded()
        except Exception as error:
            raise CaptureError(f"WGC could not start on window {self._hwnd:#x}: {error}") from error

    def _stop(self) -> None:
        if self._control is not None:
            self._control.stop()
            self._control.wait()

    def _on_frame_arrived(self, frame: _NativeFrame, control: _InternalControl) -> None:
        if self.stopping:
            control.stop()
            return
        try:
            geometry = client_geometry(self._system, self._hwnd)
            bounds = window_capture_bounds(self._system, self._hwnd, frame.width, frame.height)
            pixels = (
                None
                if geometry is None or bounds is None
                else crop_to_client(frame.frame_buffer, bounds, geometry)
            )
            if geometry is None or pixels is None:
                self._reject()
                return
            self._publish(pixels, geometry, present_ns=frame.timespan * _TICK_NS)
        except Exception as error:  # never let an error kill the native capture thread
            self._record_error(error)

    def _on_closed(self) -> None:
        self._closed = True
        self._slot.close()
