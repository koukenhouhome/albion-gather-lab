"""Fakes for tests here and in other packages (#6, #7): a window system and a frame source.

No Win32, no GPU: everything comes from plain data the test sets up.
"""

from dataclasses import dataclass, field

import numpy as np

from agl_contracts import ClientGeometry, SessionClock
from agl_io.capture import FrameSourceBase, Pixels
from agl_io.window import Monitor, Rect


@dataclass
class FakeWindow:
    pid: int
    client: Rect | None
    title: str = "Albion Online Client"
    visible: bool = True
    minimized: bool = False
    owned: bool = False
    dpi: int | None = 192
    frame: Rect | None = None
    outer: Rect | None = None


@dataclass
class FakeSystem:
    """Implements `WindowSystem` from plain data."""

    processes: dict[int, str] = field(default_factory=dict[int, str])
    windows: dict[int, FakeWindow] = field(default_factory=dict[int, FakeWindow])
    foreground: int | None = None
    display: Monitor = field(
        default_factory=lambda: Monitor(Rect(0, 0, 3840, 2160), True, "\\\\.\\DISPLAY1")
    )

    def process_ids(self, exe_name: str) -> list[int]:
        return [pid for pid, name in self.processes.items() if name.lower() == exe_name.lower()]

    def top_level_windows(self) -> list[int]:
        return list(self.windows)

    def window_pid(self, hwnd: int) -> int:
        return self.windows[hwnd].pid

    def exists(self, hwnd: int) -> bool:
        return hwnd in self.windows

    def is_visible(self, hwnd: int) -> bool:
        return self.windows[hwnd].visible

    def is_minimized(self, hwnd: int) -> bool:
        return self.windows[hwnd].minimized

    def has_owner(self, hwnd: int) -> bool:
        return self.windows[hwnd].owned

    def title(self, hwnd: int) -> str:
        return self.windows[hwnd].title

    def foreground_window(self) -> int | None:
        return self.foreground

    def client_rect_on_screen(self, hwnd: int) -> Rect | None:
        window = self.windows.get(hwnd)
        return None if window is None else window.client

    def frame_bounds(self, hwnd: int) -> Rect | None:
        return self.windows[hwnd].frame

    def window_rect(self, hwnd: int) -> Rect | None:
        return self.windows[hwnd].outer

    def dpi(self, hwnd: int) -> int | None:
        return self.windows[hwnd].dpi

    def monitor(self, hwnd: int) -> Monitor | None:
        return self.display


def gradient(height: int, width: int) -> Pixels:
    """A BGRA image whose pixel (x, y) has blue = x % 256 and green = y % 256."""
    image = np.zeros((height, width, 4), dtype=np.uint8)
    image[..., 0] = np.arange(width, dtype=np.uint16)[None, :] % 256
    image[..., 1] = np.arange(height, dtype=np.uint16)[:, None] % 256
    image[..., 3] = 255
    return image


class FakeFrameSource(FrameSourceBase):
    """Publishes whatever the test hands to `push`; no thread of its own."""

    source = "fake"

    def __init__(self, clock: SessionClock | None = None) -> None:
        super().__init__(hwnd=1, system=FakeSystem(), clock=clock or SessionClock())
        self.started = False
        self.stopped = False

    def _start(self) -> None:
        self.started = True

    def _stop(self) -> None:
        self.stopped = True

    def push(self, pixels: Pixels, geometry: ClientGeometry, present_ns: int | None = None) -> None:
        self._publish(pixels, geometry, present_ns)
