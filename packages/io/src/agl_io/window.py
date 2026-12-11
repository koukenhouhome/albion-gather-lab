"""Find the game window and describe where its client area is (Issue #5, acceptance criterion 1).

`probe_game` answers: is the game running, which window is it, is it in the foreground, where is
its client area on screen and how large, and what is the display scale. The Win32 calls sit
behind `WindowSystem`, so the logic is tested with a fake system (ADR 0004).
"""

from dataclasses import dataclass
from typing import Final, Protocol

from agl_contracts import ClientGeometry, ScreenPoint

ALBION_EXE: Final = "Albion-Online.exe"
"""Image name of the Albion Online game client process (not the launcher)."""

_BASE_DPI: Final = 96


@dataclass(frozen=True, slots=True)
class Rect:
    """A rectangle in screen physical pixels (`SCREEN_PX`); right and bottom are exclusive."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def contains(self, other: Rect) -> bool:
        """Whether `other` lies entirely inside this rectangle."""
        return (
            self.left <= other.left
            and self.top <= other.top
            and other.right <= self.right
            and other.bottom <= self.bottom
        )


@dataclass(frozen=True, slots=True)
class Monitor:
    """A display monitor."""

    rect: Rect
    """Its area on the virtual desktop."""
    primary: bool
    device_name: str
    """GDI device name, e.g. "\\\\.\\DISPLAY2"; DXGI names its outputs the same way."""


class WindowSystem(Protocol):
    """The window-system queries the probe and the capture backends need."""

    def process_ids(self, exe_name: str) -> list[int]:
        """Ids of running processes whose image name is `exe_name` (case-insensitive)."""
        ...

    def top_level_windows(self) -> list[int]:
        """Handles of all top-level windows."""
        ...

    def window_pid(self, hwnd: int) -> int: ...

    def exists(self, hwnd: int) -> bool: ...

    def is_visible(self, hwnd: int) -> bool: ...

    def is_minimized(self, hwnd: int) -> bool: ...

    def has_owner(self, hwnd: int) -> bool:
        """Whether the window is owned by another (dialogs, tool windows)."""
        ...

    def title(self, hwnd: int) -> str: ...

    def foreground_window(self) -> int | None: ...

    def client_rect_on_screen(self, hwnd: int) -> Rect | None:
        """The client area in screen pixels, or None if the window is gone."""
        ...

    def frame_bounds(self, hwnd: int) -> Rect | None:
        """The visible window bounds without the invisible resize border (DWM)."""
        ...

    def window_rect(self, hwnd: int) -> Rect | None:
        """The window rectangle including the invisible resize border."""
        ...

    def dpi(self, hwnd: int) -> int | None:
        """The DPI of the monitor the window is on."""
        ...

    def monitor(self, hwnd: int) -> Monitor | None:
        """The monitor the window is on (the one it overlaps most), or None if on none."""
        ...


@dataclass(frozen=True, slots=True)
class GameWindow:
    """The game's main window at one moment."""

    hwnd: int
    pid: int
    title: str
    foreground: bool
    minimized: bool
    geometry: ClientGeometry | None
    """Where the client area is on screen; None while the window is minimized (no client area)."""

    @property
    def scale(self) -> float | None:
        """Display scale of the window's monitor, e.g. 2.0 at 200 %; None if unknown."""
        if self.geometry is None or self.geometry.dpi is None:
            return None
        return self.geometry.dpi / _BASE_DPI


@dataclass(frozen=True, slots=True)
class GameProbe:
    """Result of one probe."""

    running: bool
    """Whether a game process is running, even if it has no window yet."""
    window: GameWindow | None
    """The main window, or None if the game is not running or has not opened it yet."""


def client_geometry(system: WindowSystem, hwnd: int) -> ClientGeometry | None:
    """The client area of `hwnd` as a `ClientGeometry`, or None if minimized, empty or gone."""
    if system.is_minimized(hwnd):
        return None
    rect = system.client_rect_on_screen(hwnd)
    if rect is None or rect.width <= 0 or rect.height <= 0:
        return None
    return ClientGeometry(
        origin=ScreenPoint(x=rect.left, y=rect.top),
        width=rect.width,
        height=rect.height,
        dpi=system.dpi(hwnd),
    )


def describe_window(system: WindowSystem, hwnd: int) -> GameWindow | None:
    """Read the current state of a known window, or None if it no longer exists."""
    if not system.exists(hwnd):
        return None
    return GameWindow(
        hwnd=hwnd,
        pid=system.window_pid(hwnd),
        title=system.title(hwnd),
        foreground=system.foreground_window() == hwnd,
        minimized=system.is_minimized(hwnd),
        geometry=client_geometry(system, hwnd),
    )


def probe_game(system: WindowSystem, exe_name: str = ALBION_EXE) -> GameProbe:
    """Find the game process and its main window.

    The main window is a visible, unowned top-level window of a game process. If there are
    several, the one with the largest client area wins (a loading splash is smaller).
    """
    pids = set(system.process_ids(exe_name))
    if not pids:
        return GameProbe(running=False, window=None)
    candidates = [
        hwnd
        for hwnd in system.top_level_windows()
        if system.window_pid(hwnd) in pids
        and system.is_visible(hwnd)
        and not system.has_owner(hwnd)
    ]
    if not candidates:
        return GameProbe(running=True, window=None)

    def area(hwnd: int) -> int:
        rect = system.client_rect_on_screen(hwnd)
        return 0 if rect is None else rect.width * rect.height

    return GameProbe(running=True, window=describe_window(system, max(candidates, key=area)))


def default_system() -> WindowSystem:
    """The real Win32 window system; also makes the process Per-Monitor DPI Aware V2."""
    # Imported here: the module is Windows-only and binds Win32 functions on import.
    from agl_io._win32 import Win32WindowSystem

    return Win32WindowSystem()
