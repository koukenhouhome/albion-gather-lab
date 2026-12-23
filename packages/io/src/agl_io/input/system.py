"""The interfaces the input controller depends on, so its logic runs against fakes (ADR 0004).

- `InputSystem` sends raw events (Win32 `SendInput`) and reads the cursor position.
- `InputMonitor` watches every keyboard and mouse event (low-level hooks) and reports to an
  `InputListener`: human input, the emergency stop key, and our own input coming back.
- `Clock` gives time and waits; `FrameLookup` finds frames; `AuditSink` stores audit records.
"""

import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from agl_contracts import FrameRef, InputAudit, MouseButton, ScreenPoint
from agl_io.capture import Frame

# --- raw events, in screen pixels -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RawMove:
    """Move the cursor to an absolute screen position."""

    to: ScreenPoint


@dataclass(frozen=True, slots=True)
class RawButton:
    button: MouseButton
    down: bool


@dataclass(frozen=True, slots=True)
class RawWheel:
    clicks: int
    """Notches; positive is up (or right when horizontal)."""
    horizontal: bool = False


@dataclass(frozen=True, slots=True)
class RawKey:
    scan_code: int
    extended: bool
    down: bool


type RawInput = RawMove | RawButton | RawWheel | RawKey


class InputSendError(RuntimeError):
    """The system accepted fewer events than were sent (e.g. blocked by UIPI)."""

    def __init__(self, sent: int, total: int, detail: str = "") -> None:
        super().__init__(f"sent {sent} of {total} input events {detail}".strip())
        self.sent = sent
        self.total = total


class InputSystem(Protocol):
    """Sends input. The real one tags every event so our own hook can recognise it."""

    def send(self, events: tuple[RawInput, ...]) -> None:
        """Send all events in one batch; raise `InputSendError` if not all went through."""
        ...

    def cursor_position(self) -> ScreenPoint: ...


class FocusMethod(StrEnum):
    """How the game window was brought to the foreground (Issue #39); named in the audit log."""

    SET_FOREGROUND_WINDOW = "set_foreground_window"
    ATTACH_THREAD_INPUT = "attach_thread_input"


class WindowFocus(Protocol):
    """Brings a window to the foreground (Issue #39). Sends no input events.

    Windows lets only some processes move the foreground (the foreground lock): a background
    process's `SetForegroundWindow` usually just flashes the taskbar button. The controller tries
    `set_foreground` first and `attach_and_set_foreground` once if the window did not arrive, and
    judges success by the foreground window afterwards, not by what these return.
    """

    def set_foreground(self, hwnd: int) -> bool:
        """`SetForegroundWindow`; whether Windows said it succeeded."""
        ...

    def attach_and_set_foreground(self, hwnd: int) -> bool:
        """Attach this thread's input to the foreground window's thread (`AttachThreadInput`),
        then `SetForegroundWindow` and `BringWindowToTop`, then detach; whether Windows said
        `SetForegroundWindow` succeeded."""
        ...


# --- monitoring ------------------------------------------------------------------------------


class InputListener(Protocol):
    """What a monitor reports. Called on the monitor's thread: implementations must be quick."""

    def human_input(self, keyboard: bool, injected: bool) -> None:
        """An event without our tag arrived (decision 6: injected by others counts too)."""
        ...

    def hotkey(self, injected: bool) -> None:
        """The emergency stop key went down. Only `injected=False` may clear a stop."""
        ...

    def own_input(self) -> None:
        """One of our own tagged events came back through the hook."""
        ...


class InputMonitor(Protocol):
    def start(self, listener: InputListener) -> None: ...

    def stop(self) -> None: ...

    @property
    def alive(self) -> bool:
        """Whether the hooks are installed and their thread is running."""
        ...


# --- time, frames, audit ---------------------------------------------------------------------


class Clock(Protocol):
    def now_ns(self) -> int:
        """Monotonic time, on the same clock as frame timestamps."""
        ...

    def sleep_until(self, deadline_ns: int, wake: threading.Event) -> None:
        """Return at `deadline_ns`, or earlier once `wake` is set."""
        ...


class MonotonicClock:
    """The real clock: `time.monotonic_ns`, with millisecond-precise waits.

    `time.sleep` uses a high-resolution waitable timer on Windows (Python 3.11+), so short
    sleeps land within about a millisecond; the last stretch is a short spin.
    """

    _SPIN_NS = 1_500_000
    _SLICE_S = 0.005

    def now_ns(self) -> int:
        return time.monotonic_ns()

    def sleep_until(self, deadline_ns: int, wake: threading.Event) -> None:
        while not wake.is_set():
            left = deadline_ns - time.monotonic_ns()
            if left <= 0:
                return
            if left > self._SPIN_NS:
                time.sleep(min(self._SLICE_S, (left - self._SPIN_NS) / 1e9))


class FrameLookup(Protocol):
    """Finds frames by reference. Callers keep the frames they decide on (see `PinnedFrames`)."""

    def frame(self, ref: FrameRef) -> Frame | None: ...

    def latest(self) -> Frame | None: ...

    def wait_newer(self, after: int | None, timeout: float) -> Frame | None: ...


class AuditSink(Protocol):
    def check(self) -> None:
        """Raise `OSError` if records cannot be appended now (the controller then sends nothing)."""
        ...

    def append(self, record: InputAudit) -> None: ...
