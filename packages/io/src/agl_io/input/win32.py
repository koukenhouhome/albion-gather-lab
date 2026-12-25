"""The real input system and input monitor: Win32 `SendInput` and low-level hooks (ADR 0004).

- `Win32InputSystem` sends mouse events with absolute virtual-desktop coordinates and keyboard
  events as scan codes. Every event carries `INPUT_TAG` in `dwExtraInfo`, which is how our own
  hook tells our input from everyone else's.
- `Win32InputMonitor` installs `WH_KEYBOARD_LL` and `WH_MOUSE_LL` on a thread of its own with a
  message loop. Every event without our tag is human input (Issue #6 decision 6), whether or not
  Windows flags it as injected. The emergency stop key is reported with its injected flag, so
  the controller can refuse to let a program clear the stop.

Not used, on purpose (ADR 0004): `PostMessage` (games read raw input) and driver-level or
hardware-emulated input (ADR 0001).

Limits worth knowing:
- `dwExtraInfo` is not a secret: a program that sends our tag is taken for us. The tag exists to
  recognise our own echo, not to authenticate.
- Windows drops a low-level hook whose callback takes longer than `LowLevelHooksTimeout`
  without telling anyone. The callbacks here only queue a signal; the controller additionally
  trips the stop if our own input stops coming back through the hook (decision 8).
- Nothing can release keys if the process is killed outright (`TerminateProcess`); the hold
  limits and the watchdog keep that window short while the process lives. The next controller
  to start notices (`Win32InputOwnership`) and sends an up for everything Windows reports down
  (`Win32InputSystem.pressed`, Issue #29).
- `Win32InputOwnership` is a named mutex in the `Global\\` namespace: one input controller per
  machine (ADR 0013). Windows closes a dead process's handles, so the mutex never outlives its
  owner; the marker file next to it is what says the owner did not release cleanly.
"""

import contextlib
import ctypes
import json
import os
import sys
import threading
from ctypes import wintypes
from pathlib import Path
from typing import Any, Final

from agl_contracts import MouseButton, ScreenPoint
from agl_io.input.audit import AuditLog, default_audit_dir
from agl_io.input.config import HotKey, SafetyConfig
from agl_io.input.controller import InputController
from agl_io.input.system import (
    AuditSink,
    FrameLookup,
    InputListener,
    InputOwnedError,
    InputOwner,
    InputSendError,
    RawButton,
    RawInput,
    RawKey,
    RawMove,
    RawWheel,
)
from agl_io.window import ALBION_EXE, Rect

if sys.platform != "win32":  # pragma: no cover - the project targets Windows only (ADR 0009)
    raise ImportError("agl_io.input.win32 needs Windows")

from agl_io._win32 import ensure_per_monitor_dpi_awareness

INPUT_TAG: Final = 0x4147_4C49
"""`dwExtraInfo` of every event we send ("AGLI")."""

INPUT_MOUSE: Final = 0
INPUT_KEYBOARD: Final = 1
MOUSEEVENTF_MOVE: Final = 0x0001
MOUSEEVENTF_WHEEL: Final = 0x0800
MOUSEEVENTF_HWHEEL: Final = 0x1000
MOUSEEVENTF_VIRTUALDESK: Final = 0x4000
MOUSEEVENTF_ABSOLUTE: Final = 0x8000
KEYEVENTF_EXTENDEDKEY: Final = 0x0001
KEYEVENTF_KEYUP: Final = 0x0002
KEYEVENTF_SCANCODE: Final = 0x0008
WHEEL_DELTA: Final = 120

BUTTON_FLAGS: Final = {
    MouseButton.LEFT: (0x0002, 0x0004),
    MouseButton.RIGHT: (0x0008, 0x0010),
    MouseButton.MIDDLE: (0x0020, 0x0040),
}
"""(down, up) `MOUSEEVENTF_*` flags of each button."""

LLKHF_EXTENDED: Final = 0x01
LLKHF_LOWER_IL_INJECTED: Final = 0x02
LLKHF_INJECTED: Final = 0x10
LLMHF_INJECTED: Final = 0x01
LLMHF_LOWER_IL_INJECTED: Final = 0x02
WM_KEYDOWN: Final = 0x0100
WM_SYSKEYDOWN: Final = 0x0104
_BUTTON_MESSAGES: Final = {
    0x0201: RawButton(MouseButton.LEFT, True),
    0x0202: RawButton(MouseButton.LEFT, False),
    0x0204: RawButton(MouseButton.RIGHT, True),
    0x0205: RawButton(MouseButton.RIGHT, False),
    0x0207: RawButton(MouseButton.MIDDLE, True),
    0x0208: RawButton(MouseButton.MIDDLE, False),
}
"""`WM_LBUTTONDOWN` and so on, as the mouse hook names them."""
_RSHIFT_SCAN: Final = 0x36
VK_SHIFT: Final = 0x10
VK_CONTROL: Final = 0x11
VK_MENU: Final = 0x12
_VK_BUTTONS: Final = {
    0x01: MouseButton.LEFT,
    0x02: MouseButton.RIGHT,
    0x04: MouseButton.MIDDLE,
}
_VK_SKIPPED: Final = frozenset({0x01, 0x02, 0x03, 0x04, 0x05, 0x06, VK_SHIFT, VK_CONTROL, VK_MENU})
"""Mouse buttons (read separately) and the generic modifiers, which Windows also reports through
their left and right keys (0xA0-0xA5)."""
_MAPVK_VK_TO_VSC_EX: Final = 4
_ERROR_ALREADY_EXISTS: Final = 183
INPUT_MUTEX: Final = "Global\\agl-input-controller"
"""The machine-wide name of input ownership (ADR 0013)."""

_WH_KEYBOARD_LL: Final = 13
_WH_MOUSE_LL: Final = 14
_WM_QUIT: Final = 0x0012
_PM_NOREMOVE: Final = 0
_SM_XVIRTUALSCREEN: Final = 76
_SM_YVIRTUALSCREEN: Final = 77
_SM_CXVIRTUALSCREEN: Final = 78
_SM_CYVIRTUALSCREEN: Final = 79

_ULONG_PTR = ctypes.c_size_t
_LRESULT = ctypes.c_ssize_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = (
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    )


class KEYBDINPUT(ctypes.Structure):
    _fields_ = (
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    )


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = (("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD))


class _InputUnion(ctypes.Union):
    _fields_ = (("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT))


class INPUT(ctypes.Structure):
    _fields_ = (("type", wintypes.DWORD), ("u", _InputUnion))


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = (
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    )


class MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = (
        ("pt", wintypes.POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    )


_user32: Any = ctypes.WinDLL("user32", use_last_error=True)
_kernel32: Any = ctypes.WinDLL("kernel32", use_last_error=True)
_HOOKPROC: Any = ctypes.WINFUNCTYPE(_LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)


def _declare() -> None:
    signatures: list[tuple[Any, str, Any, list[Any]]] = [
        (_user32, "SendInput", wintypes.UINT, [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]),
        (_user32, "GetCursorPos", wintypes.BOOL, [ctypes.POINTER(wintypes.POINT)]),
        (_user32, "GetSystemMetrics", ctypes.c_int, [ctypes.c_int]),
        (_user32, "GetAsyncKeyState", wintypes.SHORT, [ctypes.c_int]),
        (
            _user32,
            "SetWindowsHookExW",
            wintypes.HHOOK,
            [ctypes.c_int, _HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD],
        ),
        (_user32, "UnhookWindowsHookEx", wintypes.BOOL, [wintypes.HHOOK]),
        (
            _user32,
            "CallNextHookEx",
            _LRESULT,
            [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM],
        ),
        (
            _user32,
            "GetMessageW",
            wintypes.BOOL,
            [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT],
        ),
        (
            _user32,
            "PeekMessageW",
            wintypes.BOOL,
            [
                ctypes.POINTER(wintypes.MSG),
                wintypes.HWND,
                wintypes.UINT,
                wintypes.UINT,
                wintypes.UINT,
            ],
        ),
        (
            _user32,
            "PostThreadMessageW",
            wintypes.BOOL,
            [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM],
        ),
        (_user32, "GetForegroundWindow", wintypes.HWND, []),
        (
            _user32,
            "GetWindowThreadProcessId",
            wintypes.DWORD,
            [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)],
        ),
        (
            _user32,
            "AttachThreadInput",
            wintypes.BOOL,
            [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL],
        ),
        (_user32, "SetForegroundWindow", wintypes.BOOL, [wintypes.HWND]),
        (_user32, "BringWindowToTop", wintypes.BOOL, [wintypes.HWND]),
        (_kernel32, "GetCurrentThreadId", wintypes.DWORD, []),
        (_kernel32, "GetModuleHandleW", wintypes.HMODULE, [wintypes.LPCWSTR]),
        (_kernel32, "GetTickCount", wintypes.DWORD, []),
        (_user32, "MapVirtualKeyW", wintypes.UINT, [wintypes.UINT, wintypes.UINT]),
        (
            _kernel32,
            "CreateMutexW",
            wintypes.HANDLE,
            [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR],
        ),
        (_kernel32, "CloseHandle", wintypes.BOOL, [wintypes.HANDLE]),
    ]
    for dll, name, restype, argtypes in signatures:
        function = getattr(dll, name)
        function.restype = restype
        function.argtypes = argtypes


_declare()


# --- building events (pure, tested without sending) -----------------------------------------


def virtual_desktop() -> Rect:
    """The virtual desktop in physical pixels (the process is Per-Monitor DPI Aware V2)."""
    left = int(_user32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
    top = int(_user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
    width = int(_user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
    height = int(_user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
    return Rect(left, top, left + width, top + height)


def normalize(point: ScreenPoint, desktop: Rect) -> tuple[int, int]:
    """Absolute `SendInput` coordinates (0-65535 over the virtual desktop) of a screen pixel.

    Windows maps a normalized value n to pixel floor(n * size / 65536) from the desktop's
    top-left; the smallest n that maps to the wanted pixel is ceil(offset * 65536 / size).
    """
    if not (desktop.left <= point.x < desktop.right and desktop.top <= point.y < desktop.bottom):
        raise ValueError(f"{point!r} is outside the virtual desktop {desktop!r}")

    def axis(offset: int, size: int) -> int:
        return min(65535, -(-offset * 65536 // size))

    return axis(point.x - desktop.left, desktop.width), axis(point.y - desktop.top, desktop.height)


def build_inputs(events: tuple[RawInput, ...], desktop: Rect) -> ctypes.Array[INPUT]:
    """The `INPUT` array for `events`, every one tagged with `INPUT_TAG`."""
    array = (INPUT * len(events))()
    for slot, event in zip(array, events, strict=True):
        match event:
            case RawMove(to=to):
                dx, dy = normalize(to, desktop)
                flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
                _mouse(slot, flags, dx=dx, dy=dy)
            case RawButton(button=button, down=down):
                _mouse(slot, BUTTON_FLAGS[button][0 if down else 1])
            case RawWheel(clicks=clicks, horizontal=horizontal):
                flags = MOUSEEVENTF_HWHEEL if horizontal else MOUSEEVENTF_WHEEL
                # mouseData is a DWORD holding a signed value.
                _mouse(slot, flags, data=(clicks * WHEEL_DELTA) & 0xFFFF_FFFF)
            case RawKey(scan_code=scan_code, extended=extended, down=down):
                slot.type = INPUT_KEYBOARD
                key = slot.u.ki
                key.wVk = 0
                key.wScan = scan_code
                key.dwFlags = (
                    KEYEVENTF_SCANCODE
                    | (KEYEVENTF_EXTENDEDKEY if extended else 0)
                    | (0 if down else KEYEVENTF_KEYUP)
                )
                key.dwExtraInfo = INPUT_TAG
    return array


def _mouse(slot: INPUT, flags: int, *, dx: int = 0, dy: int = 0, data: int = 0) -> None:
    slot.type = INPUT_MOUSE
    mouse = slot.u.mi
    mouse.dx, mouse.dy, mouse.mouseData, mouse.dwFlags = dx, dy, data, flags
    mouse.dwExtraInfo = INPUT_TAG


class Win32InputSystem:
    """The real `InputSystem`. Constructing it makes the process Per-Monitor DPI Aware V2."""

    def __init__(self) -> None:
        ensure_per_monitor_dpi_awareness()

    def send(self, events: tuple[RawInput, ...]) -> None:
        array = build_inputs(events, virtual_desktop())
        sent = int(_user32.SendInput(len(array), array, ctypes.sizeof(INPUT)))
        if sent != len(array):
            error = ctypes.WinError(ctypes.get_last_error())
            raise InputSendError(sent, len(array), f"({error})")

    def cursor_position(self) -> ScreenPoint:
        point = wintypes.POINT()
        if not _user32.GetCursorPos(ctypes.byref(point)):
            raise ctypes.WinError(ctypes.get_last_error())
        return ScreenPoint(x=point.x, y=point.y)

    def pressed(self) -> tuple[RawKey | RawButton, ...]:
        """Keys and buttons `GetAsyncKeyState` reports down, keys as scan codes."""
        down: list[RawKey | RawButton] = [
            RawButton(button, True)
            for vk, button in _VK_BUTTONS.items()
            if _user32.GetAsyncKeyState(vk) & 0x8000
        ]
        seen: set[tuple[int, bool]] = set()
        for vk in range(0x07, 0xFF):
            if vk in _VK_SKIPPED or not _user32.GetAsyncKeyState(vk) & 0x8000:
                continue
            code = int(_user32.MapVirtualKeyW(vk, _MAPVK_VK_TO_VSC_EX))
            scan, prefix = code & 0xFF, code >> 8
            if scan == 0 or prefix not in (0, 0xE0) or (scan, prefix == 0xE0) in seen:
                continue  # no scan code, or Pause's E1 sequence
            seen.add((scan, prefix == 0xE0))
            down.append(RawKey(scan, prefix == 0xE0, True))
        return tuple(down)


class Win32InputOwnership:
    """The real `InputOwnership`: the named mutex `INPUT_MUTEX` and a marker file.

    The mutex is created without taking it (no thread owns it, so any thread may close it); a
    second process creating it gets `ERROR_ALREADY_EXISTS`. Windows closes the handle when the
    process dies however it dies, so the name is free again. The marker, written once the mutex
    is ours and deleted on `release`, names the owner for the refusal message, and a marker left
    behind while the mutex is free means the owner did not release cleanly.
    """

    def __init__(self, marker: Path, program: str, *, name: str = INPUT_MUTEX) -> None:
        self._marker = marker
        self._me = InputOwner(os.getpid(), program)
        self._name = name
        self._handle: int | None = None
        self._lock = threading.Lock()

    def acquire(self) -> InputOwner | None:
        with self._lock:
            if self._handle is not None:
                return None
            handle = _kernel32.CreateMutexW(None, False, self._name)
            error = ctypes.get_last_error()
            if not handle:
                raise ctypes.WinError(error)
            if error == _ERROR_ALREADY_EXISTS:
                _kernel32.CloseHandle(handle)
                raise InputOwnedError(read_owner(self._marker))
            try:
                crashed = read_owner(self._marker) if self._marker.exists() else None
                self._marker.parent.mkdir(parents=True, exist_ok=True)
                self._marker.write_text(
                    json.dumps({"pid": self._me.pid, "program": self._me.program}),
                    encoding="utf-8",
                )
            except OSError:
                _kernel32.CloseHandle(handle)
                raise
            self._handle = int(handle)
            return crashed

    def release(self, *, clean: bool = True) -> None:
        with self._lock:
            if self._handle is None:
                return
            if clean:
                with contextlib.suppress(OSError):
                    self._marker.unlink(missing_ok=True)
            _kernel32.CloseHandle(self._handle)
            self._handle = None


def read_owner(marker: Path) -> InputOwner | None:
    """The owner a marker file names; an unreadable marker names an unknown owner."""
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        return InputOwner(int(data["pid"]), str(data["program"]))
    except FileNotFoundError:
        return None
    except OSError, ValueError, KeyError, TypeError:
        return InputOwner(0, "unknown: unreadable marker")


def program_name() -> str:
    """This program, for the owner marker: the package of `python -m <package>`, else the script."""
    path = Path(sys.argv[0]) if sys.argv and sys.argv[0] else Path("python")
    return path.parent.name if path.name == "__main__.py" else path.name


def default_owner_marker() -> Path:
    """`AGL_DATA_ROOT/input-owner.json`, next to the audit directory (ADR 0008)."""
    return default_audit_dir().parent / "input-owner.json"


class Win32WindowFocus:
    """The real `WindowFocus` (Issue #39): `SetForegroundWindow`, and once with `AttachThreadInput`.

    Attaching this thread's input state to the foreground window's thread makes Windows treat the
    call as coming from the foreground, so the foreground lock lets it through. This is what
    AutoHotkey's `WinActivate` and pywinauto's `set_focus` do. It is a way around a focus rule,
    not around anti-cheat detection (ADR 0001 decision 6), and it runs only for a lease holder,
    which the user's own input takes away (ADR 0004 decision 5).
    """

    def set_foreground(self, hwnd: int) -> bool:
        return bool(_user32.SetForegroundWindow(hwnd))

    def attach_and_set_foreground(self, hwnd: int) -> bool:
        ours = int(_kernel32.GetCurrentThreadId())
        foreground = _user32.GetForegroundWindow()
        theirs = 0 if not foreground else int(_user32.GetWindowThreadProcessId(foreground, None))
        attached = theirs not in (0, ours) and bool(_user32.AttachThreadInput(ours, theirs, True))
        try:
            done = bool(_user32.SetForegroundWindow(hwnd))
            _user32.BringWindowToTop(hwnd)
            return done
        finally:
            if attached:
                _user32.AttachThreadInput(ours, theirs, False)


# --- monitoring -----------------------------------------------------------------------------


def is_own(extra_info: int) -> bool:
    return extra_info == INPUT_TAG


def keyboard_injected(flags: int) -> bool:
    return bool(flags & (LLKHF_INJECTED | LLKHF_LOWER_IL_INJECTED))


def mouse_injected(flags: int) -> bool:
    return bool(flags & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED))


def key_event(message: int, scan_code: int, flags: int) -> RawKey | None:
    """The key a keyboard hook event is about, named as we send it."""
    if scan_code == 0:
        return None  # sent as a virtual key or a character: no key we could have pressed
    # The hook flags the right Shift as extended, but it has no E0 prefix.
    extended = bool(flags & LLKHF_EXTENDED) and scan_code != _RSHIFT_SCAN
    return RawKey(scan_code, extended, message in (WM_KEYDOWN, WM_SYSKEYDOWN))


def is_hotkey(message: int, vk: int, hotkey: HotKey, ctrl_down: bool, alt_down: bool) -> bool:
    """Whether a keyboard hook event is the stop key going down (modifiers as configured)."""
    if message not in (WM_KEYDOWN, WM_SYSKEYDOWN) or vk != hotkey.vk:
        return False
    return (ctrl_down or not hotkey.ctrl) and (alt_down or not hotkey.alt)


class Win32InputMonitor:
    """Low-level keyboard and mouse hooks on a dedicated thread with a message loop."""

    def __init__(self, hotkey: HotKey) -> None:
        self._hotkey = hotkey
        self._listener: InputListener | None = None
        self._thread: threading.Thread | None = None
        self._thread_id = 0
        self._ready = threading.Event()
        self._error: str | None = None
        self._running = False
        self._failed = False
        self._hooks: list[int] = []
        # Keep the callbacks referenced for as long as the hooks exist.
        self.max_lag_ms = 0
        """Longest delay between an event and our callback seeing it (diagnosis, see below)."""
        self.slow_callbacks = 0
        """Callbacks that ran more than 100 ms after their event."""
        self.key_log: list[tuple[int, int, int, bool]] | None = None
        """Set to a list to record (message, vk, flags, own) of every key event (diagnosis)."""
        self._keyboard_proc: Any = _HOOKPROC(self._on_keyboard)
        self._mouse_proc: Any = _HOOKPROC(self._on_mouse)

    @property
    def alive(self) -> bool:
        thread = self._thread
        return self._running and not self._failed and thread is not None and thread.is_alive()

    def start(self, listener: InputListener) -> None:
        if self._thread is not None:
            raise RuntimeError("the input monitor was already started")
        self._listener = listener
        self._thread = threading.Thread(target=self._run, name="agl-input-hooks", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=2) or self._error is not None:
            self.stop()
            raise RuntimeError(f"could not install the input hooks: {self._error or 'timeout'}")

    def stop(self) -> None:
        thread = self._thread
        if thread is None or not thread.is_alive():
            return
        _user32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)
        thread.join(timeout=2)

    def _run(self) -> None:
        self._thread_id = int(_kernel32.GetCurrentThreadId())
        message = wintypes.MSG()
        # Create this thread's message queue before anyone posts WM_QUIT to it.
        _user32.PeekMessageW(ctypes.byref(message), None, 0, 0, _PM_NOREMOVE)
        module = _kernel32.GetModuleHandleW(None)
        try:
            for kind, proc in (
                (_WH_KEYBOARD_LL, self._keyboard_proc),
                (_WH_MOUSE_LL, self._mouse_proc),
            ):
                hook = _user32.SetWindowsHookExW(kind, proc, module, 0)
                if not hook:
                    self._error = str(ctypes.WinError(ctypes.get_last_error()))
                    return
                self._hooks.append(hook)
            self._running = True
            self._ready.set()
            while _user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                pass
        finally:
            self._running = False
            for hook in self._hooks:
                _user32.UnhookWindowsHookEx(hook)
            self._hooks.clear()
            self._ready.set()

    def _on_keyboard(self, code: int, wparam: int, lparam: int) -> int:
        if code >= 0:
            try:
                event = KBDLLHOOKSTRUCT.from_address(lparam)
                self._lag(int(event.time))
                if self.key_log is not None:
                    own = is_own(int(event.dwExtraInfo))
                    self.key_log.append((int(wparam), int(event.vkCode), int(event.flags), own))
                self._keyboard(
                    int(wparam),
                    int(event.vkCode),
                    int(event.flags),
                    int(event.dwExtraInfo),
                    int(event.scanCode),
                )
            except Exception:  # never let an error escape into Windows; fail closed instead
                self._failed = True
        return int(_user32.CallNextHookEx(None, code, wparam, lparam))

    def _on_mouse(self, code: int, wparam: int, lparam: int) -> int:
        if code >= 0:
            try:
                event = MSLLHOOKSTRUCT.from_address(lparam)
                self._lag(int(event.time))
                self._mouse(int(event.flags), int(event.dwExtraInfo), int(wparam))
            except Exception:
                self._failed = True
        return int(_user32.CallNextHookEx(None, code, wparam, lparam))

    def _lag(self, event_ms: int) -> None:
        # Windows drops a hook whose callbacks are too slow (LowLevelHooksTimeout), silently.
        # Python callbacks need the GIL, so measure how late they run.
        lag = (int(_kernel32.GetTickCount()) - event_ms) & 0xFFFF_FFFF
        if lag < 0x8000_0000:  # ignore events stamped "after" now (clock wrap)
            self.max_lag_ms = max(self.max_lag_ms, lag)
            if lag > 100:
                self.slow_callbacks += 1

    def _keyboard(
        self, message: int, vk: int, flags: int, extra_info: int, scan_code: int = 0
    ) -> None:
        listener = self._listener
        if listener is None:
            return
        if is_own(extra_info):
            listener.own_input()
            return
        injected = keyboard_injected(flags)
        ctrl = bool(_user32.GetAsyncKeyState(VK_CONTROL) & 0x8000)
        alt = bool(_user32.GetAsyncKeyState(VK_MENU) & 0x8000)
        if is_hotkey(message, vk, self._hotkey, ctrl, alt):
            listener.hotkey(injected)
        else:
            listener.human_input(True, injected, key_event(message, scan_code, flags))

    def _mouse(self, flags: int, extra_info: int, message: int = 0) -> None:
        listener = self._listener
        if listener is None:
            return
        if is_own(extra_info):
            listener.own_input()
        else:
            listener.human_input(False, mouse_injected(flags), _BUTTON_MESSAGES.get(message))


def open_input_controller(
    frames: FrameLookup,
    *,
    config: SafetyConfig | None = None,
    audit: AuditSink | None = None,
    monitor: Win32InputMonitor | None = None,
    exe_name: str = ALBION_EXE,
    owner_marker: Path | None = None,
) -> InputController:
    """The real controller: Win32 input and hooks, audit under `AGL_DATA_ROOT`. Call `start()`,
    which raises `InputOwnedError` while another process's controller runs (ADR 0013)."""
    # Imported here so that the window module's Win32 binding stays lazy, as in agl_io.window.
    from agl_io.window import default_system

    config = config or SafetyConfig()
    windows = default_system()  # first: Per-Monitor DPI Aware V2 before anything else
    return InputController(
        system=Win32InputSystem(),
        windows=windows,
        frames=frames,
        monitor=monitor or Win32InputMonitor(config.hotkey),
        audit=audit or AuditLog(default_audit_dir()),
        config=config,
        exe_name=exe_name,
        focus=Win32WindowFocus(),
        ownership=Win32InputOwnership(owner_marker or default_owner_marker(), program_name()),
    )
