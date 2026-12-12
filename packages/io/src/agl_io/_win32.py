"""Thin ctypes bindings to the Win32 calls the window probe and the capture backends need.

Only this module touches ctypes. Everything above it goes through the `WindowSystem` protocol
(`agl_io.window`), so the logic can be tested with a fake system on any machine.
"""

import ctypes
import os
import sys
from ctypes import wintypes
from typing import Any, Final

from agl_io.window import Monitor, Rect

if sys.platform != "win32":  # pragma: no cover - the project targets Windows only (ADR 0009)
    raise ImportError("agl_io._win32 needs Windows")

_user32: Any = ctypes.WinDLL("user32", use_last_error=True)
_kernel32: Any = ctypes.WinDLL("kernel32", use_last_error=True)
_dwmapi: Any = ctypes.WinDLL("dwmapi")

_WNDENUMPROC: Any = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: Final = -4
_PROCESS_QUERY_LIMITED_INFORMATION: Final = 0x1000
_DWMWA_EXTENDED_FRAME_BOUNDS: Final = 9
_GW_OWNER: Final = 4
_MONITOR_DEFAULTTONULL: Final = 0
_MONITORINFOF_PRIMARY: Final = 1
_TH32CS_SNAPPROCESS: Final = 0x2
_INVALID_HANDLE_VALUE: Final = ctypes.c_void_p(-1).value


class _MonitorInfoEx(ctypes.Structure):
    _fields_ = (
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    )


class _ProcessEntry32W(ctypes.Structure):
    _fields_ = (
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    )


def _declare() -> None:
    hwnd, bool_, dword, handle = wintypes.HWND, wintypes.BOOL, wintypes.DWORD, wintypes.HANDLE
    signatures: list[tuple[Any, str, Any, list[Any]]] = [
        (_user32, "EnumWindows", bool_, [_WNDENUMPROC, wintypes.LPARAM]),
        (_user32, "GetWindowThreadProcessId", dword, [hwnd, ctypes.POINTER(dword)]),
        (_user32, "IsWindow", bool_, [hwnd]),
        (_user32, "IsWindowVisible", bool_, [hwnd]),
        (_user32, "IsIconic", bool_, [hwnd]),
        (_user32, "GetWindow", hwnd, [hwnd, wintypes.UINT]),
        (_user32, "GetForegroundWindow", hwnd, []),
        (_user32, "GetClientRect", bool_, [hwnd, ctypes.POINTER(wintypes.RECT)]),
        (_user32, "ClientToScreen", bool_, [hwnd, ctypes.POINTER(wintypes.POINT)]),
        (_user32, "GetWindowRect", bool_, [hwnd, ctypes.POINTER(wintypes.RECT)]),
        (_user32, "GetWindowTextLengthW", ctypes.c_int, [hwnd]),
        (_user32, "GetWindowTextW", ctypes.c_int, [hwnd, wintypes.LPWSTR, ctypes.c_int]),
        (_user32, "GetDpiForWindow", wintypes.UINT, [hwnd]),
        (_user32, "MonitorFromWindow", wintypes.HMONITOR, [hwnd, dword]),
        (_user32, "GetMonitorInfoW", bool_, [wintypes.HMONITOR, ctypes.POINTER(_MonitorInfoEx)]),
        (_user32, "SetProcessDpiAwarenessContext", bool_, [ctypes.c_void_p]),
        (_user32, "GetThreadDpiAwarenessContext", ctypes.c_void_p, []),
        (_user32, "GetAwarenessFromDpiAwarenessContext", ctypes.c_int, [ctypes.c_void_p]),
        (_user32, "AreDpiAwarenessContextsEqual", bool_, [ctypes.c_void_p, ctypes.c_void_p]),
        (_kernel32, "OpenProcess", handle, [dword, bool_, dword]),
        (_kernel32, "CloseHandle", bool_, [handle]),
        (
            _kernel32,
            "QueryFullProcessImageNameW",
            bool_,
            [handle, dword, wintypes.LPWSTR, ctypes.POINTER(dword)],
        ),
        (_kernel32, "CreateToolhelp32Snapshot", handle, [dword, dword]),
        (_kernel32, "Process32FirstW", bool_, [handle, ctypes.POINTER(_ProcessEntry32W)]),
        (_kernel32, "Process32NextW", bool_, [handle, ctypes.POINTER(_ProcessEntry32W)]),
        (_dwmapi, "DwmGetWindowAttribute", ctypes.c_long, [hwnd, dword, ctypes.c_void_p, dword]),
    ]
    for dll, name, restype, argtypes in signatures:
        function = getattr(dll, name)
        function.restype = restype
        function.argtypes = argtypes


_declare()


def ensure_per_monitor_dpi_awareness() -> None:
    """Make the process Per-Monitor DPI Aware V2 (ADR 0004), so Win32 reports physical pixels.

    Call it before anything creates a window or imports a capture library: the awareness can be
    set only once per process, and dxcam would otherwise set the older V1 mode on its own.
    Raise if the process already runs in another mode, V1 included: ADR 0004 requires V2.
    """
    if _user32.SetProcessDpiAwarenessContext(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2):
        return
    # Already set, by us earlier, by the manifest or by a library; accept only V2.
    current = _user32.GetThreadDpiAwarenessContext()
    if not _user32.AreDpiAwarenessContextsEqual(
        current, _DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
    ):
        awareness = _user32.GetAwarenessFromDpiAwarenessContext(current)
        raise RuntimeError(
            f"process DPI awareness is {awareness}, not Per-Monitor V2 (ADR 0004); "
            "create the window system before importing capture libraries"
        )


def _rect(raw: wintypes.RECT) -> Rect:
    return Rect(left=raw.left, top=raw.top, right=raw.right, bottom=raw.bottom)


class Win32WindowSystem:
    """The real `WindowSystem`, backed by user32, kernel32 and dwmapi."""

    def __init__(self) -> None:
        ensure_per_monitor_dpi_awareness()

    def process_ids(self, exe_name: str) -> list[int]:
        snapshot = _kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
        if snapshot in (None, _INVALID_HANDLE_VALUE):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            entry = _ProcessEntry32W()
            entry.dwSize = ctypes.sizeof(_ProcessEntry32W)
            found: list[int] = []
            ok = _kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
            while ok:
                if str(entry.szExeFile).casefold() == exe_name.casefold():
                    found.append(int(entry.th32ProcessID))
                ok = _kernel32.Process32NextW(snapshot, ctypes.byref(entry))
            return found
        finally:
            _kernel32.CloseHandle(snapshot)

    def top_level_windows(self) -> list[int]:
        handles: list[int] = []

        def collect(hwnd: int | None, _lparam: int) -> bool:
            if hwnd:
                handles.append(hwnd)
            return True

        _user32.EnumWindows(_WNDENUMPROC(collect), 0)
        return handles

    def window_pid(self, hwnd: int) -> int:
        pid = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)

    def process_image_name(self, pid: int) -> str | None:
        process = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not process:
            return None
        try:
            size = wintypes.DWORD(1024)
            buffer = ctypes.create_unicode_buffer(size.value)
            if not _kernel32.QueryFullProcessImageNameW(process, 0, buffer, ctypes.byref(size)):
                return None
            return os.path.basename(buffer.value)
        finally:
            _kernel32.CloseHandle(process)

    def exists(self, hwnd: int) -> bool:
        return bool(_user32.IsWindow(hwnd))

    def is_visible(self, hwnd: int) -> bool:
        return bool(_user32.IsWindowVisible(hwnd))

    def is_minimized(self, hwnd: int) -> bool:
        return bool(_user32.IsIconic(hwnd))

    def has_owner(self, hwnd: int) -> bool:
        return bool(_user32.GetWindow(hwnd, _GW_OWNER))

    def title(self, hwnd: int) -> str:
        length = int(_user32.GetWindowTextLengthW(hwnd))
        buffer = ctypes.create_unicode_buffer(length + 1)
        _user32.GetWindowTextW(hwnd, buffer, length + 1)
        return buffer.value

    def foreground_window(self) -> int | None:
        hwnd: int | None = _user32.GetForegroundWindow()
        return hwnd or None

    def client_rect_on_screen(self, hwnd: int) -> Rect | None:
        client = wintypes.RECT()
        origin = wintypes.POINT(0, 0)
        if not _user32.GetClientRect(hwnd, ctypes.byref(client)):
            return None
        if not _user32.ClientToScreen(hwnd, ctypes.byref(origin)):
            return None
        return Rect(
            left=origin.x,
            top=origin.y,
            right=origin.x + client.right - client.left,
            bottom=origin.y + client.bottom - client.top,
        )

    def window_rect(self, hwnd: int) -> Rect | None:
        rect = wintypes.RECT()
        return _rect(rect) if _user32.GetWindowRect(hwnd, ctypes.byref(rect)) else None

    def frame_bounds(self, hwnd: int) -> Rect | None:
        rect = wintypes.RECT()
        result = _dwmapi.DwmGetWindowAttribute(
            hwnd, _DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect)
        )
        return _rect(rect) if result == 0 else None

    def dpi(self, hwnd: int) -> int | None:
        return int(_user32.GetDpiForWindow(hwnd)) or None

    def monitor(self, hwnd: int) -> Monitor | None:
        handle = _user32.MonitorFromWindow(hwnd, _MONITOR_DEFAULTTONULL)
        if not handle:
            return None
        info = _MonitorInfoEx()
        info.cbSize = ctypes.sizeof(_MonitorInfoEx)
        if not _user32.GetMonitorInfoW(handle, ctypes.byref(info)):
            return None
        return Monitor(
            rect=_rect(info.rcMonitor),
            primary=bool(info.dwFlags & _MONITORINFOF_PRIMARY),
            device_name=str(info.szDevice),
        )
