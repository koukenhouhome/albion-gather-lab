"""The picture of the mouse pointer as Windows shows it now (Issue #201). Read only.

A game changes its pointer with what lies under it, and the pointer is on the screen for anyone to
see, but the capture leaves it out (ADR 0010) so that it covers nothing. `read_pointer` asks Windows
for it instead (`GetCursorInfo`). It reads nothing of the game's memory and sends nothing (ADR 0001,
decision 1). What the pictures mean is for the caller to say.

The picture is the one of a screen at 100%, whatever the main screen's scale is: Windows hands a
process that is DPI aware, as the workbench is (ADR 0004), larger pointers on a larger scale. So
the calling thread is made unaware for the reading and put back after it.
"""

import ctypes
import sys
from collections.abc import Generator
from contextlib import contextmanager
from ctypes import wintypes
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

if sys.platform != "win32":  # pragma: no cover - the project targets Windows only (ADR 0009)
    raise ImportError("agl_io.pointer needs Windows")

POINTER_PX: Final = 64
"""The picture is this wide and high, the pointer in its top left corner on black."""
_CURSOR_SHOWING: Final = 1
_DI_NORMAL: Final = 3
_DIB_RGB_COLORS: Final = 0
_DPI_AWARENESS_CONTEXT_UNAWARE: Final = -1

type PointerPicture = NDArray[np.uint8]
"""`POINTER_PX` by `POINTER_PX` by 3, BGR."""


class _CURSORINFO(ctypes.Structure):
    _fields_ = (
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hCursor", wintypes.HANDLE),
        ("ptScreenPos", wintypes.POINT),
    )


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = (
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    )


_user32: Any = ctypes.WinDLL("user32", use_last_error=True)
_gdi32: Any = ctypes.WinDLL("gdi32", use_last_error=True)


def _declare() -> None:
    signatures: list[tuple[Any, str, Any, list[Any]]] = [
        (_user32, "SetThreadDpiAwarenessContext", ctypes.c_void_p, [ctypes.c_void_p]),
        (_user32, "GetCursorInfo", wintypes.BOOL, [ctypes.POINTER(_CURSORINFO)]),
        (
            _user32,
            "DrawIconEx",
            wintypes.BOOL,
            [
                wintypes.HDC,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.HANDLE,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
                wintypes.HBRUSH,
                wintypes.UINT,
            ],
        ),
        (_gdi32, "CreateCompatibleDC", wintypes.HDC, [wintypes.HDC]),
        (_gdi32, "DeleteDC", wintypes.BOOL, [wintypes.HDC]),
        (_gdi32, "SelectObject", wintypes.HGDIOBJ, [wintypes.HDC, wintypes.HGDIOBJ]),
        (_gdi32, "DeleteObject", wintypes.BOOL, [wintypes.HGDIOBJ]),
        (_gdi32, "GdiFlush", wintypes.BOOL, []),
        (
            _gdi32,
            "CreateDIBSection",
            wintypes.HBITMAP,
            [
                wintypes.HDC,
                ctypes.POINTER(_BITMAPINFOHEADER),
                wintypes.UINT,
                ctypes.POINTER(ctypes.c_void_p),
                wintypes.HANDLE,
                wintypes.DWORD,
            ],
        ),
    ]
    for library, name, result, arguments in signatures:
        function = getattr(library, name)
        function.restype = result
        function.argtypes = arguments


_declare()


@contextmanager
def _unscaled() -> Generator[None]:
    """Let Windows treat this thread as one that knows nothing of scaled screens."""
    before = _user32.SetThreadDpiAwarenessContext(_DPI_AWARENESS_CONTEXT_UNAWARE)
    try:
        yield
    finally:
        if before:
            _user32.SetThreadDpiAwarenessContext(before)


def read_pointer() -> PointerPicture | None:
    """The pointer's picture; None when there is none on the screen or it cannot be read."""
    info = _CURSORINFO(cbSize=ctypes.sizeof(_CURSORINFO))
    with _unscaled():
        if not _user32.GetCursorInfo(ctypes.byref(info)):
            return None
        if not info.flags & _CURSOR_SHOWING or not info.hCursor:
            return None
        return draw_pointer(info.hCursor)


def draw_pointer(handle: int) -> PointerPicture | None:
    """The picture of the pointer with this handle, on black; None when it cannot be drawn."""
    header = _BITMAPINFOHEADER(
        biSize=ctypes.sizeof(_BITMAPINFOHEADER),
        biWidth=POINTER_PX,
        biHeight=-POINTER_PX,  # the top row first
        biPlanes=1,
        biBitCount=32,
    )
    canvas = _gdi32.CreateCompatibleDC(None)
    if not canvas:
        return None
    bits = ctypes.c_void_p()
    bitmap = _gdi32.CreateDIBSection(
        canvas, ctypes.byref(header), _DIB_RGB_COLORS, ctypes.byref(bits), None, 0
    )
    try:
        if not bitmap or not bits.value:
            return None
        before = _gdi32.SelectObject(canvas, bitmap)
        with _unscaled():
            drawn = _user32.DrawIconEx(canvas, 0, 0, handle, 0, 0, 0, None, _DI_NORMAL)
        _gdi32.GdiFlush()
        raw = ctypes.string_at(bits.value, POINTER_PX * POINTER_PX * 4)
        _gdi32.SelectObject(canvas, before)
    finally:
        if bitmap:
            _gdi32.DeleteObject(bitmap)
        _gdi32.DeleteDC(canvas)
    if not drawn:
        return None
    return np.frombuffer(raw, np.uint8).reshape(POINTER_PX, POINTER_PX, 4)[..., :3].copy()
