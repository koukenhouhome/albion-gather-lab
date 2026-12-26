"""The picture of the mouse pointer (Issue #201), from Windows' own pointers."""

import ctypes
from typing import Any

import pytest

from agl_io import pointer
from agl_io.pointer import POINTER_PX, draw_pointer, read_pointer

IDC_ARROW, IDC_HAND = 32512, 32649
UNAWARE, PER_MONITOR_AWARE_V2 = -1, -4


def system_pointer(name: int) -> int:
    user32: Any = ctypes.WinDLL("user32")
    user32.LoadCursorW.restype = ctypes.c_void_p
    user32.LoadCursorW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    handle = user32.LoadCursorW(None, name)
    assert handle
    return int(handle)


def test_a_pointer_is_drawn_alike_each_time_and_unlike_another() -> None:
    arrow, again = (draw_pointer(system_pointer(IDC_ARROW)) for _ in range(2))
    hand = draw_pointer(system_pointer(IDC_HAND))
    assert arrow is not None
    assert again is not None
    assert hand is not None
    assert arrow.shape == (POINTER_PX, POINTER_PX, 3)
    assert arrow.any()
    assert (arrow == again).all()
    assert (arrow != hand).any()


def test_the_scale_of_the_screen_does_not_change_the_picture() -> None:
    """The workbench is per-monitor aware (ADR 0004): with the main screen at 200% Windows hands
    such a process every pointer twice as large. On a machine at 100% this passes either way."""
    user32: Any = ctypes.WinDLL("user32")
    switch: Any = user32.SetThreadDpiAwarenessContext
    switch.restype = ctypes.c_void_p
    switch.argtypes = [ctypes.c_void_p]
    current: Any = user32.GetThreadDpiAwarenessContext
    current.restype = ctypes.c_void_p
    same: Any = user32.AreDpiAwarenessContextsEqual
    same.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    arrow = system_pointer(IDC_ARROW)

    before = switch(UNAWARE)
    try:
        unscaled = draw_pointer(arrow)
        switch(PER_MONITOR_AWARE_V2)
        aware = draw_pointer(arrow)
        read_pointer()
        still_aware = same(current(), PER_MONITOR_AWARE_V2)
    finally:
        switch(before)

    assert unscaled is not None
    assert aware is not None
    assert (aware == unscaled).all()
    assert still_aware  # the thread goes back to how it was


def test_what_is_no_pointer_is_not_drawn() -> None:
    assert draw_pointer(1) is None


def test_without_a_pointer_on_the_screen_there_is_no_picture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Hidden:
        @staticmethod
        def GetCursorInfo(_: object) -> int:  # noqa: N802 - the Windows name
            return 1  # flags stay 0: not showing

        @staticmethod
        def SetThreadDpiAwarenessContext(_: object) -> int:  # noqa: N802 - the Windows name
            return 0

    monkeypatch.setattr(pointer, "_user32", Hidden)
    assert read_pointer() is None


def test_it_can_be_read_often_without_running_out_of_handles() -> None:
    gdi: Any = ctypes.WinDLL("user32").GetGuiResources
    process: Any = ctypes.WinDLL("kernel32").GetCurrentProcess
    process.restype = ctypes.c_void_p
    gdi.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    arrow = system_pointer(IDC_ARROW)
    draw_pointer(arrow)
    before = gdi(process(), 0)
    for _ in range(200):
        draw_pointer(arrow)
    assert gdi(process(), 0) <= before + 2
