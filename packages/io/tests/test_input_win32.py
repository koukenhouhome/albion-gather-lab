"""The Win32 layer without sending anything: event structures, coordinates, hook classification.

No test here calls `SendInput` or installs a hook (ADR 0004: no real input before criterion 7).
"""

import ctypes
import sys

import pytest

if sys.platform != "win32":  # pragma: no cover
    pytest.skip("Windows only", allow_module_level=True)

from agl_contracts import MouseButton, ScreenPoint
from agl_io.input import CTRL_ALT_END, PAUSE, RawButton, RawKey, RawMove, RawWheel
from agl_io.input.win32 import (
    INPUT,
    INPUT_KEYBOARD,
    INPUT_MOUSE,
    INPUT_TAG,
    KEYEVENTF_EXTENDEDKEY,
    KEYEVENTF_KEYUP,
    KEYEVENTF_SCANCODE,
    LLKHF_INJECTED,
    LLMHF_INJECTED,
    MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_MOVE,
    MOUSEEVENTF_VIRTUALDESK,
    MOUSEEVENTF_WHEEL,
    WM_KEYDOWN,
    Win32InputMonitor,
    build_inputs,
    is_hotkey,
    normalize,
)
from agl_io.window import Rect

# kou-01: 4K primary at the origin, the 1080p Dell to its left and lower (ADR 0010).
DESKTOP = Rect(-1920, 0, 3840, 2160)


def test_input_struct_has_the_win32_size() -> None:
    assert ctypes.sizeof(INPUT) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)


@pytest.mark.parametrize("offset", [0, 1, 10, 1919, 1920, 2879, 5759])
def test_normalized_x_maps_back_to_the_same_pixel(offset: int) -> None:
    n, _ = normalize(ScreenPoint(x=DESKTOP.left + offset, y=0), DESKTOP)

    assert 0 <= n <= 65535
    assert n * DESKTOP.width // 65536 == offset


def test_negative_screen_coordinates_normalize_from_the_desktop_left() -> None:
    assert normalize(ScreenPoint(x=-1920, y=696), DESKTOP) == (0, 696 * 65536 // 2160 + 1)


def test_points_off_the_desktop_are_refused() -> None:
    with pytest.raises(ValueError, match="outside the virtual desktop"):
        normalize(ScreenPoint(x=3840, y=0), DESKTOP)


def test_every_event_is_tagged_and_keys_are_scan_codes() -> None:
    array = build_inputs(
        (
            RawMove(ScreenPoint(x=-1910, y=716)),
            RawButton(MouseButton.RIGHT, True),
            RawWheel(-2),
            RawKey(0x48, True, False),
        ),
        DESKTOP,
    )

    move, button, wheel, key = array
    assert all(item.u.mi.dwExtraInfo == INPUT_TAG for item in (move, button, wheel))
    assert move.type == INPUT_MOUSE
    assert move.u.mi.dwFlags == MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    assert (move.u.mi.dx, move.u.mi.dy) == normalize(ScreenPoint(x=-1910, y=716), DESKTOP)
    assert button.u.mi.dwFlags == 0x0008  # MOUSEEVENTF_RIGHTDOWN
    assert wheel.u.mi.dwFlags == MOUSEEVENTF_WHEEL
    assert ctypes.c_int32(wheel.u.mi.mouseData).value == -240
    assert key.type == INPUT_KEYBOARD
    assert (key.u.ki.wVk, key.u.ki.wScan) == (0, 0x48)
    assert key.u.ki.dwFlags == KEYEVENTF_SCANCODE | KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP
    assert key.u.ki.dwExtraInfo == INPUT_TAG


def test_hotkey_matching() -> None:
    assert is_hotkey(WM_KEYDOWN, PAUSE.vk, PAUSE, ctrl_down=False, alt_down=False)
    assert not is_hotkey(0x0101, PAUSE.vk, PAUSE, ctrl_down=False, alt_down=False)  # key up
    assert not is_hotkey(WM_KEYDOWN, 0x41, PAUSE, ctrl_down=False, alt_down=False)
    assert is_hotkey(WM_KEYDOWN, CTRL_ALT_END.vk, CTRL_ALT_END, ctrl_down=True, alt_down=True)
    assert not is_hotkey(WM_KEYDOWN, CTRL_ALT_END.vk, CTRL_ALT_END, ctrl_down=True, alt_down=False)


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []
        self.events: list[RawKey | RawButton | None] = []

    def human_input(
        self, keyboard: bool, injected: bool, event: RawKey | RawButton | None = None
    ) -> None:
        self.calls.append(("keyboard" if keyboard else "mouse", injected))
        self.events.append(event)

    def hotkey(self, injected: bool) -> None:
        self.calls.append(("hotkey", injected))

    def own_input(self) -> None:
        self.calls.append(("own", False))


def test_monitor_classifies_events_by_tag_and_injected_flag() -> None:
    monitor = Win32InputMonitor(PAUSE)
    recorder = Recorder()
    monitor._listener = recorder  # pyright: ignore[reportPrivateUsage] - no hooks installed

    monitor._mouse(LLMHF_INJECTED, INPUT_TAG)  # pyright: ignore[reportPrivateUsage]
    monitor._mouse(0, 0)  # pyright: ignore[reportPrivateUsage]
    monitor._mouse(LLMHF_INJECTED, 0)  # pyright: ignore[reportPrivateUsage]
    monitor._keyboard(WM_KEYDOWN, 0x41, LLKHF_INJECTED, 0)  # pyright: ignore[reportPrivateUsage]
    monitor._keyboard(WM_KEYDOWN, PAUSE.vk, 0, 0)  # pyright: ignore[reportPrivateUsage]
    monitor._keyboard(WM_KEYDOWN, PAUSE.vk, LLKHF_INJECTED, 0)  # pyright: ignore[reportPrivateUsage]

    assert recorder.calls == [
        ("own", False),
        ("mouse", False),
        ("mouse", True),  # another program's injected input still counts (decision 6)
        ("keyboard", True),
        ("hotkey", False),
        ("hotkey", True),
    ]
    assert not monitor.alive


def test_monitor_names_the_key_or_button_of_human_input() -> None:
    """Issue #165: the controller compares it with the keys whose release is pending."""
    monitor = Win32InputMonitor(PAUSE)
    recorder = Recorder()
    monitor._listener = recorder  # pyright: ignore[reportPrivateUsage] - no hooks installed

    monitor._keyboard(WM_KEYDOWN, 0x57, 0, 0, 0x11)  # pyright: ignore[reportPrivateUsage]
    monitor._keyboard(0x0101, 0x26, 0x81, 0, 0x48)  # pyright: ignore[reportPrivateUsage]
    monitor._keyboard(WM_KEYDOWN, 0xA1, 0x01, 0, 0x36)  # pyright: ignore[reportPrivateUsage]
    monitor._mouse(0, 0, 0x0201)  # pyright: ignore[reportPrivateUsage]
    monitor._mouse(0, 0, 0x0205)  # pyright: ignore[reportPrivateUsage]
    monitor._mouse(0, 0, 0x0200)  # pyright: ignore[reportPrivateUsage]

    assert recorder.events == [
        RawKey(0x11, False, True),
        RawKey(0x48, True, False),  # Up arrow, released
        RawKey(0x36, False, True),  # right Shift: the hook flags it as extended, it is not
        RawButton(MouseButton.LEFT, True),
        RawButton(MouseButton.RIGHT, False),
        None,  # a move
    ]
