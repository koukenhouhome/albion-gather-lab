"""Game window probe (acceptance criterion 1)."""

from agl_contracts import ClientGeometry, ScreenPoint
from agl_io.testing import FakeSystem, FakeWindow
from agl_io.window import ALBION_EXE, Rect, client_geometry, describe_window, probe_game

GAME_PID = 4242
CLIENT = Rect(left=100, top=60, right=100 + 1920, bottom=60 + 1080)


def game_system(**window_overrides: object) -> FakeSystem:
    window = FakeWindow(pid=GAME_PID, client=CLIENT)
    for name, value in window_overrides.items():
        setattr(window, name, value)
    return FakeSystem(
        processes={GAME_PID: ALBION_EXE, 7: "explorer.exe"},
        windows={0x100: FakeWindow(pid=7, client=Rect(0, 0, 3840, 2160)), 0x200: window},
    )


def test_not_running() -> None:
    probe = probe_game(FakeSystem(processes={7: "explorer.exe"}))

    assert (probe.running, probe.window) == (False, None)


def test_running_without_a_window_yet() -> None:
    probe = probe_game(FakeSystem(processes={GAME_PID: ALBION_EXE}))

    assert (probe.running, probe.window) == (True, None)


def test_process_name_is_case_insensitive() -> None:
    system = game_system()
    system.processes[GAME_PID] = ALBION_EXE.upper()

    assert probe_game(system).window is not None


def test_reports_handle_foreground_client_area_and_scale() -> None:
    system = game_system()
    system.foreground = 0x200

    window = probe_game(system).window

    assert window is not None
    assert (window.hwnd, window.pid, window.foreground, window.minimized) == (
        0x200,
        GAME_PID,
        True,
        False,
    )
    assert window.geometry == ClientGeometry(
        origin=ScreenPoint(x=100, y=60), width=1920, height=1080, dpi=192
    )
    assert window.scale == 2.0


def test_background_window_is_not_foreground() -> None:
    system = game_system()
    system.foreground = 0x100

    window = probe_game(system).window

    assert window is not None
    assert window.foreground is False


def test_minimized_window_has_no_client_area() -> None:
    window = probe_game(game_system(minimized=True)).window

    assert window is not None
    assert window.minimized is True
    assert window.geometry is None
    assert window.scale is None


def test_ignores_hidden_and_owned_windows_and_picks_the_largest() -> None:
    system = game_system()
    system.windows[0x300] = FakeWindow(pid=GAME_PID, client=Rect(0, 0, 4000, 3000), visible=False)
    system.windows[0x400] = FakeWindow(pid=GAME_PID, client=Rect(0, 0, 4000, 3000), owned=True)
    system.windows[0x500] = FakeWindow(pid=GAME_PID, client=Rect(0, 0, 640, 360))

    window = probe_game(system).window

    assert window is not None
    assert window.hwnd == 0x200


def test_empty_client_area_has_no_geometry() -> None:
    system = game_system(client=Rect(100, 60, 100, 60))

    assert client_geometry(system, 0x200) is None


def test_unknown_dpi_gives_no_scale() -> None:
    window = probe_game(game_system(dpi=None)).window

    assert window is not None
    assert window.geometry is not None
    assert window.scale is None


def test_describe_window_that_closed() -> None:
    assert describe_window(game_system(), 0x999) is None
