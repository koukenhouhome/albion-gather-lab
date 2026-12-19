"""The window layer, judged by probing (Issue #44, criterion 3; ADR 0012, decision 8)."""

from agl_agent.state import GAME_TREE, MINIMIZED, NO_WINDOW, VISIBLE, Scene, has_picture
from agl_io.testing import CLIENT, GAME_PID, HWND, FakeSystem, FakeWindow
from agl_io.window import ALBION_EXE, Rect, probe_game


def classify(system: FakeSystem) -> tuple[str, ...]:
    result = GAME_TREE.classify(Scene(probe=probe_game(system), frame=None), None)
    window = [r for r in result.elements if r.state in (NO_WINDOW, MINIMIZED, VISIBLE)]
    assert window
    assert all(r.source.frame is None and r.source.detector == "window_probe" for r in window)
    return result.states


def game(*, minimized: bool = False, client: Rect | None = CLIENT) -> FakeSystem:
    return FakeSystem(
        processes={GAME_PID: ALBION_EXE},
        windows={HWND: FakeWindow(pid=GAME_PID, client=client, minimized=minimized)},
        foreground=HWND,
    )


def test_nothing_running_is_no_window() -> None:
    assert classify(FakeSystem()) == (NO_WINDOW,)


def test_only_the_launcher_is_no_window() -> None:
    launcher = FakeSystem(
        processes={7: "AlbionLauncher.exe"},
        windows={1: FakeWindow(pid=7, client=CLIENT, title="Albion Online Launcher")},
        foreground=1,
    )
    assert classify(launcher) == (NO_WINDOW,)


def test_a_client_still_opening_its_window_is_no_window() -> None:
    assert classify(FakeSystem(processes={GAME_PID: ALBION_EXE})) == (NO_WINDOW,)


def test_a_minimized_client_is_minimized() -> None:
    assert classify(game(minimized=True)) == (MINIMIZED,)


def test_a_shown_client_is_visible_in_front_or_behind() -> None:
    assert classify(game()) == (VISIBLE,)
    behind = game()
    behind.foreground = None
    assert classify(behind) == (VISIBLE,)


def test_a_window_without_a_client_area_is_unknown() -> None:
    result = GAME_TREE.classify(Scene(probe=probe_game(game(client=None)), frame=None), None)
    (layer,) = result.path
    assert (layer.layer, layer.unknown, layer.matched) == ("window", True, ())


def test_probe_states_are_certain() -> None:
    result = GAME_TREE.classify(Scene(probe=probe_game(game()), frame=None), None)
    assert result.path[0].confidence == 1.0


def test_only_a_visible_window_has_a_picture() -> None:
    assert has_picture((VISIBLE,))
    assert not has_picture((MINIMIZED,))
    assert not has_picture((NO_WINDOW,))
    assert not has_picture(())
