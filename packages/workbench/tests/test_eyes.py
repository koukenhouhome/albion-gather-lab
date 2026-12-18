"""The capture follows the game window, and frame ids never repeat."""

import time

import pytest

from agl_contracts import FrameRef
from agl_io.capture import CaptureError
from agl_io.testing import HWND, FakeFrameSource
from agl_workbench.testing import WorkbenchRig


def test_no_game_means_no_capture(rig: WorkbenchRig) -> None:
    rig.eyes.tick()
    assert rig.sources == []
    assert not rig.eyes.view().running
    assert rig.eyes.latest() is None


def test_capture_starts_with_the_game_and_stops_with_it(rig: WorkbenchRig) -> None:
    rig.see_game()
    assert rig.eyes.view().running
    assert rig.eyes.latest() is not None

    rig.close_game()
    rig.eyes.tick()
    assert rig.sources[0].stopped
    assert not rig.eyes.view().running
    assert rig.eyes.latest() is None, "a frame of a closed game must not look current"


def test_frame_ids_continue_after_the_game_restarts(rig: WorkbenchRig) -> None:
    rig.open_game()
    rig.eyes.tick()
    rig.push(3)  # ids 0, 1, 2
    old = rig.eyes.latest()
    assert old is not None
    rig.open_game(hwnd=0x200)  # a new window: the game restarted between two looks
    rig.eyes.tick()
    rig.push()

    new = rig.eyes.latest()
    assert new is not None
    assert (old.meta.frame_id, new.meta.frame_id) == (2, 3)
    assert rig.eyes.frame(old.meta.ref) is None
    found = rig.eyes.frame(FrameRef(frame_id=3))
    assert found is not None
    assert found.pixels is new.pixels


def test_a_screenshot_of_an_old_window_is_forgotten(rig: WorkbenchRig) -> None:
    """Issue #27: a pinned frame must not authorize input in a new game window."""
    rig.see_game()
    old = rig.eyes.latest()
    assert old is not None
    rig.eyes.pin(old)
    assert rig.eyes.frame(old.meta.ref) is not None
    rig.open_game(hwnd=0x200)  # the game restarted
    assert rig.eyes.frame(old.meta.ref) is None, "before the watcher noticed"
    rig.eyes.tick()
    rig.push()
    assert rig.eyes.frame(old.meta.ref) is None, "after it reattached"
    rig.eyes.pin(old)  # a late pin from the old capture is not kept either
    assert rig.eyes.frame(old.meta.ref) is None


def test_wait_newer_understands_ids_from_before_a_restart(rig: WorkbenchRig) -> None:
    assert rig.eyes.wait_newer(None, 0) is None
    rig.open_game()
    rig.eyes.tick()
    rig.push(3)
    rig.open_game(hwnd=0x200)
    rig.eyes.tick()
    rig.push()
    newer = rig.eyes.wait_newer(2, 0)
    assert newer is not None
    assert newer.meta.frame_id == 3
    assert rig.eyes.wait_newer(3, 0) is None


def test_capture_restarts_when_windows_ended_it(rig: WorkbenchRig) -> None:
    rig.see_game()
    rig.sources[0].closed = True
    rig.eyes.tick()
    assert rig.sources[0].stopped
    assert len(rig.sources) == 2


def test_a_minimized_game_keeps_its_capture_but_starts_none(rig: WorkbenchRig) -> None:
    rig.open_game()
    rig.windows.windows[HWND].minimized = True
    rig.eyes.tick()
    assert rig.sources == []
    rig.windows.windows[HWND].minimized = False
    rig.eyes.tick()
    rig.windows.windows[HWND].minimized = True
    rig.eyes.tick()
    assert len(rig.sources) == 1
    assert not rig.sources[0].stopped


def test_a_failed_start_is_reported_and_retried_later(
    rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(self: FakeFrameSource) -> None:
        raise CaptureError("no capture today")

    rig.open_game()
    with monkeypatch.context() as patch:
        patch.setattr(FakeFrameSource, "_start", fail)
        rig.eyes.tick()
        rig.eyes.tick()
        assert len(rig.sources) == 1, "no retry storm"
        assert rig.eyes.view().stats.last_error == "no capture today"
    rig.clock.advance(5)
    rig.eyes.tick()
    assert rig.eyes.view().running
    assert rig.eyes.view().stats.last_error is None


def test_fps_is_measured_over_the_last_two_seconds(rig: WorkbenchRig) -> None:
    rig.open_game()
    rig.eyes.tick()
    for _ in range(8):  # 4 s at 60 FPS
        rig.push(30)
        rig.clock.advance(0.5)
        rig.eyes.tick()
    assert rig.eyes.view().fps == pytest.approx(60)
    for _ in range(5):  # the picture froze
        rig.clock.advance(0.5)
        rig.eyes.tick()
    assert rig.eyes.view().fps == 0


def test_the_watcher_thread_finds_the_game_and_ends_with_close(rig: WorkbenchRig) -> None:
    rig.open_game()
    rig.eyes.start()
    deadline = time.monotonic() + 5
    while not rig.eyes.view().running and time.monotonic() < deadline:
        time.sleep(0.01)
    assert rig.eyes.view().running
    rig.eyes.close()
    assert rig.sources[0].stopped
    assert not rig.eyes.view().running


def test_a_dead_window_shows_no_frame_even_before_the_watcher_looks(rig: WorkbenchRig) -> None:
    rig.see_game()
    rig.sources[0].closed = True
    assert rig.eyes.latest() is None
    rig.sources[0].closed = False
    assert rig.eyes.latest() is not None
    rig.close_game()
    assert rig.eyes.latest() is None
    assert rig.eyes.wait_newer(None, 0) is None


def test_a_capture_that_starts_after_close_is_stopped(
    rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def close_meanwhile(self: FakeFrameSource) -> None:
        rig.eyes.close()

    rig.open_game()
    monkeypatch.setattr(FakeFrameSource, "_start", close_meanwhile)
    rig.eyes.tick()
    assert rig.sources[0].stopped
    assert not rig.eyes.view().running
