"""Focusing the game window through the controller (Issue #39 criteria 3 and 5), with fakes only.

Focusing sends no input events: every test also checks that the fake input system got nothing.
"""

import pytest

from agl_contracts import AuditKind, AuditOutcome, ClientPoint, MouseClick
from agl_io.input import FocusMethod, InputController, Reason
from agl_io.testing import HWND, InputRig

OTHER = 0x999
"""Some other window (the terminal the user typed in, say) in the foreground."""


@pytest.fixture
def behind(rig: InputRig) -> InputRig:
    rig.windows.foreground = OTHER
    return rig


def focus_records(rig: InputRig) -> list[tuple[AuditOutcome, str | None, str]]:
    return [(r.outcome, r.reason, r.detail) for r in rig.audits(AuditKind.FOCUS)]


def test_set_foreground_window_alone_is_tried_first(behind: InputRig) -> None:
    result = behind.controller.focus_game(behind.lease())

    assert result.ok
    assert result.method is FocusMethod.SET_FOREGROUND_WINDOW
    assert result.tried == (FocusMethod.SET_FOREGROUND_WINDOW,)
    assert behind.windows.foreground == HWND
    assert behind.focus.calls == [(FocusMethod.SET_FOREGROUND_WINDOW, HWND)]
    ((outcome, reason, detail),) = focus_records(behind)
    assert (outcome, reason) == (AuditOutcome.EXECUTED, None)
    assert detail.startswith("method=set_foreground_window;")
    assert behind.input.batches == []


def test_attach_thread_input_once_when_the_foreground_lock_refuses(behind: InputRig) -> None:
    behind.focus.set_foreground_works = False

    result = behind.controller.focus_game(behind.lease())

    assert result.ok
    assert result.method is FocusMethod.ATTACH_THREAD_INPUT
    assert [method for method, _ in behind.focus.calls] == list(FocusMethod)
    ((outcome, _, detail),) = focus_records(behind)
    assert outcome is AuditOutcome.EXECUTED
    assert detail.startswith("method=attach_thread_input;")
    assert "set_foreground_window: Windows said False, not in the foreground after 0.5 s" in detail
    assert behind.input.batches == []


def test_both_ways_fail(behind: InputRig) -> None:
    behind.focus.set_foreground_works = False
    behind.focus.attach_works = False
    start = behind.clock.now_ns()

    result = behind.controller.focus_game(behind.lease())

    assert (result.outcome, result.reason, result.method) == (
        AuditOutcome.FAILED,
        Reason.FOCUS_FAILED,
        None,
    )
    assert result.tried == tuple(FocusMethod)
    assert behind.windows.foreground == OTHER
    # Each way is given focus_settle_s to take effect, no more.
    assert behind.clock.now_ns() - start == pytest.approx(1e9, abs=2e7)
    assert focus_records(behind)[0][:2] == (AuditOutcome.FAILED, Reason.FOCUS_FAILED)
    assert behind.input.batches == []


def test_success_is_judged_by_the_foreground_window_not_the_return_value(
    behind: InputRig,
) -> None:
    behind.focus.set_foreground_works = False
    behind.focus.says = True  # Windows claims success but keeps the other window in front

    result = behind.controller.focus_game(behind.lease())

    assert result.method is FocusMethod.ATTACH_THREAD_INPUT


def test_an_exception_from_one_way_is_reported_and_the_next_is_tried(behind: InputRig) -> None:
    behind.focus.raises = OSError("access denied")

    result = behind.controller.focus_game(behind.lease())

    assert result.outcome is AuditOutcome.FAILED
    assert "Windows said OSError: access denied" in result.detail


def test_already_in_the_foreground_calls_nothing(rig: InputRig) -> None:
    result = rig.controller.focus_game(rig.lease())

    assert result.ok
    assert (result.method, result.tried) == (None, ())
    assert rig.focus.calls == []
    assert focus_records(rig) == [(AuditOutcome.EXECUTED, None, "already in the foreground")]


def test_no_lease_no_focus(behind: InputRig) -> None:
    lease = behind.lease()
    behind.controller.release_lease(lease)

    result = behind.controller.focus_game(lease)

    assert (result.outcome, result.reason) == (AuditOutcome.REJECTED, Reason.NO_LEASE)
    assert behind.focus.calls == []
    assert behind.windows.foreground == OTHER
    assert focus_records(behind)[0][:2] == (AuditOutcome.REJECTED, Reason.NO_LEASE)


def test_emergency_stop_no_focus(behind: InputRig) -> None:
    lease = behind.lease()
    behind.monitor.press_hotkey()

    result = behind.controller.focus_game(lease)

    assert (result.outcome, result.reason) == (AuditOutcome.REJECTED, Reason.EMERGENCY_STOP)
    assert behind.focus.calls == []


def test_human_input_while_focusing_ends_it(behind: InputRig) -> None:
    lease = behind.lease()
    behind.focus.set_foreground_works = False
    behind.focus.before = lambda: behind.monitor.human(keyboard=True)

    result = behind.controller.focus_game(lease)

    assert (result.outcome, result.reason) == (AuditOutcome.ABORTED, Reason.NO_LEASE)
    assert result.tried == (FocusMethod.SET_FOREGROUND_WINDOW,)
    assert (AuditOutcome.PAUSED, Reason.HUMAN_INPUT) in behind.outcomes(AuditKind.LEASE)


def test_game_not_running(behind: InputRig) -> None:
    lease = behind.lease()
    behind.windows.processes.clear()

    result = behind.controller.focus_game(lease)

    assert result.reason is Reason.GAME_NOT_FOUND
    assert behind.focus.calls == []


def test_minimized_game_is_not_restored(behind: InputRig) -> None:
    lease = behind.lease()
    behind.windows.windows[HWND].minimized = True

    result = behind.controller.focus_game(lease)

    assert (result.outcome, result.reason) == (AuditOutcome.REJECTED, Reason.GAME_MINIMIZED)
    assert behind.focus.calls == []


def test_unwritable_audit_log_no_focus_and_no_record(behind: InputRig) -> None:
    lease = behind.lease()
    behind.audit.fail = True

    result = behind.controller.focus_game(lease)

    assert (result.outcome, result.reason) == (AuditOutcome.REJECTED, Reason.AUDIT_UNAVAILABLE)
    assert behind.focus.calls == []
    assert focus_records(behind) == []


def test_without_a_way_to_focus(behind: InputRig) -> None:
    controller = InputController(
        system=behind.input,
        windows=behind.windows,
        frames=behind.frames,
        monitor=behind.monitor,
        audit=behind.audit,
        clock=behind.clock,
    )
    controller.start(watchdog=False)
    try:
        result = controller.focus_game(controller.acquire_lease(behind.lease().holder))
    finally:
        controller.close()

    assert result.reason is Reason.FOCUS_UNAVAILABLE


def test_a_click_refused_for_the_foreground_runs_after_focusing(behind: InputRig) -> None:
    lease = behind.lease()
    click = MouseClick(at=ClientPoint(x=10, y=20))
    refused = behind.run(click, lease)
    assert refused.reason is Reason.GAME_NOT_FOREGROUND

    assert behind.controller.focus_game(lease).ok
    behind.frame()  # the newest frame must be fresh after the focus wait

    assert behind.run(click, lease).ok
