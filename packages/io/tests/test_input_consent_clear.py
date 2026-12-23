"""Clearing the emergency stop with the user's consent (Issue #101, criterion 5).

Only the stop a service starts with and Claude's own stop may be cleared this way, with the
user's words, while the game is in the foreground and nobody touched the keyboard or mouse for
3 s; every attempt is recorded. The physical key keeps clearing any stop, an injected one none
(`test_input_safety.py`).
"""

from collections.abc import Callable

import pytest

from agl_contracts import Actor, AuditKind, AuditOutcome, InputAudit, KeyTap
from agl_io.input import CONSENT_CLEARABLE, ClearResult, LeaseDeniedError, Reason
from agl_io.testing import InputRig

CONSENT = "同意解除急停"


def stop_at_startup(rig: InputRig) -> None:
    rig.controller.emergency_stop(Actor.SYSTEM, "the workbench starts stopped", startup=True)


def stop_by_claude(rig: InputRig) -> None:
    rig.controller.emergency_stop(Actor.CLAUDE, "done")


def stop_by_user_key(rig: InputRig) -> None:
    rig.monitor.press_hotkey()
    rig.controller.poll()


def stop_by_web_button(rig: InputRig) -> None:
    rig.controller.emergency_stop(Actor.USER, "button on the safety strip")


def stop_by_injected_key(rig: InputRig) -> None:
    rig.monitor.press_hotkey(injected=True)
    rig.controller.poll()


def stop_by_silent_monitor(rig: InputRig) -> None:
    rig.monitor.echo = False
    assert rig.run(KeyTap(scan_code=0x39)).ok
    rig.clock.advance(1.1)
    rig.controller.poll()


def clear(rig: InputRig, consent: str = CONSENT) -> ClearResult:
    return rig.controller.clear_with_consent(consent, "start /play")


def last_stop_record(rig: InputRig) -> InputAudit:
    return rig.audits(AuditKind.EMERGENCY_STOP)[-1]


# --- what may be cleared -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stop", "cause"),
    [(stop_at_startup, "system/startup"), (stop_by_claude, "claude/requested")],
)
def test_the_startup_stop_and_claudes_stop_are_cleared(
    rig: InputRig, stop: Callable[[InputRig], None], cause: str
) -> None:
    stop(rig)
    status = rig.controller.status()
    assert status.emergency_stopped
    assert status.stop_consent_clearable
    assert str(status.stop_cause) == cause

    result = clear(rig)

    assert result.ok
    status = rig.controller.status()
    assert not status.emergency_stopped
    assert status.stop_cause is None
    assert status.last_consent_clear is not None
    assert status.last_consent_clear.consent == CONSENT
    assert str(status.last_consent_clear.cause) == cause
    record = last_stop_record(rig)
    assert (record.outcome, record.actor, record.reason) == (
        AuditOutcome.CLEARED,
        Actor.CLAUDE,
        "consent",
    )
    assert f"cause={cause}" in record.detail
    assert repr(CONSENT) in record.detail
    assert "start /play" in record.detail
    rig.lease()  # input works again


def test_only_two_causes_are_on_the_list() -> None:
    assert {(Actor.SYSTEM, Reason.STARTUP), (Actor.CLAUDE, Reason.REQUESTED)} == set(
        CONSENT_CLEARABLE
    )


def test_only_the_system_starts_stopped(rig: InputRig) -> None:
    with pytest.raises(ValueError, match="only the system"):
        rig.controller.emergency_stop(Actor.CLAUDE, "pretend", startup=True)
    assert not rig.controller.status().emergency_stopped


# --- what may not (reverse tests) --------------------------------------------------------------


@pytest.mark.parametrize(
    ("stop", "cause"),
    [
        (stop_by_user_key, "user/hotkey"),
        (stop_by_web_button, "user/requested"),
        (stop_by_injected_key, "system/injected_hotkey"),
        (stop_by_silent_monitor, "system/monitor_unresponsive"),
    ],
)
def test_other_stops_are_refused(
    rig: InputRig, stop: Callable[[InputRig], None], cause: str
) -> None:
    stop(rig)
    rig.clock.advance(5.0)  # quiet, in the foreground: only the cause is wrong
    assert not rig.controller.status().stop_consent_clearable

    result = clear(rig)

    assert (result.outcome, result.reason) == (AuditOutcome.DENIED, Reason.NOT_CLEARABLE)
    assert str(result.cause) == cause
    assert rig.controller.status().emergency_stopped
    record = last_stop_record(rig)
    assert (record.outcome, record.actor, record.reason) == (
        AuditOutcome.DENIED,
        Actor.CLAUDE,
        "not_clearable",
    )
    assert f"cause={cause}" in record.detail
    assert repr(CONSENT) in record.detail


def test_the_users_stop_while_claudes_is_on_is_not_cleared(rig: InputRig) -> None:
    stop_by_claude(rig)
    stop_by_web_button(rig)
    rig.clock.advance(5.0)

    result = clear(rig)

    assert result.reason is Reason.NOT_CLEARABLE
    assert str(rig.controller.status().stop_cause) == "user/requested"
    assert rig.controller.status().emergency_stopped
    tripped = [r for r in rig.audits(AuditKind.EMERGENCY_STOP) if r.outcome is AuditOutcome.TRIPPED]
    assert [r.actor for r in tripped] == [Actor.CLAUDE, Actor.USER]
    assert "only the physical key" in tripped[-1].detail


def test_claudes_stop_after_the_users_does_not_make_it_clearable(rig: InputRig) -> None:
    stop_by_web_button(rig)
    stop_by_claude(rig)
    rig.clock.advance(5.0)

    assert clear(rig).reason is Reason.NOT_CLEARABLE
    assert rig.controller.status().emergency_stopped


def test_no_stop_is_refused(rig: InputRig) -> None:
    result = clear(rig)

    assert (result.outcome, result.reason) == (AuditOutcome.DENIED, Reason.NOT_STOPPED)
    assert result.cause is None
    assert last_stop_record(rig).reason == "not_stopped"


@pytest.mark.parametrize("consent", ["", "   "])
def test_no_consent_is_refused(rig: InputRig, consent: str) -> None:
    stop_by_claude(rig)

    assert clear(rig, consent).reason is Reason.NO_CONSENT
    assert rig.controller.status().emergency_stopped
    assert last_stop_record(rig).outcome is AuditOutcome.DENIED


def test_the_game_window_may_be_behind(rig: InputRig) -> None:
    """Like the physical key: the consent is typed in Claude's window (user, Issue #101)."""
    stop_by_claude(rig)
    rig.windows.foreground = None

    assert clear(rig).ok


@pytest.mark.parametrize("ago_s", [0.0, 2.0, 2.9])
def test_recent_human_input_is_refused(rig: InputRig, ago_s: float) -> None:
    stop_by_claude(rig)
    rig.monitor.human(keyboard=True)
    rig.controller.poll()
    rig.clock.advance(ago_s)

    result = clear(rig)

    assert result.reason is Reason.HUMAN_INPUT
    assert rig.controller.status().emergency_stopped
    assert last_stop_record(rig).reason == "human_input"


def test_three_quiet_seconds_are_enough(rig: InputRig) -> None:
    stop_by_claude(rig)
    rig.monitor.human()
    rig.controller.poll()
    rig.clock.advance(3.0)

    assert clear(rig).ok


def test_a_dead_monitor_is_refused(rig: InputRig) -> None:
    stop_by_claude(rig)
    rig.monitor.alive_flag = False

    assert clear(rig).reason is Reason.MONITOR_DOWN
    assert rig.controller.status().emergency_stopped


def test_an_audit_log_that_cannot_be_written_is_refused(rig: InputRig) -> None:
    stop_by_claude(rig)
    records = len(rig.audit.records)
    rig.audit.fail = True

    result = clear(rig)

    assert (result.outcome, result.reason) == (AuditOutcome.DENIED, Reason.AUDIT_UNAVAILABLE)
    assert rig.controller.status().emergency_stopped
    assert len(rig.audit.records) == records  # it could not be recorded


def test_a_clearing_that_cannot_be_recorded_does_not_happen(
    rig: InputRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop_by_claude(rig)

    def full(record: InputAudit) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(rig.audit, "append", full)  # the check passes, the write fails

    with pytest.raises(OSError, match="No space left"):
        clear(rig)
    assert rig.controller.status().emergency_stopped
    with pytest.raises(LeaseDeniedError):
        rig.lease()


# --- the physical key and the injected key -----------------------------------------------------


def test_the_physical_key_still_clears_claudes_stop_and_forgets_the_consent(
    rig: InputRig,
) -> None:
    stop_by_claude(rig)
    assert clear(rig).ok
    stop_by_claude(rig)
    rig.monitor.press_hotkey()
    rig.controller.poll()

    status = rig.controller.status()
    assert not status.emergency_stopped
    assert status.last_consent_clear is None


def test_an_injected_key_still_cannot_clear_a_clearable_stop(rig: InputRig) -> None:
    stop_by_claude(rig)
    rig.monitor.press_hotkey(injected=True)
    rig.controller.poll()

    assert rig.controller.status().emergency_stopped
    assert rig.outcomes(AuditKind.EMERGENCY_STOP)[-1] == (AuditOutcome.DENIED, "injected_hotkey")


def test_the_consent_is_cut_to_its_limit(rig: InputRig) -> None:
    stop_by_claude(rig)

    assert clear(rig, "同" * 600).ok
    status = rig.controller.status()
    assert status.last_consent_clear is not None
    assert len(status.last_consent_clear.consent) == 500
