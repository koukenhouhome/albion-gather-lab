"""The safety limits, each proven with fakes (Issue #6 criteria 4, 5, 8, 9, 10).

Every rejection must leave the fake input system untouched: nothing was sent.
"""

import dataclasses
from collections.abc import Callable

import numpy as np
import pytest

from agl_contracts import (
    ActionSequence,
    Actor,
    AuditKind,
    AuditOutcome,
    ClientPoint,
    FrameRef,
    Issuer,
    KeyDown,
    KeyHold,
    KeyTap,
    KeyUp,
    MouseButton,
    MouseClick,
    MouseDown,
    MouseMove,
    TimedStep,
)
from agl_io.input import (
    CTRL_ALT_END,
    HARD_RATE_LIMIT_PER_S,
    MAX_LEASE_S,
    PAUSE,
    InputController,
    LeaseDeniedError,
    RawButton,
    RawKey,
    Reason,
    SafetyConfig,
)
from agl_io.testing import InputRig, noise
from agl_io.window import Rect

P = ClientPoint(x=10, y=20)


def assert_rejected(rig: InputRig, result_reason: Reason | None, expected: Reason) -> None:
    assert result_reason is expected
    assert rig.input.batches == []


# --- criterion 9: defaults and the hard cap ---------------------------------------------------


def test_defaults_match_the_decisions() -> None:
    config = SafetyConfig()

    assert (config.rate_per_s, config.burst) == (10.0, 20)
    assert HARD_RATE_LIMIT_PER_S == 30
    assert config.lease_s == 30.0
    assert MAX_LEASE_S == 300.0
    assert config.human_quiet_s == 2.0
    assert config.hotkey == PAUSE
    assert (PAUSE.vk, PAUSE.scan_code) == (0x13, 0x45)
    assert (CTRL_ALT_END.ctrl, CTRL_ALT_END.alt) == (True, True)


@pytest.mark.parametrize(
    "build",
    [
        lambda: SafetyConfig(rate_per_s=31.0),
        lambda: SafetyConfig(burst=31),
        lambda: SafetyConfig(lease_s=301.0),
        lambda: SafetyConfig(max_hold_s=11.0),
        lambda: SafetyConfig(release_retry_s=1.1),
        lambda: SafetyConfig(release_timeout_s=11.0),
    ],
    ids=["rate", "burst", "lease", "hold", "release_retry", "release_timeout"],
)
def test_config_cannot_raise_the_limits(build: Callable[[], SafetyConfig]) -> None:
    with pytest.raises(ValueError, match="must be in"):
        build()


def test_hard_cap_holds_even_if_the_config_is_forced_past_it() -> None:
    config = SafetyConfig()
    object.__setattr__(config, "rate_per_s", 1000.0)  # bypass validation on purpose
    object.__setattr__(config, "burst", 1000)
    rig = InputRig(config)
    rig.controller.start(watchdog=False)
    lease = rig.lease()

    results = [rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease) for _ in range(31)]

    assert all(r.ok for r in results[:30])
    assert results[30].reason is Reason.HARD_RATE_LIMIT
    rig.clock.advance(1.0)
    rig.based_on = rig.frame()
    assert rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease).ok


def test_sequence_denser_than_the_hard_cap_is_rejected_whole() -> None:
    config = SafetyConfig()
    object.__setattr__(config, "burst", 1000)
    rig = InputRig(config)
    rig.controller.start(watchdog=False)
    steps = tuple(TimedStep(at_ms=i * 10, action=KeyTap(scan_code=0x39)) for i in range(31))

    result = rig.run(ActionSequence(steps=steps))

    assert_rejected(rig, result.reason, Reason.HARD_RATE_LIMIT)


def test_token_bucket_allows_a_burst_of_20_then_10_per_second(rig: InputRig) -> None:
    lease = rig.lease()

    burst = [rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease) for _ in range(21)]

    assert all(r.ok for r in burst[:20])
    assert burst[20].reason is Reason.RATE_LIMITED
    rig.clock.advance(0.1)  # one token back
    assert rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease).ok
    assert rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease).reason is (
        Reason.RATE_LIMITED
    )


def test_sequence_costs_one_token_per_step(rig: InputRig) -> None:
    lease = rig.lease()
    steps = tuple(TimedStep(at_ms=i * 100, action=KeyTap(scan_code=0x39)) for i in range(15))
    assert rig.controller.execute(rig.intent(ActionSequence(steps=steps)), lease).ok

    # 15 spent, 1.4 s of refill (14 tokens) came back while it ran: 19 left, not 20.
    rig.based_on = rig.frame()
    sequence = ActionSequence(
        steps=tuple(TimedStep(at_ms=i * 10, action=KeyTap(scan_code=0x39)) for i in range(20))
    )
    result = rig.controller.execute(rig.intent(sequence), lease)

    assert result.reason is Reason.RATE_LIMITED


# --- criterion 4: foreground, client area, frame reference ------------------------------------


def test_game_not_in_foreground(rig: InputRig) -> None:
    rig.windows.foreground = None

    assert_rejected(rig, rig.run(MouseClick(at=P)).reason, Reason.GAME_NOT_FOREGROUND)


def test_game_not_running(rig: InputRig) -> None:
    rig.windows.processes.clear()

    assert_rejected(rig, rig.run(KeyTap(scan_code=0x39)).reason, Reason.GAME_NOT_FOUND)


def test_game_minimized(rig: InputRig) -> None:
    rig.windows.windows[0x100].minimized = True

    assert_rejected(rig, rig.run(KeyTap(scan_code=0x39)).reason, Reason.GAME_MINIMIZED)


@pytest.mark.parametrize("point", [(-1, 0), (0, -1), (1920, 0), (0, 1080)])
def test_point_outside_the_client_area(rig: InputRig, point: tuple[int, int]) -> None:
    result = rig.run(MouseClick(at=ClientPoint(x=point[0], y=point[1])))

    assert_rejected(rig, result.reason, Reason.OUTSIDE_CLIENT_AREA)


def test_one_bad_point_rejects_the_whole_sequence(rig: InputRig) -> None:
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=MouseClick(at=P)),
            TimedStep(at_ms=10, action=MouseMove(to=ClientPoint(x=5000, y=0))),
        )
    )

    assert_rejected(rig, rig.run(sequence).reason, Reason.OUTSIDE_CLIENT_AREA)


def test_unknown_frame(rig: InputRig) -> None:
    result = rig.run(MouseClick(at=P), based_on=FrameRef(frame_id=999))

    assert_rejected(rig, result.reason, Reason.FRAME_UNKNOWN)


def test_frame_older_than_30_s(rig: InputRig) -> None:
    old = rig.frame(age_s=30.5)
    rig.frame()

    assert_rejected(rig, rig.run(KeyTap(scan_code=0x39), based_on=old).reason, Reason.FRAME_STALE)


def test_no_fresh_frame(rig: InputRig) -> None:
    rig.clock.advance(0.6)  # capture stopped: the newest frame is 0.6 s old

    assert_rejected(rig, rig.run(KeyTap(scan_code=0x39)).reason, Reason.NO_FRESH_FRAME)


def test_click_rejected_when_the_target_changed(rig: InputRig) -> None:
    based = rig.frame(noise(1))
    rig.frame(noise(2))  # everything changed, the target region too

    result = rig.run(MouseClick(at=P), based_on=based)

    assert_rejected(rig, result.reason, Reason.TARGET_CHANGED)
    assert "frame" in result.detail


def test_click_allowed_when_only_far_away_pixels_changed(rig: InputRig) -> None:
    before = noise(1)
    after = before.copy()
    after[500:, 500:] = 0  # far from the target at (10, 20)
    based = rig.frame(before)
    rig.frame(after)

    assert rig.run(MouseClick(at=P), based_on=based).ok


def test_small_change_under_the_threshold_is_allowed(rig: InputRig) -> None:
    before = np.full((1080, 1920, 4), 100, dtype=np.uint8)
    after = before.copy()
    after[..., :3] += 7  # grey changes by 7 <= 8
    based = rig.frame(before)
    rig.frame(after)

    assert rig.run(MouseClick(at=P), based_on=based).ok


def test_pure_moves_and_keys_skip_the_pixel_check(rig: InputRig) -> None:
    based = rig.frame(noise(1))
    rig.frame(noise(2))
    lease = rig.lease()

    assert rig.controller.execute(rig.intent(MouseMove(to=P), based_on=based), lease).ok
    assert rig.controller.execute(rig.intent(KeyTap(scan_code=0x39), based_on=based), lease).ok


# --- leases (criterion 4) ---------------------------------------------------------------------


def test_no_lease_no_input(rig: InputRig) -> None:
    lease = rig.lease(Issuer.AGENT)
    rig.controller.release_lease(lease)

    result = rig.controller.execute(rig.intent(KeyTap(scan_code=0x39), Issuer.AGENT), lease)

    assert_rejected(rig, result.reason, Reason.NO_LEASE)


def test_one_holder_at_a_time(rig: InputRig) -> None:
    agent = rig.lease(Issuer.AGENT)

    with pytest.raises(LeaseDeniedError) as denied:
        rig.lease(Issuer.CLAUDE)

    assert denied.value.reason is Reason.LEASE_HELD
    rig.controller.release_lease(agent)
    rig.lease(Issuer.CLAUDE)


def test_no_lease_while_the_audit_log_cannot_take_records(rig: InputRig) -> None:
    """Issue #50: a refusal that could not be recorded is raised, and no lease is held."""
    rig.audit.fail = True

    with pytest.raises(LeaseDeniedError) as denied:
        rig.lease()

    assert denied.value.reason is Reason.AUDIT_UNAVAILABLE
    assert rig.controller.status().lease_holder is None
    assert rig.audit.records == []


def test_no_input_while_the_audit_log_cannot_take_records(rig: InputRig) -> None:
    """Issue #50: checked before anything is sent, since the action's record is written after."""
    lease = rig.lease()
    rig.audit.fail = True

    result = rig.controller.execute(rig.intent(MouseClick(at=P)), lease)

    assert result.outcome is AuditOutcome.REJECTED
    assert_rejected(rig, result.reason, Reason.AUDIT_UNAVAILABLE)
    assert rig.audits(AuditKind.ACTION) == []  # the refusal itself cannot be recorded

    rig.audit.fail = False  # repaired: input works again with the same lease
    assert rig.controller.execute(rig.intent(MouseClick(at=P)), lease).ok


def test_a_grant_that_cannot_be_recorded_leaves_no_lease(
    rig: InputRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #50: the check passes but the write fails (the disk fills up in between)."""
    monkeypatch.setattr(rig.audit, "check", lambda: None)
    rig.audit.fail = True

    with pytest.raises(OSError, match="No space left"):
        rig.lease()

    assert rig.controller.status().lease_holder is None
    rig.audit.fail = False  # the sink works again, but a record is missing: still no lease
    with pytest.raises(LeaseDeniedError) as denied:
        rig.lease()
    assert denied.value.reason is Reason.AUDIT_UNAVAILABLE


def test_after_an_action_record_fails_no_more_input(
    rig: InputRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of #50: a write that fails without leaving a cut-off line (e.g. nothing written)."""
    lease = rig.lease()
    monkeypatch.setattr(rig.audit, "check", lambda: None)
    rig.audit.fail = True
    with pytest.raises(OSError, match="No space left"):
        rig.controller.execute(rig.intent(MouseClick(at=P)), lease)  # sent, then not recorded
    sent = len(rig.input.batches)

    rig.audit.fail = False
    result = rig.controller.execute(rig.intent(MouseClick(at=P)), lease)

    assert result.reason is Reason.AUDIT_UNAVAILABLE
    assert "restarted" in result.detail
    assert len(rig.input.batches) == sent


def test_human_input_revokes_the_lease_even_if_the_audit_fails(rig: InputRig) -> None:
    """Review of #50: safety changes happen even when their records cannot be written."""
    lease = rig.lease()
    rig.controller.execute(rig.intent(KeyDown(scan_code=0x11)), lease)
    rig.audit.fail = True

    rig.monitor.human(keyboard=True, injected=False)
    rig.controller.poll()  # does not raise

    assert rig.input.events[-1] == RawKey(0x11, False, False)
    assert rig.controller.status().lease_holder is None


def test_watchdog_checks_survive_a_failing_audit(rig: InputRig) -> None:
    """Review of #50: lease expiry and the stop key still work, and `poll`/`status` never raise."""
    rig.lease()
    rig.audit.fail = True

    rig.clock.advance(31)
    rig.controller.poll()
    assert rig.controller.status().lease_holder is None

    rig.controller.emergency_stop(Actor.CLAUDE, "test")
    assert rig.controller.status().emergency_stopped


def test_lease_of_another_issuer_does_not_work(rig: InputRig) -> None:
    lease = rig.lease(Issuer.AGENT)

    result = rig.controller.execute(rig.intent(KeyTap(scan_code=0x39), Issuer.CLAUDE), lease)

    assert_rejected(rig, result.reason, Reason.ISSUER_MISMATCH)


def test_lease_expires_after_30_s_and_input_renews_it(rig: InputRig) -> None:
    lease = rig.lease()
    rig.clock.advance(25)
    rig.frame()
    rig.based_on = rig.frame()
    assert rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease).ok  # renews to +30

    rig.clock.advance(29)
    rig.based_on = rig.frame()
    assert rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease).ok

    rig.clock.advance(30)
    rig.based_on = rig.frame()
    result = rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease)
    assert result.reason is Reason.NO_LEASE
    assert (AuditOutcome.EXPIRED, "lease_expired") in rig.outcomes(AuditKind.LEASE)


def test_heartbeat_renews(rig: InputRig) -> None:
    lease = rig.lease(Issuer.AGENT)
    for _ in range(10):
        rig.clock.advance(10)
        rig.controller.renew_lease(lease)

    assert rig.controller.status().lease_holder is Issuer.AGENT


def test_lease_longer_than_5_minutes_is_denied(rig: InputRig) -> None:
    with pytest.raises(LeaseDeniedError) as denied:
        rig.controller.acquire_lease(Issuer.AGENT, duration_s=301)

    assert denied.value.reason is Reason.LEASE_TOO_LONG
    rig.controller.acquire_lease(Issuer.AGENT, duration_s=300)


def test_user_can_revoke_at_any_time(rig: InputRig) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(KeyDown(scan_code=0x11)), lease)

    rig.controller.revoke_lease(Actor.USER)

    assert rig.input.events[-1] == RawKey(0x11, False, False)
    assert rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease).reason is (
        Reason.NO_LEASE
    )


def test_lease_needs_a_running_monitor(rig: InputRig) -> None:
    rig.monitor.alive_flag = False

    with pytest.raises(LeaseDeniedError) as denied:
        rig.lease()

    assert denied.value.reason is Reason.MONITOR_DOWN


# --- emergency stop and human input (criteria 4, 8, 10) ---------------------------------------


def test_emergency_stop_releases_everything_and_refuses_input(rig: InputRig) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(KeyDown(scan_code=0x11)), lease)
    rig.controller.execute(rig.intent(MouseDown(at=P)), lease)

    rig.monitor.press_hotkey()
    rig.controller.poll()

    assert set(rig.input.batches[-1]) == {
        RawKey(0x11, False, False),
        RawButton(MouseButton.LEFT, False),
    }
    assert rig.controller.status().emergency_stopped
    with pytest.raises(LeaseDeniedError) as denied:
        rig.lease()
    assert denied.value.reason is Reason.EMERGENCY_STOP


def test_emergency_stop_tool_trips_and_only_the_consent_route_clears_it(rig: InputRig) -> None:
    rig.controller.emergency_stop(Actor.CLAUDE, "test")

    public = {name for name in dir(InputController) if not name.startswith("_")}
    assert public == {
        "acquire_lease",
        "audit_problem",  # Issue #77: read only
        "clear_with_consent",  # Issue #101: tested in test_input_consent_clear.py
        "close",
        "emergency_stop",
        "execute",
        "focus_game",  # Issue #39: needs the lease, like execute
        "holds_lease",
        "poll",
        "release_lease",
        "renew_lease",
        "revoke_lease",
        "start",
        "status",
    }
    # Calling everything that might look like a way out changes nothing.
    rig.controller.emergency_stop(Actor.CLAUDE, "again")
    rig.controller.revoke_lease(Actor.CLAUDE)
    rig.controller.poll()
    rig.controller.audit_problem()
    with pytest.raises(LeaseDeniedError):
        rig.lease()
    assert rig.controller.status().emergency_stopped


def test_injected_stop_key_cannot_clear_the_stop(rig: InputRig) -> None:
    rig.monitor.press_hotkey()  # physical: trips
    rig.monitor.press_hotkey(injected=True)  # a program pressing it: ignored
    rig.controller.poll()

    assert rig.controller.status().emergency_stopped
    assert (AuditOutcome.DENIED, "injected_hotkey") in rig.outcomes(AuditKind.EMERGENCY_STOP)


def test_only_the_physical_stop_key_clears_it(rig: InputRig) -> None:
    rig.monitor.press_hotkey()
    rig.controller.poll()
    rig.monitor.press_hotkey()
    rig.controller.poll()

    assert not rig.controller.status().emergency_stopped
    assert rig.outcomes(AuditKind.EMERGENCY_STOP) == [
        (AuditOutcome.TRIPPED, "hotkey"),
        (AuditOutcome.CLEARED, "hotkey"),
    ]
    rig.clock.advance(2.0)  # the key press was human input too
    rig.lease()


def test_injected_stop_key_still_trips(rig: InputRig) -> None:
    rig.monitor.press_hotkey(injected=True)
    rig.controller.poll()

    assert rig.controller.status().emergency_stopped


@pytest.mark.parametrize(
    "action",
    [
        KeyTap(scan_code=PAUSE.scan_code),
        KeyHold(scan_code=PAUSE.scan_code, duration_ms=10),
        KeyDown(scan_code=PAUSE.scan_code, extended=True),
    ],
)
def test_the_library_never_sends_the_stop_key(
    rig: InputRig, action: KeyTap | KeyHold | KeyDown
) -> None:
    assert_rejected(rig, rig.run(action).reason, Reason.HOTKEY_RESERVED)


def test_stop_during_a_sequence_aborts_and_releases(rig: InputRig) -> None:
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=KeyDown(scan_code=0x11)),
            TimedStep(at_ms=1000, action=KeyTap(scan_code=0x39)),
        )
    )
    rig.clock.call_at(0.3, rig.monitor.press_hotkey)

    result = rig.run(sequence)

    assert (result.outcome, result.reason) == (AuditOutcome.ABORTED, Reason.EMERGENCY_STOP)
    assert result.steps_done == 1
    assert rig.input.events == [RawKey(0x11, False, True), RawKey(0x11, False, False)]


@pytest.mark.parametrize(
    ("keyboard", "injected"), [(False, False), (True, False), (False, True), (True, True)]
)
def test_any_untagged_input_pauses(rig: InputRig, keyboard: bool, injected: bool) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(KeyDown(scan_code=0x11)), lease)

    rig.monitor.human(keyboard=keyboard, injected=injected)
    rig.controller.poll()

    assert rig.input.events[-1] == RawKey(0x11, False, False)
    assert rig.controller.status().lease_holder is None
    assert (AuditOutcome.PAUSED, "human_input") in rig.outcomes(AuditKind.LEASE)


def test_human_input_during_a_sequence_aborts_it(rig: InputRig) -> None:
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=KeyTap(scan_code=0x39)),
            TimedStep(at_ms=500, action=KeyTap(scan_code=0x39)),
        )
    )
    rig.clock.call_at(0.2, rig.monitor.human)

    result = rig.run(sequence)

    assert (result.outcome, result.reason) == (AuditOutcome.ABORTED, Reason.NO_LEASE)
    assert len(rig.input.batches) == 1


def test_a_revocation_with_a_reason_aborts_the_sequence_and_refuses_with_it(
    rig: InputRig,
) -> None:
    """Issue #56: the workbench guard says why; later calls with that lease hear it too."""
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=KeyTap(scan_code=0x39)),
            TimedStep(at_ms=500, action=KeyTap(scan_code=0x39)),
        )
    )
    lease = rig.lease()
    rig.clock.call_at(
        0.2,
        lambda: rig.controller.revoke_lease(
            Actor.SYSTEM, "target plate", reason=Reason.ENGAGED, lease=lease
        ),
    )

    result = rig.controller.execute(rig.intent(sequence), lease)

    assert (result.outcome, result.reason) == (AuditOutcome.ABORTED, Reason.ENGAGED)
    assert len(rig.input.batches) == 1
    assert (AuditOutcome.REVOKED, "engaged") in rig.outcomes(AuditKind.LEASE)
    later = rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease)
    assert (later.outcome, later.reason) == (AuditOutcome.REJECTED, Reason.ENGAGED)
    assert "target plate" in later.detail
    assert not rig.controller.holds_lease(lease)


def test_a_revocation_names_its_lease_and_spares_a_newer_one(rig: InputRig) -> None:
    old = rig.lease()
    new = rig.lease()  # the same issuer asks again: the old lease ends

    assert rig.controller.revoke_lease(reason=Reason.ENGAGED, lease=old) is False
    assert rig.controller.holds_lease(new)
    assert rig.controller.revoke_lease(Actor.USER) is True
    assert not rig.controller.holds_lease(new)


def test_pause_does_not_resume_and_needs_2_s_of_quiet(rig: InputRig) -> None:
    lease = rig.lease()
    rig.monitor.human()
    rig.controller.poll()
    rig.clock.advance(5)
    rig.based_on = rig.frame()

    # No automatic resume: the old lease stays dead even after quiet time.
    result = rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease)
    assert result.reason is Reason.NO_LEASE

    rig.monitor.human()
    rig.clock.advance(1.5)
    with pytest.raises(LeaseDeniedError) as denied:
        rig.lease()
    assert denied.value.reason is Reason.HUMAN_INPUT

    rig.clock.advance(0.5)
    new = rig.lease()
    rig.based_on = rig.frame()
    assert rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), new).ok


# --- criterion 5: release on stop and crash ---------------------------------------------------


def test_close_releases_held_keys_and_buttons(rig: InputRig) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(KeyDown(scan_code=0x2A)), lease)
    rig.controller.execute(rig.intent(MouseDown(at=P)), lease)

    rig.controller.close()

    assert set(rig.input.batches[-1]) == {
        RawKey(0x2A, False, False),
        RawButton(MouseButton.LEFT, False),
    }
    assert not rig.monitor.alive


def test_exception_mid_sequence_releases_and_reraises(rig: InputRig) -> None:
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=KeyDown(scan_code=0x2A)),
            TimedStep(at_ms=100, action=KeyTap(scan_code=0x39)),
        )
    )

    def crash() -> None:
        raise KeyboardInterrupt

    rig.clock.call_at(0.05, crash)

    with pytest.raises(KeyboardInterrupt):
        rig.run(sequence)

    assert rig.input.events[-1] == RawKey(0x2A, False, False)
    assert rig.outcomes(AuditKind.ACTION)[-1] == (AuditOutcome.ABORTED, "interrupted")


def test_failed_send_aborts_and_releases(rig: InputRig) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(KeyDown(scan_code=0x2A)), lease)
    rig.input.fail = True

    result = rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease)

    assert (result.outcome, result.reason) == (AuditOutcome.ABORTED, Reason.SEND_FAILED)
    assert rig.controller.status().held_keys == 1  # still down, and said so (Issue #165)
    failed = rig.audits(AuditKind.RELEASE)[-1]
    assert failed.outcome is AuditOutcome.FAILED
    assert "failed to release key 0x2a" in failed.detail


def test_watchdog_releases_a_key_held_too_long(rig: InputRig) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(KeyDown(scan_code=0x2A)), lease)

    rig.clock.advance(10.1)
    rig.controller.poll()

    assert rig.input.events[-1] == RawKey(0x2A, False, False)
    assert rig.outcomes(AuditKind.RELEASE)[-1] == (AuditOutcome.RELEASED, "hold_timeout")


def test_lease_expiry_releases_held_keys(rig: InputRig) -> None:
    config = dataclasses.replace(SafetyConfig(), lease_s=5.0)
    other = InputRig(config)
    other.controller.start(watchdog=False)
    lease = other.lease()
    other.controller.execute(other.intent(KeyDown(scan_code=0x2A)), lease)

    other.clock.advance(5)
    other.controller.poll()

    assert other.input.events[-1] == RawKey(0x2A, False, False)


# --- criterion 10: a dead or silent monitor fails closed --------------------------------------


def test_monitor_that_never_echoes_trips_the_stop(rig: InputRig) -> None:
    rig.monitor.echo = False
    assert rig.run(KeyTap(scan_code=0x39)).ok

    rig.clock.advance(1.1)
    rig.controller.poll()

    assert rig.controller.status().emergency_stopped
    assert rig.outcomes(AuditKind.EMERGENCY_STOP)[-1] == (
        AuditOutcome.TRIPPED,
        "monitor_unresponsive",
    )


def test_monitor_dying_revokes_the_lease(rig: InputRig) -> None:
    lease = rig.lease()
    rig.monitor.alive_flag = False
    rig.controller.poll()

    result = rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease)

    assert result.reason is Reason.MONITOR_DOWN
    assert rig.input.batches == []


# --- review findings (PR for #6) --------------------------------------------------------------


def test_losing_the_foreground_releases_held_input(rig: InputRig) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(KeyDown(scan_code=0x11)), lease)

    rig.windows.foreground = None
    rig.controller.poll()

    assert rig.input.events[-1] == RawKey(0x11, False, False)
    assert rig.outcomes(AuditKind.RELEASE)[-1] == (AuditOutcome.RELEASED, "game_not_foreground")


def test_frames_smaller_than_the_window_are_rejected_not_raised(rig: InputRig) -> None:
    rig.windows.windows[0x100].client = Rect(-1920, 696, 0, 2000)  # the window grew taller

    result = rig.run(MouseClick(at=ClientPoint(x=10, y=1200)))

    assert_rejected(rig, result.reason, Reason.FRAME_SIZE_CHANGED)


def test_sequence_holding_longer_than_the_watchdog_allows_is_rejected(rig: InputRig) -> None:
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=KeyDown(scan_code=0x11)),
            TimedStep(at_ms=25_000, action=KeyUp(scan_code=0x11)),
        )
    )

    assert_rejected(rig, rig.run(sequence).reason, Reason.HOLD_TOO_LONG)


def test_long_gap_in_a_sequence_keeps_the_lease(rig: InputRig) -> None:
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=KeyTap(scan_code=0x39)),
            TimedStep(at_ms=30_000, action=KeyTap(scan_code=0x39)),
        )
    )
    rig.clock.call_at(29.9, rig.frame)  # capture keeps running meanwhile

    result = rig.run(sequence)

    assert result.ok, result
    assert result.steps_done == 2


def test_injected_stop_key_is_not_attributed_to_the_user(rig: InputRig) -> None:
    rig.monitor.press_hotkey(injected=True)
    rig.controller.poll()

    tripped = rig.audits(AuditKind.EMERGENCY_STOP)[-1]
    assert (tripped.outcome, tripped.actor) == (AuditOutcome.TRIPPED, Actor.SYSTEM)


# --- how the last lease ended, for the status page (Issue #77) ----------------------------------


def test_a_lease_given_back_leaves_no_lease_end(rig: InputRig) -> None:
    rig.controller.release_lease(rig.lease())

    assert rig.controller.status().last_lease_end is None


def test_human_input_is_noted_as_the_lease_end_with_the_newest_frame(rig: InputRig) -> None:
    rig.lease()
    newest = rig.frame()
    rig.clock.advance(1)

    rig.monitor.human(keyboard=True, injected=False)
    rig.clock.advance(2)
    status = rig.controller.status()

    end = status.last_lease_end
    assert end is not None
    assert (end.holder, end.outcome, end.reason, end.actor) == (
        Issuer.CLAUDE,
        AuditOutcome.PAUSED,
        Reason.HUMAN_INPUT,
        Actor.USER,
    )
    assert end.frame_id == newest.frame_id
    assert status.since_lease_end_s == pytest.approx(2)


def test_a_revoking_caller_names_the_frame_it_judged(rig: InputRig) -> None:
    judged = rig.frame()
    rig.frame()  # newer, but not the one the guard saw
    lease = rig.lease()

    assert rig.controller.revoke_lease(
        Actor.SYSTEM, "target plate", reason=Reason.ENGAGED, lease=lease, frame=judged
    )

    end = rig.controller.status().last_lease_end
    assert end is not None
    assert (end.outcome, end.reason, end.detail, end.frame_id) == (
        AuditOutcome.REVOKED,
        Reason.ENGAGED,
        "target plate",
        judged.frame_id,
    )


def test_the_stop_and_expiry_are_noted_too(rig: InputRig) -> None:
    rig.lease()
    rig.controller.emergency_stop(Actor.CLAUDE, "test")
    end = rig.controller.status().last_lease_end
    assert end is not None
    assert (end.reason, end.actor) == (Reason.EMERGENCY_STOP, Actor.CLAUDE)

    rig.monitor.press_hotkey()
    rig.clock.advance(3)
    rig.lease()
    rig.clock.advance(31)
    end = rig.controller.status().last_lease_end
    assert end is not None
    assert (end.outcome, end.reason) == (AuditOutcome.EXPIRED, Reason.LEASE_EXPIRED)


def test_audit_problem_says_when_records_cannot_be_written(rig: InputRig) -> None:
    assert rig.controller.audit_problem() is None
    rig.audit.fail = True
    assert "No space left" in (rig.controller.audit_problem() or "")
    rig.audit.fail = False
    assert rig.controller.audit_problem() is None  # nothing failed to be written yet

    rig.lease()
    rig.audit.fail = True
    rig.controller.emergency_stop(Actor.CLAUDE, "a record that fails")
    rig.audit.fail = False
    assert "restarted" in (rig.controller.audit_problem() or "")


# --- the last look before a key (Issue #140) ----------------------------------------------------


def test_a_caller_may_ask_for_a_younger_frame(rig: InputRig) -> None:
    lease = rig.lease(Issuer.AGENT)
    old = rig.frame(age_s=1.0)
    rig.frame()
    key = KeyTap(scan_code=0x39)

    limited = rig.controller.execute(rig.intent(key, Issuer.AGENT, old), lease, max_frame_age_s=0.3)

    assert_rejected(rig, limited.reason, Reason.FRAME_STALE)
    assert rig.run(key, lease, Issuer.AGENT, old).ok  # without the limit nothing changed


def test_the_newest_frame_must_be_as_young(rig: InputRig) -> None:
    lease = rig.lease()
    based_on = rig.frame()
    rig.clock.advance(0.4)
    intent = rig.intent(KeyTap(scan_code=0x39), based_on=based_on)

    result = rig.controller.execute(intent, lease, max_frame_age_s=0.45)
    assert result.ok
    rig.clock.advance(0.1)
    late = rig.intent(KeyTap(scan_code=0x39), based_on=based_on)
    refused = rig.controller.execute(late, lease, max_frame_age_s=0.45)
    assert refused.reason is Reason.FRAME_STALE


def test_a_caller_cannot_ask_for_an_older_frame(rig: InputRig) -> None:
    old = rig.frame(age_s=30.5)
    rig.frame()
    intent = rig.intent(KeyTap(scan_code=0x39), based_on=old)

    result = rig.controller.execute(intent, rig.lease(), max_frame_age_s=99)

    assert_rejected(rig, result.reason, Reason.FRAME_STALE)


def test_the_last_look_can_say_no(rig: InputRig) -> None:
    intent = rig.intent(KeyTap(scan_code=0x39))

    result = rig.controller.execute(intent, rig.lease(), last_look=lambda: "the fight is over")

    assert_rejected(rig, result.reason, Reason.SITUATION_CHANGED)
    assert rig.outcomes(AuditKind.ACTION) == [(AuditOutcome.REJECTED, "situation_changed")]
    assert result.detail == "the fight is over"


def test_a_failing_last_look_sends_nothing(rig: InputRig) -> None:
    def broken() -> str | None:
        raise RuntimeError("no picture")

    result = rig.controller.execute(
        rig.intent(KeyTap(scan_code=0x39)), rig.lease(), last_look=broken
    )

    assert_rejected(rig, result.reason, Reason.SITUATION_CHANGED)
    assert "no picture" in result.detail


def test_a_last_look_that_took_long_is_checked_again(rig: InputRig) -> None:
    """The frame's age counts from the moment of sending, after the look."""

    def slow() -> str | None:
        rig.clock.advance(1)
        rig.frame()
        return None

    result = rig.controller.execute(
        rig.intent(KeyTap(scan_code=0x39)), rig.lease(), max_frame_age_s=0.3, last_look=slow
    )

    assert_rejected(rig, result.reason, Reason.FRAME_STALE)


def test_a_no_leaves_nothing_held_and_nothing_pending(rig: InputRig) -> None:
    rig.controller.execute(
        rig.intent(KeyHold(scan_code=0x10, duration_ms=50)),
        rig.lease(),
        last_look=lambda: "the fight is over",
    )

    status = rig.controller.status()
    assert (status.held_keys, status.pending_release) == (0, None)
    assert rig.outcomes(AuditKind.RELEASE) == []


@pytest.mark.parametrize("answer", [None, "the fight is over"])
def test_a_stuck_key_refuses_whatever_the_last_look_says(rig: InputRig, answer: str | None) -> None:
    """Issue #165's check comes first, and nothing is added to what waits to be released."""
    lease = rig.lease()
    assert rig.run(KeyDown(scan_code=0x11), lease).ok
    rig.input.fail = True
    assert not rig.run(KeyUp(scan_code=0x11), lease).ok
    pending = rig.controller.status().pending_release
    assert pending is not None
    batches = len(rig.input.batches)

    result = rig.controller.execute(
        rig.intent(KeyHold(scan_code=0x10, duration_ms=50)),
        lease,
        max_frame_age_s=0.3,
        last_look=lambda: answer,
    )

    assert result.reason is Reason.RELEASE_PENDING
    assert len(rig.input.batches) == batches
    after = rig.controller.status().pending_release
    assert after is not None
    assert after.keys == pending.keys
