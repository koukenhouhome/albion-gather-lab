"""A key-up that could not be sent is sent again until it goes through (Issue #165).

Only fakes: `FakeInput.fail` makes every send fail, `FakeInput.accepts` lets the first events of a
failing batch through, as `SendInput` may.
"""

import threading
from collections.abc import Callable

import pytest

from agl_contracts import (
    ActionSequence,
    Actor,
    AuditKind,
    AuditOutcome,
    ClientPoint,
    InputAudit,
    Key,
    KeyChord,
    KeyDown,
    KeyTap,
    MouseButton,
    MouseDown,
    TimedStep,
)
from agl_io.input import (
    InputOwner,
    Lease,
    LeaseDeniedError,
    RawButton,
    RawInput,
    RawKey,
    Reason,
)
from agl_io.testing import FakeMachine, FakeOwnership, InputRig

P = ClientPoint(x=10, y=20)
Q = KeyDown(scan_code=0x10)
Q_DOWN = RawKey(0x10, False, True)
Q_UP = RawKey(0x10, False, False)
W_UP = RawKey(0x11, False, False)
LEFT_UP = RawButton(MouseButton.LEFT, False)


def releases(rig: InputRig) -> list[tuple[AuditOutcome, str | None]]:
    return rig.outcomes(AuditKind.RELEASE)


def last_release(rig: InputRig) -> InputAudit:
    return rig.audits(AuditKind.RELEASE)[-1]


def recover(rig: InputRig) -> None:
    """Sending works again, and the watchdog's next turn comes."""
    rig.input.fail = False
    rig.clock.advance(0.3)
    rig.controller.poll()


def stuck(rig: InputRig) -> Lease:
    """Q is pressed, the lease goes back, and the release fails."""
    lease = rig.lease()
    assert rig.controller.execute(rig.intent(Q), lease).ok
    rig.input.fail = True
    rig.controller.release_lease(lease)
    assert rig.controller.status().pending_release is not None
    return lease


# --- criteria 1 and 3: every way of letting go recovers ------------------------------------------


def give_back(rig: InputRig, lease: Lease) -> None:
    rig.controller.release_lease(lease)


def revoke(rig: InputRig, lease: Lease) -> None:
    rig.controller.revoke_lease(Actor.USER)


def stop(rig: InputRig, lease: Lease) -> None:
    rig.controller.emergency_stop(Actor.USER)


def human(rig: InputRig, lease: Lease) -> None:
    rig.monitor.human()
    rig.controller.poll()


def lose_foreground(rig: InputRig, lease: Lease) -> None:
    rig.windows.foreground = None
    rig.controller.poll()


def hold_too_long(rig: InputRig, lease: Lease) -> None:
    rig.clock.advance(10.1)
    rig.controller.poll()


def abort(rig: InputRig, lease: Lease) -> None:
    result = rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease)
    assert (result.outcome, result.reason) == (AuditOutcome.ABORTED, Reason.SEND_FAILED)


@pytest.mark.parametrize(
    ("let_go", "reason"),
    [
        (give_back, Reason.REQUESTED),
        (revoke, Reason.REQUESTED),
        (stop, Reason.EMERGENCY_STOP),
        (human, Reason.HUMAN_INPUT),
        (lose_foreground, Reason.GAME_NOT_FOREGROUND),
        (hold_too_long, Reason.HOLD_TIMEOUT),
        (abort, Reason.SEND_FAILED),
    ],
)
def test_every_way_of_letting_go_is_retried_until_it_works(
    rig: InputRig, let_go: Callable[[InputRig, Lease], None], reason: Reason
) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(Q), lease)
    rig.input.fail = True

    let_go(rig, lease)

    assert rig.input.events == [Q_DOWN]
    status = rig.controller.status()
    assert status.held_keys == 1
    assert status.pending_release is not None
    assert status.pending_release.reason is reason
    assert releases(rig) == [(AuditOutcome.FAILED, reason)]

    recover(rig)

    assert rig.input.events == [Q_DOWN, Q_UP]
    status = rig.controller.status()
    assert (status.held_keys, status.pending_release) == (0, None)
    assert releases(rig)[-1] == (AuditOutcome.RELEASED, Reason.RELEASE_RETRIED)
    rig.clock.advance(5)
    rig.controller.poll()
    assert rig.input.events == [Q_DOWN, Q_UP]  # done: not sent again


def test_close_retries_for_a_moment() -> None:
    rig = InputRig()
    rig.controller.start(watchdog=False)
    rig.controller.execute(rig.intent(Q), rig.lease())
    rig.input.fail = True

    def works_again() -> None:
        rig.input.fail = False

    rig.clock.call_at(0.4, works_again)

    rig.controller.close()

    assert rig.input.events == [Q_DOWN, Q_UP]
    assert releases(rig) == [
        (AuditOutcome.FAILED, Reason.CLOSED),
        (AuditOutcome.RELEASED, Reason.RELEASE_RETRIED),
    ]


def test_the_watchdog_thread_retries_on_its_own() -> None:
    rig = InputRig()
    rig.controller.start()
    sent = threading.Event()
    send = rig.input.send

    def watched(events: tuple[RawInput, ...]) -> None:
        send(events)
        if Q_UP in events:
            sent.set()

    rig.input.send = watched  # type: ignore[method-assign]
    try:
        stuck(rig)
        rig.input.fail = False
        rig.clock.advance(0.3)
        assert sent.wait(5)
    finally:
        rig.controller.close()


def test_only_what_is_still_down_is_sent_again(rig: InputRig) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(Q), lease)
    rig.clock.advance(0.1)
    rig.controller.execute(rig.intent(KeyDown(scan_code=0x11)), lease)
    rig.controller.execute(rig.intent(MouseDown(at=P)), lease)
    rig.input.fail, rig.input.accepts = True, 1  # one of the three up events goes through

    rig.controller.release_lease(lease)

    assert rig.input.batches[-1] == (W_UP,)
    status = rig.controller.status()
    assert (status.held_keys, status.held_buttons) == (1, 1)
    assert releases(rig) == [
        (AuditOutcome.RELEASED, Reason.REQUESTED),
        (AuditOutcome.FAILED, Reason.REQUESTED),
    ]
    recover(rig)
    assert rig.input.batches[-1] == (Q_UP, LEFT_UP)


def test_retries_are_spaced_and_only_the_first_failure_is_recorded(rig: InputRig) -> None:
    stuck(rig)
    for _ in range(100):  # 5 s of the watchdog's 50 ms
        rig.clock.advance(0.05)
        rig.controller.poll()

    pending = rig.controller.status().pending_release
    assert pending is not None
    assert 15 <= pending.tries <= 21
    assert releases(rig) == [(AuditOutcome.FAILED, Reason.REQUESTED)]


def test_a_retry_ignores_the_foreground_and_the_stop_and_never_presses(rig: InputRig) -> None:
    stuck(rig)
    rig.windows.foreground = None
    rig.controller.emergency_stop(Actor.USER)

    recover(rig)

    assert rig.input.events == [Q_DOWN, Q_UP]
    assert rig.controller.status().emergency_stopped


# --- a press that never went through is not ours to release ---------------------------------------


def test_a_press_that_was_not_sent_is_never_released(rig: InputRig) -> None:
    lease = rig.lease()
    rig.input.fail = True

    assert rig.controller.execute(rig.intent(Q), lease).reason is Reason.SEND_FAILED

    assert rig.controller.status().pending_release is None
    recover(rig)
    assert rig.input.events == []
    assert releases(rig) == []


def test_a_chord_cut_short_releases_only_the_keys_that_went_down(rig: InputRig) -> None:
    lease = rig.lease()
    rig.input.fail, rig.input.accepts = True, 1

    rig.controller.execute(
        rig.intent(KeyChord(keys=(Key(scan_code=0x10), Key(scan_code=0x11)))), lease
    )

    assert rig.input.events == [Q_DOWN, Q_UP]  # the one release event went through


def test_a_failed_second_press_keeps_the_key_held_since_the_first(rig: InputRig) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(Q), lease)
    rig.input.fail = True

    rig.controller.execute(rig.intent(Q), lease)

    recover(rig)
    assert rig.input.events == [Q_DOWN, Q_UP]


# --- criterion 2: nothing new meanwhile -----------------------------------------------------------


def test_no_lease_while_a_release_is_pending(rig: InputRig) -> None:
    stuck(rig)

    with pytest.raises(LeaseDeniedError, match="key 0x10 still down") as denied:
        rig.lease()

    assert denied.value.reason is Reason.RELEASE_PENDING
    recover(rig)
    rig.lease()


def test_no_action_and_no_focus_with_a_lease_kept_meanwhile(rig: InputRig) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(Q), lease)
    rig.input.fail = True
    lose_foreground(rig, lease)  # releases without ending the lease
    rig.windows.foreground = 0x100
    assert rig.controller.holds_lease(lease)

    tap = rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease)
    focus = rig.controller.focus_game(lease)

    assert (tap.outcome, tap.reason) == (AuditOutcome.REJECTED, Reason.RELEASE_PENDING)
    assert (focus.outcome, focus.reason) == (AuditOutcome.REJECTED, Reason.RELEASE_PENDING)
    recover(rig)
    assert rig.controller.execute(rig.intent(KeyTap(scan_code=0x39)), lease).ok


def test_a_running_sequence_stops_when_a_release_fails(rig: InputRig) -> None:
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=Q),
            TimedStep(at_ms=500, action=KeyTap(scan_code=0x39)),
        )
    )
    lease = rig.lease()

    def lose() -> None:
        rig.input.fail = True
        lose_foreground(rig, lease)
        rig.windows.foreground = 0x100

    rig.clock.call_at(0.2, lose)

    result = rig.controller.execute(rig.intent(sequence), lease)

    assert (result.outcome, result.reason) == (AuditOutcome.ABORTED, Reason.RELEASE_PENDING)


# --- criterion 4: the user presses the same key ---------------------------------------------------


@pytest.mark.parametrize("down", [True, False], ids=["pressed", "let go"])
def test_a_key_the_user_takes_over_is_not_released_any_more(rig: InputRig, down: bool) -> None:
    stuck(rig)

    rig.monitor.human(keyboard=True, event=RawKey(0x10, False, down))
    recover(rig)

    assert rig.input.events == [Q_DOWN]  # the user's own key-up lets it go
    assert rig.controller.status().pending_release is None
    assert (last_release(rig).actor, last_release(rig).reason) == (
        Actor.USER,
        Reason.USER_TOOK_OVER,
    )


def test_the_press_that_interrupts_can_be_the_one_that_takes_over(rig: InputRig) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(Q), lease)
    rig.input.fail = True
    rig.clock.advance(0.01)

    rig.monitor.human(keyboard=True, event=Q_DOWN)
    rig.controller.poll()

    assert releases(rig) == [
        (AuditOutcome.FAILED, Reason.HUMAN_INPUT),
        (AuditOutcome.RELEASED, Reason.USER_TOOK_OVER),
    ]
    recover(rig)
    assert rig.input.events == [Q_DOWN]


def test_a_mouse_button_the_user_takes_over_is_not_released(rig: InputRig) -> None:
    lease = rig.lease()
    rig.controller.execute(rig.intent(MouseDown(at=P)), lease)
    rig.input.fail = True
    rig.controller.release_lease(lease)

    rig.monitor.human(event=RawButton(MouseButton.LEFT, True))
    recover(rig)

    assert LEFT_UP not in rig.input.events
    assert rig.controller.status().held_buttons == 0


@pytest.mark.parametrize(
    ("event", "injected"),
    [
        (RawKey(0x11, False, True), False),
        (RawKey(0x10, True, True), False),
        (Q_DOWN, True),
        (None, False),
    ],
    ids=["another key", "its extended twin", "injected by a program", "mouse move"],
)
def test_other_input_does_not_take_the_key_over(
    rig: InputRig, event: RawKey | None, injected: bool
) -> None:
    stuck(rig)

    rig.monitor.human(keyboard=True, injected=injected, event=event)
    recover(rig)

    assert rig.input.events == [Q_DOWN, Q_UP]


def test_an_event_from_before_our_press_does_not_take_the_key_over(rig: InputRig) -> None:
    """The user let go of Q just before we pressed it, and the signal is only read now."""
    lease = rig.lease()
    rig.controller.execute(rig.intent(Q), lease)
    rig.input.fail = True

    rig.clock._now -= 1_000_000  # pyright: ignore[reportPrivateUsage] - stamped 1 ms before it
    rig.monitor.human(keyboard=True, event=Q_UP)
    rig.clock.advance(0.002)
    rig.controller.poll()

    assert rig.controller.status().pending_release is not None


# --- criterion 5: it keeps failing ----------------------------------------------------------------


def test_failing_for_10_s_trips_the_stop_once_and_goes_on_trying(rig: InputRig) -> None:
    stuck(rig)
    rig.clock.advance(9.9)
    rig.controller.poll()
    assert not rig.controller.status().emergency_stopped

    rig.clock.advance(0.2)
    rig.controller.poll()

    status = rig.controller.status()
    assert status.emergency_stopped
    assert str(status.stop_cause) == "system/release_failed"
    assert not status.stop_consent_clearable
    assert "key 0x10" in rig.audits(AuditKind.EMERGENCY_STOP)[-1].detail

    # The user's Pause clears the stop and it does not trip again, but there is still no input.
    rig.monitor.press_hotkey()
    rig.clock.advance(3)
    assert not rig.controller.status().emergency_stopped
    with pytest.raises(LeaseDeniedError) as denied:
        rig.lease()
    assert denied.value.reason is Reason.RELEASE_PENDING

    recover(rig)
    assert rig.input.events == [Q_DOWN, Q_UP]


def test_the_timeout_makes_a_consent_clearable_stop_need_the_key(rig: InputRig) -> None:
    stuck(rig)
    rig.controller.emergency_stop(Actor.CLAUDE, "test")
    assert rig.controller.status().stop_consent_clearable

    rig.clock.advance(10)

    assert not rig.controller.status().stop_consent_clearable


# --- criteria 7 and 8: start after a crash, close while stuck ------------------------------------

WORKBENCH = InputOwner(1111, "agl_workbench")
TRIAL = InputOwner(2222, "agl_io")


def test_the_release_after_a_crash_is_retried_too() -> None:
    machine = FakeMachine(marker=WORKBENCH)  # the last owner died
    rig = InputRig(ownership=FakeOwnership(machine, TRIAL))
    rig.input.down = [Q_DOWN]
    rig.input.fail = True

    rig.controller.start(watchdog=False)

    assert releases(rig) == [(AuditOutcome.FAILED, Reason.PREVIOUS_OWNER_CRASHED)]
    assert rig.controller.status().held_keys == 1
    recover(rig)
    assert rig.input.events == [Q_UP]
    assert "pid 1111 (agl_workbench) did not exit cleanly" in last_release(rig).detail
    rig.controller.close()
    assert machine.marker is None


def test_closing_with_a_key_stuck_ends_and_leaves_it_to_the_next_start() -> None:
    machine = FakeMachine()
    first = InputRig(ownership=FakeOwnership(machine, WORKBENCH))
    first.controller.start(watchdog=False)
    first.controller.execute(first.intent(Q), first.lease())
    first.input.fail = True
    before = first.clock.now_ns()

    first.controller.close()

    assert (first.clock.now_ns() - before) / 1e9 == pytest.approx(1.0)
    assert (last_release(first).outcome, last_release(first).reason) == (
        AuditOutcome.FAILED,
        Reason.CLOSED,
    )
    assert "closed with key 0x10 still down" in last_release(first).detail
    assert not first.monitor.alive
    assert (machine.owner, machine.marker) == (None, WORKBENCH)
    first.input.fail = False
    first.clock.advance(5)
    first.controller.status()  # a closed controller owns no input: it sends nothing any more
    assert first.input.events == [Q_DOWN]

    second = InputRig(ownership=FakeOwnership(machine, TRIAL))
    second.input.down = [Q_DOWN]
    second.controller.start(watchdog=False)

    assert second.input.events == [Q_UP]
    second.controller.close()
    assert machine.marker is None


def test_the_user_can_take_the_key_over_while_closing() -> None:
    rig = InputRig()
    rig.controller.start(watchdog=False)
    rig.controller.execute(rig.intent(Q), rig.lease())
    rig.input.fail = True
    rig.clock.call_at(0.1, lambda: rig.monitor.human(keyboard=True, event=Q_DOWN))

    rig.controller.close()

    assert last_release(rig).reason == Reason.USER_TOOK_OVER
    assert rig.input.events == [Q_DOWN]
