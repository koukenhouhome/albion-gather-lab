"""Every basic action, timed sequences and coordinates (Issue #6 criteria 1, 2, 3).

All against fakes: the recorded batches are what would have gone to `SendInput`.
"""

from agl_contracts import (
    ActionSequence,
    AuditOutcome,
    ClientPoint,
    Key,
    KeyChord,
    KeyDown,
    KeyHold,
    KeyTap,
    KeyUp,
    MouseButton,
    MouseClick,
    MouseDown,
    MouseDrag,
    MouseHold,
    MouseMove,
    MouseUp,
    MouseWheel,
    ScreenPoint,
    TimedStep,
)
from agl_io.input import RawButton, RawKey, RawMove, RawWheel, Reason
from agl_io.testing import InputRig

P = ClientPoint(x=10, y=20)
SCREEN_P = ScreenPoint(x=-1910, y=716)  # P on kou-01's left monitor (criterion 3)
LEFT_DOWN, LEFT_UP = RawButton(MouseButton.LEFT, True), RawButton(MouseButton.LEFT, False)


def test_click_moves_then_presses_and_releases_in_one_batch(rig: InputRig) -> None:
    result = rig.run(MouseClick(at=P))

    assert result.ok, result
    assert rig.input.batches == [(RawMove(SCREEN_P),), (LEFT_DOWN, LEFT_UP)]


def test_right_click(rig: InputRig) -> None:
    rig.run(MouseClick(at=P, button=MouseButton.RIGHT))

    assert rig.input.batches[-1] == (
        RawButton(MouseButton.RIGHT, True),
        RawButton(MouseButton.RIGHT, False),
    )


def test_move(rig: InputRig) -> None:
    assert rig.run(MouseMove(to=ClientPoint(x=0, y=0))).ok
    assert rig.input.events == [RawMove(ScreenPoint(x=-1920, y=696))]


def test_wheel(rig: InputRig) -> None:
    assert rig.run(MouseWheel(at=P, clicks=-3)).ok
    assert rig.input.events == [RawMove(SCREEN_P), RawWheel(-3, False)]


def test_mouse_down_then_up_across_two_actions(rig: InputRig) -> None:
    lease = rig.lease()
    assert rig.controller.execute(rig.intent(MouseDown(at=P)), lease).ok
    assert rig.controller.status().held_buttons == 1

    assert rig.controller.execute(rig.intent(MouseUp()), lease).ok

    assert rig.input.events == [RawMove(SCREEN_P), LEFT_DOWN, LEFT_UP]
    assert rig.controller.status().held_buttons == 0


def test_drag_is_press_even_moves_release(rig: InputRig) -> None:
    start = rig.clock.now_ns()
    result = rig.run(MouseDrag(start=P, end=P.offset(100, 50), duration_ms=40))

    assert result.ok
    events = rig.input.events
    assert events[:2] == [RawMove(SCREEN_P), LEFT_DOWN]
    moves = [e.to for e in events[2:-1] if isinstance(e, RawMove)]
    assert moves[-1] == SCREEN_P.offset(100, 50)
    assert moves == [SCREEN_P.offset(25, 12), SCREEN_P.offset(50, 25), *moves[2:]]
    assert events[-1] == LEFT_UP
    # Evenly timed, deterministic, no jitter: the release lands exactly 40 ms after the start.
    assert rig.clock.now_ns() - start == 40_000_000


def test_mouse_hold_keeps_the_button_down_for_its_duration(rig: InputRig) -> None:
    start = rig.clock.now_ns()
    assert rig.run(MouseHold(at=P, duration_ms=750)).ok

    # The release needs no second move: the cursor is already there.
    assert rig.input.events == [RawMove(SCREEN_P), LEFT_DOWN, LEFT_UP]
    assert rig.clock.now_ns() - start == 750_000_000


def test_keys_are_sent_as_scan_codes(rig: InputRig) -> None:
    lease = rig.lease()
    for action in (
        KeyTap(scan_code=0x39),
        KeyDown(scan_code=0x48, extended=True),
        KeyUp(scan_code=0x48, extended=True),
        KeyHold(scan_code=0x11, duration_ms=300),
    ):
        assert rig.controller.execute(rig.intent(action), lease).ok

    assert rig.input.events == [
        RawKey(0x39, False, True),
        RawKey(0x39, False, False),
        RawKey(0x48, True, True),
        RawKey(0x48, True, False),
        RawKey(0x11, False, True),
        RawKey(0x11, False, False),
    ]


def test_chord_presses_in_order_and_releases_in_reverse(rig: InputRig) -> None:
    ctrl, shift, s = Key(scan_code=0x1D), Key(scan_code=0x2A), Key(scan_code=0x1F)

    assert rig.run(KeyChord(keys=(ctrl, shift, s))).ok

    assert rig.input.batches == [
        (
            RawKey(0x1D, False, True),
            RawKey(0x2A, False, True),
            RawKey(0x1F, False, True),
            RawKey(0x1F, False, False),
            RawKey(0x2A, False, False),
            RawKey(0x1D, False, False),
        )
    ]


def test_sequence_runs_each_step_at_its_time(rig: InputRig) -> None:
    start = rig.clock.now_ns()
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=KeyDown(scan_code=0x11)),
            TimedStep(at_ms=500, action=KeyUp(scan_code=0x11)),
            TimedStep(at_ms=600, action=KeyTap(scan_code=0x39)),
        )
    )

    result = rig.run(sequence)

    assert result.ok
    assert result.steps_done == 3
    assert [(t - start) // 1_000_000 for t in rig.input.sent_ns] == [0, 500, 600]


def test_sequence_with_an_unpaired_key_up_is_rejected_before_sending(rig: InputRig) -> None:
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=KeyTap(scan_code=0x39)),
            TimedStep(at_ms=10, action=KeyUp(scan_code=0x11)),
        )
    )

    result = rig.run(sequence)

    assert (result.outcome, result.reason) == (AuditOutcome.REJECTED, Reason.NOT_HELD)
    assert rig.input.batches == []


def test_geometry_is_read_fresh_before_every_send(rig: InputRig) -> None:
    lease = rig.lease()
    assert rig.controller.execute(rig.intent(MouseClick(at=P)), lease).ok

    rig.move_window(dx=1920 + 100, dy=-696 + 40)  # the window moved to the primary monitor
    rig.based_on = rig.frame()
    assert rig.controller.execute(rig.intent(MouseClick(at=P)), lease).ok

    moves = [e for e in rig.input.events if isinstance(e, RawMove)]
    assert moves == [RawMove(SCREEN_P), RawMove(ScreenPoint(x=110, y=60))]


def test_geometry_change_during_a_sequence_is_picked_up(rig: InputRig) -> None:
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=MouseMove(to=P)),
            TimedStep(at_ms=100, action=MouseMove(to=P)),
        )
    )
    rig.clock.call_at(0.05, lambda: rig.move_window(dx=5, dy=7))

    assert rig.run(sequence).ok

    assert rig.input.events == [RawMove(SCREEN_P), RawMove(SCREEN_P.offset(5, 7))]


def test_cursor_not_landing_on_target_aborts_before_pressing(rig: InputRig) -> None:
    rig.input.cursor_drift = (1, 0)

    result = rig.run(MouseClick(at=P))

    assert (result.outcome, result.reason) == (AuditOutcome.ABORTED, Reason.CURSOR_MISMATCH)
    assert rig.input.events == [RawMove(SCREEN_P)]  # no button went down
    assert "before the move" in result.detail


def test_click_waits_for_a_queued_move_to_reach_the_target(rig: InputRig) -> None:
    # First trial on kou-01: reading the cursor right after SendInput still saw the old
    # position. The move is only queued; the controller polls until it lands.
    rig.input.cursor_lag_reads = 5
    start = rig.clock.now_ns()

    result = rig.run(MouseClick(at=P))

    assert result.ok, result
    assert rig.input.batches == [(RawMove(SCREEN_P),), (LEFT_DOWN, LEFT_UP)]
    assert rig.clock.now_ns() - start == 5_000_000  # five 1 ms polls


def test_cursor_that_never_arrives_aborts_after_the_settle_time(rig: InputRig) -> None:
    rig.input.cursor_lag_reads = 1000
    start = rig.clock.now_ns()

    result = rig.run(MouseClick(at=P))

    assert result.reason is Reason.CURSOR_MISMATCH
    assert rig.clock.now_ns() - start == 100_000_000
    assert rig.input.events == [RawMove(SCREEN_P)]


def test_no_move_is_sent_when_the_cursor_is_already_on_target(rig: InputRig) -> None:
    rig.input.cursor = SCREEN_P

    assert rig.run(MouseClick(at=P)).ok

    assert rig.input.batches == [(LEFT_DOWN, LEFT_UP)]
