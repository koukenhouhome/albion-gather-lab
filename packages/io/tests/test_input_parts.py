"""The controller's parts on their own: plan, rate limits, frame comparison, audit log."""

import datetime
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from agl_contracts import (
    ActionSequence,
    Actor,
    AuditKind,
    AuditOutcome,
    ClientPoint,
    FrameRef,
    InputAudit,
    KeyTap,
    MouseClick,
    MouseDrag,
    MouseHold,
    TimedStep,
    Timestamp,
    read_jsonl,
)
from agl_io.input import AuditLog, MonotonicClock, PinnedFrames, default_audit_dir, region_change
from agl_io.input.plan import Click, Move, Press, Release, plan, step_count
from agl_io.input.rate import HardRateCap, TokenBucket
from agl_io.testing import GEOMETRY, FakeFrameSource, InputRig, make_frame

S = 1_000_000_000
P = ClientPoint(x=10, y=20)

# --- plan -----------------------------------------------------------------------------------


def test_sequence_ops_are_ordered_by_time_and_marked_per_step() -> None:
    sequence = ActionSequence(
        steps=(
            TimedStep(at_ms=0, action=MouseDrag(start=P, end=P.offset(10, 0), duration_ms=20)),
            TimedStep(at_ms=5, action=MouseClick(at=P)),
        )
    )

    ops = plan(sequence)

    assert [(op.offset_ns // 1_000_000, op.step, op.first, type(op.kind)) for op in ops] == [
        (0, 0, True, Press),
        (5, 1, True, Click),
        (10, 0, False, Move),
        (20, 0, False, Move),
        (20, 0, False, Release),
    ]
    assert step_count(sequence) == 2
    assert step_count(KeyTap(scan_code=1)) == 1


# --- rate -----------------------------------------------------------------------------------


def test_bucket_takes_all_or_nothing_and_refills_to_capacity() -> None:
    bucket = TokenBucket(rate_per_s=10, capacity=20, now_ns=0)

    assert not bucket.take(21, 0)
    assert bucket.take(20, 0)
    assert not bucket.take(1, 0)
    assert bucket.available(S // 2) == pytest.approx(5)
    assert bucket.available(100 * S) == 20


def test_hard_cap_counts_any_one_second_window() -> None:
    cap = HardRateCap()
    for i in range(30):
        cap.record(i * 10_000_000)  # 30 actions in 0.3 s

    assert not cap.admits([S - 1], S - 1)  # still inside the first action's second
    assert cap.admits([S], S)  # the first one dropped out of the window


# --- frames ---------------------------------------------------------------------------------


def test_region_change_is_mean_absolute_grey_difference_around_the_point() -> None:
    before = np.zeros((1080, 1920, 4), dtype=np.uint8)
    after = before.copy()
    after[0:20, 0:34, :3] = 255  # top-left 20x34 white; the 48x48 window at (10, 20) is clipped

    change = region_change(
        make_frame(1, 0, GEOMETRY, before), make_frame(2, 0, GEOMETRY, after), P, 48
    )

    # The window is x 0..34, y 0..44 after clipping: 20 of its 44 rows turned white.
    assert change == pytest.approx(255 * 20 / 44, rel=1e-4)


def test_pinned_frames_outlive_the_single_slot_source() -> None:
    source = FakeFrameSource()
    frames = PinnedFrames(source, capacity=2)
    first, second, third = (make_frame(i, 0, GEOMETRY) for i in (1, 2, 3))
    ref = frames.pin(first)
    frames.pin(second)

    assert frames.frame(ref) is first
    frames.pin(third)
    assert frames.frame(ref) is None  # oldest pin dropped
    assert frames.frame(second.meta.ref) is second


# --- clock ----------------------------------------------------------------------------------


def test_monotonic_clock_wakes_early_when_told() -> None:
    clock = MonotonicClock()
    wake = threading.Event()
    wake.set()
    start = clock.now_ns()

    clock.sleep_until(start + 5 * S, wake)

    assert clock.now_ns() - start < S


def test_monotonic_clock_waits_to_the_millisecond() -> None:
    clock = MonotonicClock()
    deadline = clock.now_ns() + 20_000_000

    clock.sleep_until(deadline, threading.Event())

    late_ms = (clock.now_ns() - deadline) / 1e6
    assert 0 <= late_ms < 5


# --- audit log (criterion 6) ----------------------------------------------------------------


def _record(n: int) -> InputAudit:
    return InputAudit(
        audit_id=f"a{n}",
        ts=Timestamp(monotonic_ns=n, session_ns=0),
        kind=AuditKind.ACTION,
        outcome=AuditOutcome.EXECUTED,
        actor=Actor.CLAUDE,
    )


def test_audit_log_only_appends(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit")
    log.append(_record(1))
    (path,) = (tmp_path / "audit").iterdir()
    first = path.read_bytes()

    AuditLog(tmp_path / "audit").append(_record(2))  # a second writer, e.g. after a restart

    data = path.read_bytes()
    assert data.startswith(first)
    assert read_jsonl(path) == [_record(1), _record(2)]
    assert path.name.startswith("input-")
    assert path.suffix == ".jsonl"
    assert json.loads(data.splitlines()[1])["record_type"] == "input_audit"


def test_audit_log_refuses_to_append_after_a_cut_off_line(tmp_path: Path) -> None:
    """Issue #50 criterion 1: the next record is never glued onto an incomplete last line."""
    log = AuditLog(tmp_path / "audit")
    log.append(_record(1))
    (path,) = (tmp_path / "audit").iterdir()
    with path.open("ab") as file:  # a write cut off part-way, e.g. on a full disk
        file.write(b'{"record_type": "inp')
    torn = path.read_bytes()

    with pytest.raises(OSError, match="incomplete line"):
        log.check()
    with pytest.raises(OSError, match="incomplete line"):
        log.append(_record(2))
    assert path.read_bytes() == torn  # nothing was added

    path.write_bytes(torn[: torn.rindex(b"\n") + 1])  # the repair the error message describes
    log.check()
    log.append(_record(2))
    assert read_jsonl(path) == [_record(1), _record(2)]


def test_audit_log_check_accepts_a_missing_empty_or_complete_file(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit")
    log.check()  # no directory, no file yet: both are created, the file is empty
    path = log.path_for(datetime.date.today())
    assert path.read_bytes() == b""
    log.check()
    log.append(_record(1))
    log.check()
    assert read_jsonl(path) == [_record(1)]


def test_audit_log_check_refuses_a_file_it_cannot_append_to(tmp_path: Path) -> None:
    """Codex review of #50: a complete but read-only file must stop input before it is sent."""
    log = AuditLog(tmp_path / "audit")
    log.append(_record(1))
    path = log.path_for(datetime.date.today())
    path.chmod(0o444)
    try:
        with pytest.raises(PermissionError):
            log.check()
    finally:
        path.chmod(0o644)


def test_audit_dir_comes_from_the_data_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGL_DATA_ROOT", "data-root")
    assert default_audit_dir() == Path("data-root") / "audit"

    monkeypatch.delenv("AGL_DATA_ROOT")
    with pytest.raises(RuntimeError, match="AGL_DATA_ROOT"):
        default_audit_dir()


def test_controller_audit_names_issuer_frames_and_result() -> None:
    rig = InputRig()
    rig.controller.start(watchdog=False)
    before = rig.frames.latest()
    assert before is not None

    result = rig.run(MouseClick(at=P))
    rejected = rig.run(MouseClick(at=ClientPoint(x=-1, y=0)))

    action = rig.audits(AuditKind.ACTION)
    assert [(r.outcome, r.reason) for r in action] == [
        (AuditOutcome.EXECUTED, None),
        (AuditOutcome.REJECTED, "outside_client_area"),
    ]
    executed = action[0]
    assert executed.intent is not None
    assert executed.intent.issuer.value == executed.actor.value == "claude"
    assert executed.intent.based_on == rig.based_on
    assert executed.before == before.meta.ref == result.before
    assert executed.steps_done == 1
    assert rejected.before is None
    assert [r.kind for r in rig.audit.records][:1] == [AuditKind.LEASE]  # the grant comes first


def test_audit_after_frame_is_the_first_one_captured_after_the_action() -> None:

    rig = InputRig()
    rig.controller.start(watchdog=False)
    refs: list[FrameRef] = []
    rig.clock.call_at(0.1, lambda: refs.append(rig.frame()))

    result = rig.run(MouseHold(at=P, duration_ms=200))

    assert result.ok
    assert result.after == refs[0]
    assert rig.audits(AuditKind.ACTION)[-1].after == refs[0]
