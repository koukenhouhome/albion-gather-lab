"""One input controller per machine (Issue #29, ADR 0013), with fakes for the processes.

`FakeMachine` stands for the named mutex and the marker file several processes share; each
`FakeOwnership` is one process. The real mutex is tested in `test_input_ownership_win32.py`.
"""

import os

import pytest

from agl_contracts import Actor, AuditKind, AuditOutcome, MouseButton
from agl_io.input import InputOwnedError, InputOwner, RawButton, RawKey, Reason
from agl_io.testing import FakeMachine, FakeOwnership, InputRig

WORKBENCH = InputOwner(1111, "agl_workbench")
TRIAL = InputOwner(2222, "agl_io")


def started(machine: FakeMachine, me: InputOwner) -> tuple[InputRig, FakeOwnership]:
    ownership = FakeOwnership(machine, me)
    rig = InputRig(ownership=ownership)
    rig.controller.start(watchdog=False)
    return rig, ownership


def test_a_second_process_cannot_start_a_controller_and_is_told_who_owns_input() -> None:
    machine = FakeMachine()
    first, _ = started(machine, WORKBENCH)
    second = InputRig(ownership=FakeOwnership(machine, TRIAL))

    with pytest.raises(InputOwnedError, match=r"pid 1111 \(agl_workbench\)") as raised:
        second.controller.start(watchdog=False)

    assert raised.value.owner == WORKBENCH
    assert second.monitor.listener is None  # nothing of the second controller runs
    assert machine.owner == WORKBENCH
    first.controller.close()


def test_the_refused_controller_closes_without_freeing_the_owner() -> None:
    machine = FakeMachine()
    first, _ = started(machine, WORKBENCH)
    second = InputRig(ownership=FakeOwnership(machine, TRIAL))
    with pytest.raises(InputOwnedError):
        second.controller.start(watchdog=False)

    second.controller.close()

    assert machine.owner == WORKBENCH
    first.controller.close()


def test_input_is_free_again_once_the_owner_closes() -> None:
    machine = FakeMachine()
    first, _ = started(machine, WORKBENCH)
    first.controller.close()

    second, _ = started(machine, TRIAL)

    assert machine.owner == TRIAL
    assert second.audits(AuditKind.RELEASE) == []  # a clean hand-over releases nothing
    second.controller.close()


def test_after_a_crash_the_next_owner_releases_what_was_left_down() -> None:
    machine = FakeMachine()
    first, ownership = started(machine, WORKBENCH)
    ownership.die()  # killed: Windows frees the mutex, the marker stays
    rig = InputRig(ownership=FakeOwnership(machine, TRIAL))
    rig.input.down = [RawKey(0x11, False, True), RawButton(MouseButton.LEFT, True)]

    rig.controller.start(watchdog=False)

    assert rig.input.batches == [(RawKey(0x11, False, False), RawButton(MouseButton.LEFT, False))]
    [record] = rig.audits(AuditKind.RELEASE)
    assert (record.outcome, record.reason) == (
        AuditOutcome.RELEASED,
        Reason.PREVIOUS_OWNER_CRASHED.value,
    )
    assert "pid 1111 (agl_workbench) did not exit cleanly" in record.detail
    assert "key 0x11" in record.detail
    assert "left button" in record.detail
    rig.controller.close()
    first.controller.close()


def test_after_a_crash_with_nothing_down_the_release_record_says_so() -> None:
    machine = FakeMachine()
    _, ownership = started(machine, WORKBENCH)
    ownership.die()

    rig, _ = started(machine, TRIAL)

    assert rig.input.batches == []
    [record] = rig.audits(AuditKind.RELEASE)
    assert record.detail.endswith("nothing was down")
    rig.controller.close()


def test_every_audit_record_names_this_process(rig: InputRig) -> None:
    rig.lease()
    rig.controller.emergency_stop(Actor.USER)

    assert rig.audits()
    assert {record.pid for record in rig.audits()} == {os.getpid()}
