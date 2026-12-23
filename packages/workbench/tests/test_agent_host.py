"""The agent as a hosted task sharing the workbench's controller with Claude (Issue #29, ADR 0013).

The task runs on a real thread, as it will; the test thread plays the user (stop key, mouse) and
Claude. Everything else is fakes: `FakeInput` records what would be sent.
"""

import os
import threading
from collections.abc import Callable, Iterator

import pytest

from agl_contracts import (
    ActionIntent,
    Actor,
    AuditKind,
    AuditOutcome,
    FrameRef,
    Issuer,
    KeyDown,
    KeyTap,
    Timestamp,
)
from agl_io.input import LeaseDeniedError, RawKey, Reason
from agl_workbench.agent_host import AgentBusyError, AgentOutcome, AgentPort
from agl_workbench.testing import WorkbenchRig

WAIT_S = 5.0


class Task:
    """A task whose body the test writes; `holding` is set once it holds the lease."""

    name = "test-task"

    def __init__(self, body: Callable[[Task, AgentPort], None]) -> None:
        self.body = body
        self.holding = threading.Event()

    def run(self, port: AgentPort) -> None:
        self.body(self, port)


def take_and_wait(task: Task, port: AgentPort) -> None:
    """Take the lease, say so, and wait (keeping it) until something ends the task."""
    port.take_input()
    task.holding.set()
    while True:
        port.wait(0.02)


@pytest.fixture
def ready(rig: WorkbenchRig) -> Iterator[WorkbenchRig]:
    """Game in front, the stop cleared by the user's key, quiet long enough for a lease."""
    rig.workbench.start()
    rig.see_game()
    rig.monitor.press_hotkey()
    rig.clock.advance(3)
    rig.push()
    yield rig
    rig.workbench.close()


def held(rig: WorkbenchRig, body: Callable[[Task, AgentPort], None] = take_and_wait) -> Task:
    task = Task(body)
    rig.workbench.agent.start(task)
    assert task.holding.wait(WAIT_S), rig.workbench.agent.status()
    return task


def intent(rig: WorkbenchRig, action: KeyDown | KeyTap) -> ActionIntent:
    snapshot = rig.workbench.get_state().snapshot  # pins the frame the agent decides on
    assert snapshot.frame is not None
    now = rig.clock.now_ns()
    return ActionIntent(
        intent_id=f"agent-{now}",
        ts=Timestamp(monotonic_ns=now, session_ns=0),
        issuer=Issuer.AGENT,
        based_on=FrameRef(frame_id=snapshot.frame.frame_id),
        action=action,
    )


def test_one_lease_on_the_machine_claude_is_refused_while_the_agent_holds_it(
    ready: WorkbenchRig,
) -> None:
    held(ready)

    with pytest.raises(LeaseDeniedError) as refused:
        ready.workbench.acquire_input()

    assert refused.value.reason is Reason.LEASE_HELD
    assert "agent" in str(refused.value)
    run = ready.workbench.agent.stop(Actor.CLAUDE, "Claude takes over")
    assert run is not None
    assert run.outcome is AgentOutcome.STOPPED
    ready.workbench.acquire_input()  # free once the agent is stopped


def test_one_stop_key_stops_the_agent_and_claude_alike(ready: WorkbenchRig) -> None:
    held(ready)

    ready.monitor.press_hotkey()
    ready.controller.poll()
    run = ready.workbench.agent.join(WAIT_S)

    assert run is not None
    assert (run.outcome, run.reason) == (AgentOutcome.LOST_INPUT, Reason.EMERGENCY_STOP.value)
    assert ready.controller.status().emergency_stopped
    with pytest.raises(LeaseDeniedError) as refused:
        ready.workbench.acquire_input()
    assert refused.value.reason is Reason.EMERGENCY_STOP


def test_clearing_the_stop_does_not_resume_the_agent(ready: WorkbenchRig) -> None:
    held(ready)
    ready.monitor.press_hotkey()
    ready.controller.poll()
    ready.workbench.agent.join(WAIT_S)

    ready.monitor.press_hotkey()  # the user clears the stop
    ready.controller.poll()
    ready.clock.advance(3)

    run = ready.workbench.agent.status()
    assert run is not None
    assert run.outcome is AgentOutcome.LOST_INPUT
    assert not ready.controller.status().emergency_stopped
    assert ready.controller.status().lease_holder is None  # nobody took input back


def move_mouse(rig: WorkbenchRig) -> None:
    rig.monitor.human()


def revoke(rig: WorkbenchRig) -> None:
    rig.controller.revoke_lease(Actor.USER, "mine now")


@pytest.mark.parametrize(
    ("cut", "reason"),
    [(move_mouse, Reason.HUMAN_INPUT), (revoke, Reason.REQUESTED)],
    ids=["human-input", "revoked"],
)
def test_any_lease_loss_ends_the_task(
    ready: WorkbenchRig, cut: Callable[[WorkbenchRig], object], reason: Reason
) -> None:
    held(ready)

    cut(ready)
    ready.controller.poll()
    run = ready.workbench.agent.join(WAIT_S)

    assert run is not None
    assert (run.outcome, run.reason) == (AgentOutcome.LOST_INPUT, reason.value)


def test_a_crashing_task_releases_its_keys_and_lease_and_leaves_the_stop_alone(
    ready: WorkbenchRig,
) -> None:
    def press_and_crash(task: Task, port: AgentPort) -> None:
        port.take_input()
        result = port.execute(intent(ready, KeyDown(scan_code=0x11)))
        assert result.ok, result
        raise RuntimeError("a bug in a rule")

    task = Task(press_and_crash)
    ready.workbench.agent.start(task)
    run = ready.workbench.agent.join(WAIT_S)

    assert run is not None
    assert run.outcome is AgentOutcome.CRASHED
    assert run.detail == "RuntimeError: a bug in a rule"
    assert ready.input.events[-1] == RawKey(0x11, False, False)  # W is up again
    assert ready.controller.status().lease_holder is None
    assert not ready.controller.status().emergency_stopped
    lease_end = [r for r in ready.audit.records if r.kind is AuditKind.LEASE][-1]
    assert (lease_end.outcome, lease_end.actor) == (AuditOutcome.RELEASED, Actor.AGENT)


def test_the_audit_says_which_party_and_which_process_sent_the_input(ready: WorkbenchRig) -> None:
    def tap_once(task: Task, port: AgentPort) -> None:
        port.take_input()
        assert port.execute(intent(ready, KeyTap(scan_code=0x11))).ok
        port.give_back()

    ready.workbench.agent.start(Task(tap_once))
    run = ready.workbench.agent.join(WAIT_S)

    assert run is not None
    assert run.outcome is AgentOutcome.FINISHED
    [action] = [r for r in ready.audit.records if r.kind is AuditKind.ACTION]
    assert action.actor is Actor.AGENT
    assert action.intent is not None
    assert action.intent.issuer is Issuer.AGENT
    assert action.pid == os.getpid()


def test_one_task_at_a_time(ready: WorkbenchRig) -> None:
    held(ready)

    with pytest.raises(AgentBusyError):
        ready.workbench.agent.start(Task(take_and_wait))


def test_closing_the_workbench_stops_the_agent(rig: WorkbenchRig) -> None:
    rig.workbench.start()
    rig.see_game()
    rig.monitor.press_hotkey()
    rig.clock.advance(3)
    held(rig)

    rig.workbench.close()

    run = rig.workbench.agent.status()
    assert run is not None
    assert run.outcome is AgentOutcome.STOPPED
    assert rig.controller.status().lease_holder is None


def test_a_task_that_cannot_get_the_lease_ends_with_the_reason(rig: WorkbenchRig) -> None:
    rig.workbench.start()  # starts with the emergency stop on

    def take(task: Task, port: AgentPort) -> None:
        port.take_input()

    rig.workbench.agent.start(Task(take))
    run = rig.workbench.agent.join(WAIT_S)

    assert run is not None
    assert (run.outcome, run.reason) == (AgentOutcome.DENIED, Reason.EMERGENCY_STOP.value)
    rig.workbench.close()
