"""The agent as a task hosted by the workbench (Issue #29, ADR 0013).

The agent runs inside the workbench process and shares its one `InputController` with Claude, so
there is one emergency stop, one input lease and one audit log on the machine. `AgentHost` runs
at most one `AgentTask` at a time, on a thread of its own. The task never sees the controller or
a `Lease`: it gets an `AgentPort`, which takes the lease as `agent`, passes intents on, and ends
the task once input is gone.

Losing the lease ends the task (decision 2): whenever the lease is gone and the agent did not
give it back itself (the emergency stop, human input, the target check, expiry, a revocation),
the next call on the port raises `AgentLostInput`. Nothing resumes the task, not even clearing
the stop; someone has to start it again. Industry practice for safety stops: after a stop a
machine restarts only when a person says so.

Stopping (`stop`) revokes the lease first, so held keys are released and a running action is cut
short at once, then asks the task to end and waits for its thread. A task that crashes ends the
same way: its lease is given back, which releases everything held; the emergency stop is never
touched. The agent's decision records, `hand_back` when input is lost included, are the task's
own business (Issue #89).

Entry points (the web page, the MCP tools `start_agent` and `stop_agent`) and the real task
(`agl_workbench.agent_task`) came with Issue #89; this module is the host they call. The
workbench's guard watches the running task's lease (`lease`) as it watches Claude's.
"""

import contextlib
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final, Protocol

from agl_contracts import ActionIntent, Actor, Issuer
from agl_io.input import (
    ExecutionResult,
    FocusResult,
    InputController,
    Lease,
    LeaseDeniedError,
    Reason,
)

WAIT_SLICE_S: Final = 0.05
"""How often `AgentPort.wait` looks at the stop request and renews the lease."""
STOP_TIMEOUT_S: Final = 5.0
"""How long `AgentHost.stop` waits for the task's thread (its lease is already gone)."""


class AgentStopping(Exception):  # noqa: N818 - control flow, not an error
    """Someone asked the task to stop; raised by the port so the task unwinds."""


class AgentLostInput(Exception):  # noqa: N818 - control flow, not an error
    """The lease is gone and the agent did not give it back: the task must end."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


class AgentBusyError(RuntimeError):
    """A task is already running; stop it first."""


class AgentTask(Protocol):
    """What the workbench hosts: the rule agent (Issue #89), or a fake in tests."""

    @property
    def name(self) -> str: ...

    def run(self, port: AgentPort) -> None:
        """Run until done. Return to finish; let the port's exceptions propagate."""
        ...


class AgentPort:
    """The agent's only way to input: the workbench's controller, as issuer `agent`."""

    def __init__(self, controller: InputController) -> None:
        self._controller = controller
        self._lease: Lease | None = None
        self._lock = threading.Lock()
        """Held while the lease is taken or given back, so `revoke` sees the lease just taken."""
        self._stop = threading.Event()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    @property
    def lease(self) -> Lease | None:
        """The agent's lease as last taken, held or not; the workbench's guard watches it."""
        with self._lock:
            return self._lease

    def take_input(self, duration_s: float | None = None) -> None:
        """Take the input lease for the agent. Raises `LeaseDeniedError` saying why not (Claude
        holds it, the stop is on, ...) or `AgentStopping`."""
        with self._lock:
            self._check_stop()
            if self._lease is not None and self._controller.holds_lease(self._lease):
                return
            self._lease = self._controller.acquire_lease(Issuer.AGENT, duration_s)

    def wait_for_quiet(self, quiet_s: float, timeout_s: float) -> None:
        """Before `take_input`: wait until nobody has touched the keyboard or mouse for `quiet_s`,
        at most `timeout_s`. The click that starts the agent is such a touch (Issue #216). It
        returns at once while the stop is on: clearing it must not start anything. `take_input`
        still makes every check itself. Raises `AgentStopping`."""
        deadline = time.monotonic() + timeout_s
        while True:
            self.wait(0)
            now = self._controller.status()
            human_s = now.since_human_input_s
            if now.emergency_stopped or human_s is None or human_s >= quiet_s:
                return
            left = deadline - time.monotonic()
            if left <= 0:
                return
            self.wait(min(left, WAIT_SLICE_S))

    def give_back(self) -> None:
        """Give the lease back (releasing anything held). Losing it this way ends nothing."""
        with self._lock:
            if self._lease is not None:
                self._controller.release_lease(self._lease)
                self._lease = None

    def execute(
        self,
        intent: ActionIntent,
        *,
        max_frame_age_s: float | None = None,
        last_look: Callable[[], str | None] | None = None,
    ) -> ExecutionResult:
        """Run an intent the agent issued; raises `AgentLostInput` once the lease is gone. The
        options are `InputController.execute`'s."""
        lease = self._held()
        result = self._controller.execute(
            intent, lease, max_frame_age_s=max_frame_age_s, last_look=last_look
        )
        self._held()
        return result

    def focus_game(self) -> FocusResult:
        """Bring the game to the foreground with the agent's lease (Issue #39)."""
        lease = self._held()
        result = self._controller.focus_game(lease)
        self._held()
        return result

    def wait(self, seconds: float) -> None:
        """Wait, keeping the lease if held; raises once a stop or a lost lease ends the task."""
        deadline = time.monotonic() + seconds
        while True:
            self._check_stop()
            if self._lease is not None:
                with contextlib.suppress(LeaseDeniedError):  # `_held` says why
                    self._controller.renew_lease(self._lease)
                self._held()
            left = deadline - time.monotonic()
            if left <= 0:
                return
            self._stop.wait(min(left, WAIT_SLICE_S))

    # --- for the host ------------------------------------------------------------------------

    def revoke(self, actor: Actor, detail: str) -> None:
        """Ask the task to stop and take its lease away now (releasing everything held)."""
        with self._lock:
            self._stop.set()
            if self._lease is not None:
                self._controller.revoke_lease(
                    actor, detail, reason=Reason.REQUESTED, lease=self._lease
                )

    def close(self) -> None:
        """Give back whatever lease the task left behind. Never raises."""
        try:
            self.give_back()
        except Exception:  # the host must still record the end
            traceback.print_exc()

    # --- checks ------------------------------------------------------------------------------

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise AgentStopping

    def _held(self) -> Lease:
        """The lease, still held; else raise why the task must end."""
        self._check_stop()
        lease = self._lease
        if lease is None:
            raise AgentLostInput(Reason.NO_LEASE.value, "take_input first")
        if self._controller.holds_lease(lease):
            return lease
        self._check_stop()  # a stop revokes the lease: report the stop, not the loss
        end = self._controller.status().last_lease_end
        if end is not None and end.holder is Issuer.AGENT:
            raise AgentLostInput(end.reason.value, end.detail)
        raise AgentLostInput(Reason.NO_LEASE.value, "the lease is not held any more")


class AgentOutcome(StrEnum):
    RUNNING = "running"
    FINISHED = "finished"
    """The task returned."""
    STOPPED = "stopped"
    """Someone stopped it (`AgentHost.stop`)."""
    LOST_INPUT = "lost_input"
    """The lease was taken away; `reason` says how."""
    DENIED = "denied"
    """The lease was refused when the task asked for it (Claude held it, the stop was on, ...)."""
    CRASHED = "crashed"
    """The task raised; `detail` names the exception."""


@dataclass(frozen=True, slots=True)
class AgentRun:
    """One run of a hosted task, for the status."""

    task: str
    started_ns: int
    outcome: AgentOutcome = AgentOutcome.RUNNING
    ended_ns: int | None = None
    reason: str | None = None
    detail: str = ""


class AgentHost:
    """Runs at most one agent task at a time inside the workbench, on the shared controller."""

    def __init__(
        self, controller: InputController, *, now_ns: Callable[[], int] = time.monotonic_ns
    ) -> None:
        self._controller = controller
        self._now_ns = now_ns
        self._lock = threading.Lock()
        self._run: AgentRun | None = None
        self._port: AgentPort | None = None
        self._thread: threading.Thread | None = None

    def status(self) -> AgentRun | None:
        """The running task, or how the last one ended; None before the first."""
        with self._lock:
            return self._run

    def lease(self) -> Lease | None:
        """The running task's lease, held or not; None when no task runs."""
        with self._lock:
            port, thread = self._port, self._thread
        if port is None or thread is None or not thread.is_alive():
            return None
        return port.lease

    def start(self, task: AgentTask) -> AgentRun:
        """Start `task` on a thread of its own; raises `AgentBusyError` while one runs."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise AgentBusyError("an agent task is running; stop it first")
            port = AgentPort(self._controller)
            run = AgentRun(task=task.name, started_ns=self._now_ns())
            thread = threading.Thread(
                target=self._main, args=(task, port), name="agl-agent", daemon=True
            )
            self._run, self._port, self._thread = run, port, thread
            thread.start()
            return run

    def stop(
        self, actor: Actor, detail: str = "", timeout_s: float = STOP_TIMEOUT_S
    ) -> AgentRun | None:
        """Take the lease away and end the task; returns how the run stands afterwards.

        Input stops at once (the lease is revoked before anything waits); the thread is then
        given `timeout_s` to unwind."""
        with self._lock:
            port, thread = self._port, self._thread
        if port is None or thread is None:
            return self.status()
        port.revoke(actor, detail or f"agent stopped by {actor}")
        thread.join(timeout_s)
        return self.status()

    def join(self, timeout_s: float | None = None) -> AgentRun | None:
        """Wait for the task's thread to end (tests, shutdown)."""
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout_s)
        return self.status()

    def close(self) -> None:
        """Stop the task, if any, as the workbench shuts down."""
        self.stop(Actor.SYSTEM, "the workbench closes")

    def _main(self, task: AgentTask, port: AgentPort) -> None:
        outcome, reason, detail = AgentOutcome.FINISHED, None, ""
        try:
            task.run(port)
        except AgentStopping:
            outcome = AgentOutcome.STOPPED
        except AgentLostInput as lost:
            outcome, reason, detail = AgentOutcome.LOST_INPUT, lost.reason, lost.detail
        except LeaseDeniedError as denied:
            outcome, reason, detail = AgentOutcome.DENIED, denied.reason.value, denied.detail
        except Exception as error:
            outcome, detail = AgentOutcome.CRASHED, f"{type(error).__name__}: {error}"
            traceback.print_exc()
        finally:
            port.close()
        if outcome is not AgentOutcome.CRASHED and port.stopping:
            outcome, reason, detail = AgentOutcome.STOPPED, None, ""
        with self._lock:
            if self._run is not None:
                self._run = replace(
                    self._run,
                    outcome=outcome,
                    ended_ns=self._now_ns(),
                    reason=reason,
                    detail=detail,
                )
