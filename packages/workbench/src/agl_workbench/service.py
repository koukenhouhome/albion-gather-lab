"""The workbench: eyes, the input controller, and the few things callers may do with them.

`Workbench` is the boundary `agl_io.input.controller` relies on (Issue #7): the MCP tools and the
web page get this object and nothing else. It can trip the emergency stop and has no way to clear
it. It also starts stopped, so restarting the workbench does not clear a stop either (decision 6).

Input (Issue #27): Claude's actions become `ActionIntent`s issued by `claude` and go through
`InputController.execute` with Claude's lease, which Claude takes and gives back explicitly
(decision 2). Nothing here sends input itself; every call, refused ones included, is audited by
the controller.
"""

import os
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Final

from agl_contracts import (
    Action,
    ActionIntent,
    Actor,
    AuditOutcome,
    FrameRef,
    Issuer,
    SessionClock,
)
from agl_io.input import InputController, Lease
from agl_workbench.change import changed_regions
from agl_workbench.eyes import BACKEND, Eyes
from agl_workbench.hands import ActResult, hint_for
from agl_workbench.screenshot import ImageFormat, Region, Screenshot, ScreenshotError, take
from agl_workbench.status import (
    CaptureStatus,
    GameStatus,
    InputStatus,
    ServiceStatus,
    WorkbenchStatus,
)

_MAX_DETAIL: Final = 200
_NO_LEASE: Final = Lease(lease_id="none", holder=Issuer.CLAUDE)
"""Presented when Claude holds no lease, so the controller refuses and audits the call."""


class Workbench:
    """Observing, the emergency stop, and Claude's input through the controller (Issue #27)."""

    def __init__(
        self,
        eyes: Eyes,
        controller: InputController,
        screenshot_dir: Path,
        *,
        commit: str = "unknown",
        now_ns: Callable[[], int] = time.monotonic_ns,
        sleep: Callable[[float], None] = time.sleep,
        background: bool = True,
    ) -> None:
        """`background=False` starts no watcher threads; tests drive those by hand."""
        self._eyes = eyes
        self._sleep = sleep
        self._session = SessionClock(now_ns)
        self._lease: Lease | None = None
        self._lease_lock = threading.Lock()
        """Held while the lease is taken or given back, so the cached lease is the controller's."""
        self._act_lock = threading.Lock()
        """One input call at a time, observation included, so changes are not mixed up."""
        self._controller = controller
        self._screenshot_dir = screenshot_dir
        self._commit = commit
        self._now_ns = now_ns
        self._started_ns = now_ns()
        self._background = background

    def start(self) -> None:
        """Start watching. The emergency stop is tripped before anyone can call anything."""
        self._controller.start(watchdog=self._background)
        self._controller.emergency_stop(Actor.SYSTEM, "the workbench starts stopped")
        if self._background:
            self._eyes.start()

    def close(self) -> None:
        try:
            self._controller.close()
        finally:
            self._eyes.close()

    def status(self) -> WorkbenchStatus:
        probe = self._eyes.probe()
        window = probe.window
        view = self._eyes.view()
        frame = self._eyes.latest()
        now = self._now_ns()
        return WorkbenchStatus(
            game=GameStatus(
                running=probe.running,
                window_found=window is not None,
                foreground=window is not None and window.foreground,
                minimized=window is not None and window.minimized,
                client_area=None if window is None else window.geometry,
                scale=None if window is None else window.scale,
            ),
            capture=CaptureStatus(
                running=view.running,
                backend=BACKEND,
                fps=_rounded(view.fps),
                latest_frame_id=None if frame is None else frame.meta.frame_id,
                latest_frame_age_ms=(
                    None
                    if frame is None
                    else max(0, (now - frame.meta.ts.monotonic_ns) // 1_000_000)
                ),
                rejected=view.stats.rejected,
                last_error=view.stats.last_error,
            ),
            input=self.input_status(),
            service=ServiceStatus(
                commit=self._commit,
                uptime_s=round((now - self._started_ns) / 1e9, 1),
                pid=os.getpid(),
            ),
        )

    def input_status(self) -> InputStatus:
        """The input part alone. It does not look at the game window, so it cannot fail with it."""
        control = self._controller.status()
        return InputStatus(
            emergency_stopped=control.emergency_stopped,
            lease_holder=control.lease_holder,
            lease_left_s=_rounded(control.lease_left_s),
            monitor_alive=control.monitor_alive,
            since_human_input_s=_rounded(control.since_human_input_s),
        )

    def screenshot(
        self,
        region: Region | None = None,
        image_format: ImageFormat | None = None,
        save_as: str | None = None,
    ) -> Screenshot:
        frame = self._eyes.latest()
        if frame is None:
            raise ScreenshotError(self._why_no_frame())
        shot = take(frame, self._now_ns(), self._screenshot_dir, region, image_format, save_as)
        self._eyes.pin(frame)  # Claude may base an action on what it was shown
        return shot

    def emergency_stop(self, actor: Actor, detail: str = "") -> None:
        """Trip the stop. Clearing it takes the user's physical key; nothing here can."""
        self._controller.emergency_stop(actor, detail[:_MAX_DETAIL])

    # --- input (Issue #27) ----------------------------------------------------------------------

    def acquire_input(self, duration_s: float | None = None) -> InputStatus:
        """Take the input lease for Claude; raises `LeaseDeniedError` saying why not."""
        with self._lease_lock:
            self._lease = self._controller.acquire_lease(Issuer.CLAUDE, duration_s)
        return self.input_status()

    def release_input(self) -> InputStatus:
        """Give Claude's lease back, releasing anything still held. Harmless without one."""
        with self._lease_lock:
            if self._lease is not None:
                self._controller.release_lease(self._lease)
                self._lease = None
        return self.input_status()

    def act(self, action: Action, based_on_frame: int, observe_after_ms: int) -> ActResult:
        """Run one action or timed sequence for Claude, then look at what changed.

        Calls run one after another: a second call waits until the first has finished observing.
        """
        with self._act_lock:
            return self._act(action, based_on_frame, observe_after_ms)

    def _act(self, action: Action, based_on_frame: int, observe_after_ms: int) -> ActResult:
        with self._lease_lock:
            lease = self._lease or _NO_LEASE
        intent = ActionIntent(
            intent_id=f"claude-{uuid.uuid4().hex[:12]}",
            ts=self._session.stamp(),
            issuer=Issuer.CLAUDE,
            based_on=FrameRef(frame_id=based_on_frame),
            action=action,
        )
        before = self._eyes.latest()
        result = self._controller.execute(intent, lease)
        after = None
        change = None
        note: str | None = None
        if result.outcome is AuditOutcome.REJECTED:
            note = "nothing was sent"
        else:
            if observe_after_ms > 0:
                self._sleep(observe_after_ms / 1000)
            after = self._eyes.latest()
            if before is None or after is None:
                note = "no frame to compare: capture has no picture"
            else:
                try:
                    change = changed_regions(
                        before.pixels,
                        after.pixels,
                        from_frame=before.meta.frame_id,
                        to_frame=after.meta.frame_id,
                    )
                except ValueError as error:
                    note = str(error)
                if after.meta.frame_id == before.meta.frame_id:
                    note = "no newer frame arrived: the picture may be frozen"
        match result.outcome:
            case AuditOutcome.EXECUTED | AuditOutcome.REJECTED | AuditOutcome.ABORTED as outcome:
                pass
            case other:  # execute() returns no other outcome
                raise AssertionError(f"unexpected outcome {other}")
        reason = None if result.reason is None else result.reason.value
        return ActResult(
            outcome=outcome,
            reason=reason,
            detail=result.detail,
            hint=hint_for(reason),
            intent_id=result.intent_id,
            based_on_frame=based_on_frame,
            steps_done=result.steps_done,
            before_frame=None if before is None else before.meta.frame_id,
            after_frame=None if after is None else after.meta.frame_id,
            change=change,
            change_note=note,
            input=self.input_status(),
        )

    def _why_no_frame(self) -> str:
        probe = self._eyes.probe()
        if not probe.running:
            return "no picture: the game is not running"
        if probe.window is None:
            return "no picture: the game has no window yet"
        if probe.window.geometry is None:
            return "no picture: the game window is minimized"
        error = self._eyes.view().stats.last_error
        return f"no picture yet: capture is starting (last error: {error or 'none'})"


def running_commit() -> str:
    """Which code this is, for the status and for evidence in pull requests."""
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--exclude=*"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except OSError, subprocess.SubprocessError:
        return "unknown"
    return result.stdout.strip() or "unknown"


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 1)
