"""The workbench: eyes, the input controller, and the few things callers may do with them.

`Workbench` is the boundary `agl_io.input.controller` relies on (Issue #7): the MCP tools and the
web page get this object and nothing else. It can trip the emergency stop and has no way to clear
it. It also starts stopped, so restarting the workbench does not clear a stop either (decision 6).
"""

import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final

from agl_contracts import Actor
from agl_io.input import InputController
from agl_workbench.eyes import BACKEND, Eyes
from agl_workbench.screenshot import ImageFormat, Region, Screenshot, ScreenshotError, take
from agl_workbench.status import (
    CaptureStatus,
    GameStatus,
    InputStatus,
    ServiceStatus,
    WorkbenchStatus,
)

_MAX_DETAIL: Final = 200


class Workbench:
    """Read-only tools plus the emergency stop. Input tools come with Issue #27."""

    def __init__(
        self,
        eyes: Eyes,
        controller: InputController,
        screenshot_dir: Path,
        *,
        commit: str = "unknown",
        now_ns: Callable[[], int] = time.monotonic_ns,
        background: bool = True,
    ) -> None:
        """`background=False` starts no watcher threads; tests drive those by hand."""
        self._eyes = eyes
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
        return take(frame, self._now_ns(), self._screenshot_dir, region, image_format, save_as)

    def emergency_stop(self, actor: Actor, detail: str = "") -> None:
        """Trip the stop. Clearing it takes the user's physical key; nothing here can."""
        self._controller.emergency_stop(actor, detail[:_MAX_DETAIL])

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
