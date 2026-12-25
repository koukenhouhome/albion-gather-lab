"""Command-line helpers for the input layer (Issue #6).

- `watch`: install the hooks and count what they see. Sends nothing.
- `trial`: the supervised in-game test of criterion 7, run by the user at the keyboard: one
  click, one key press, the emergency stop, and the pause on human input. It sends real input
  and must only run with the user watching.
"""

import contextlib
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from agl_contracts import (
    Action,
    ActionIntent,
    Actor,
    ClientPoint,
    Issuer,
    KeyTap,
    MouseClick,
    SessionClock,
)
from agl_io.capture import open_frame_source
from agl_io.input.config import SafetyConfig
from agl_io.input.controller import ExecutionResult, InputController, Lease, LeaseDeniedError
from agl_io.input.frames import PinnedFrames
from agl_io.input.system import InputOwnedError, RawButton, RawKey
from agl_io.input.win32 import Win32InputMonitor, open_input_controller
from agl_io.window import ALBION_EXE, default_system, probe_game


class _Counter:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self._lock = threading.Lock()

    def _add(self, name: str) -> None:
        with self._lock:
            self.counts[name] += 1

    def human_input(
        self, keyboard: bool, injected: bool, event: RawKey | RawButton | None = None
    ) -> None:
        self._add(f"{'keyboard' if keyboard else 'mouse'}{' (injected)' if injected else ''}")

    def hotkey(self, injected: bool) -> None:
        self._add(f"stop key{' (injected)' if injected else ''}")

    def own_input(self) -> None:
        self._add("own")


def watch(
    seconds: float,
    config: SafetyConfig | None = None,
    *,
    capture: bool = False,
    exe_name: str = ALBION_EXE,
) -> dict[str, object]:
    """Report what the hooks see for `seconds`: counts, every key event, callback lag.

    With `capture`, a WGC frame source runs on the game window meanwhile, as during a trial, to
    see whether capture slows the hook callbacks down. Sends no input.
    """
    config = config or SafetyConfig()
    system = default_system()  # Per-Monitor DPI Aware V2 first
    monitor = Win32InputMonitor(config.hotkey)
    monitor.key_log = []
    counter = _Counter()
    source = None
    if capture:
        probe = probe_game(system, exe_name)
        if probe.window is None:
            raise RuntimeError("the game window was not found")
        source = open_frame_source("wgc", probe.window.hwnd, system, SessionClock())
        source.start()
    monitor.start(counter)
    try:
        time.sleep(seconds)
        alive = monitor.alive
    finally:
        monitor.stop()
        if source is not None:
            source.stop()
    keys = [
        {"message": hex(m), "vk": hex(vk), "flags": hex(f), "own": own}
        for m, vk, f, own in monitor.key_log
    ]
    return {
        "counts": dict(counter.counts),
        "keys": keys,
        "max_callback_lag_ms": monitor.max_lag_ms,
        "slow_callbacks": monitor.slow_callbacks,
        "alive_at_end": alive,
        "frames": None if source is None else source.stats().published,
    }


@dataclass
class _Trial:
    controller: InputController
    frames: PinnedFrames
    say: Callable[[str], None]

    def wait_for(self, what: str, done: Callable[[], bool], timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if done():
                return True
            time.sleep(0.05)
        self.say(f"  timed out waiting for {what}")
        return False

    def lease(self, timeout_s: float = 15.0) -> Lease | None:
        self.say("  keep hands off mouse and keyboard: waiting for 2 s of quiet ...")
        deadline = time.monotonic() + timeout_s
        last = ""
        while time.monotonic() < deadline:
            try:
                return self.controller.acquire_lease(Issuer.CLAUDE)
            except LeaseDeniedError as denied:
                if denied.reason != last:
                    self.say(f"  lease denied ({denied.reason}): {denied.detail}")
                    last = denied.reason
                time.sleep(0.25)
        return None

    def act(self, action: Action, lease: Lease) -> ExecutionResult:
        frame = self.frames.latest()
        if frame is None:
            raise RuntimeError("no frame captured yet")
        intent = ActionIntent(
            intent_id=uuid.uuid4().hex,
            ts=SessionClock().stamp(),
            issuer=Issuer.CLAUDE,
            based_on=self.frames.pin(frame),
            action=action,
        )
        result = self.controller.execute(intent, lease)
        self.say(f"  -> {result.outcome} {result.reason or ''} {result.detail}")
        return result


def trial(
    click: ClientPoint,
    key_scan_code: int,
    *,
    countdown_s: int = 5,
    exe_name: str = ALBION_EXE,
    say: Callable[[str], None] = print,
) -> bool:
    """The supervised test of criterion 7. Returns whether every phase passed."""
    config = SafetyConfig()
    system = default_system()
    probe = probe_game(system, exe_name)
    if probe.window is None:
        say("the game window was not found")
        return False
    say(f"Supervised input trial (Issue #6 criterion 7). Stop key: {config.hotkey.name}.")
    say(f"Bring the game to the foreground; starting in {countdown_s} s ...")
    time.sleep(countdown_s)

    source = open_frame_source("wgc", probe.window.hwnd, system, SessionClock())
    frames = PinnedFrames(source)
    monitor = Win32InputMonitor(config.hotkey)
    monitor.key_log = []
    controller = open_input_controller(frames, config=config, monitor=monitor, exe_name=exe_name)
    passed: dict[str, bool] = {}
    try:
        controller.start()  # refused while the workbench owns input (Issue #29, ADR 0013)
    except InputOwnedError as error:
        say(f"error: {error}")
        return False
    with source, contextlib.closing(controller):
        run = _Trial(controller, frames, say)
        run.wait_for("the first frame", lambda: frames.latest() is not None, 5)

        say(f"1. click at client ({click.x}, {click.y})")
        lease = run.lease()
        passed["click"] = lease is not None and run.act(MouseClick(at=click), lease).ok

        say(f"2. key tap, scan code {key_scan_code:#04x}")
        time.sleep(1)
        lease = run.lease()
        passed["key"] = lease is not None and run.act(KeyTap(scan_code=key_scan_code), lease).ok

        say(f"3. emergency stop ({config.hotkey.name})")
        lease = run.lease()
        tripped = denied = cleared = False
        if lease is not None:
            say(f"   lease granted: press {config.hotkey.name} now")
            tripped = run.wait_for(
                "the stop", lambda: controller.status().emergency_stopped, timeout_s=15
            )
        if tripped:
            try:
                controller.acquire_lease(Issuer.CLAUDE)
            except LeaseDeniedError as error:
                denied = True
                say(f"  lease while stopped: denied ({error.reason}) as expected")
            say(f"   now press {config.hotkey.name} again to clear the stop")
            cleared = run.wait_for(
                "the clear", lambda: not controller.status().emergency_stopped, timeout_s=15
            )
        passed["emergency_stop"] = tripped and denied and cleared

        say("4. pause on human input")
        lease = run.lease()
        if lease is not None:
            say("   lease granted: move the mouse now")
        paused = lease is not None and run.wait_for(
            "human input", lambda: controller.status().lease_holder is None, timeout_s=15
        )
        refused = False
        if paused:
            try:
                controller.acquire_lease(Issuer.CLAUDE)
            except LeaseDeniedError as error:
                refused = True
                say(f"  re-acquire right after: denied ({error.reason}) as expected")
        passed["human_pause"] = paused and refused
        controller.revoke_lease(Actor.USER, "trial finished")

    keys = monitor.key_log
    stop_downs = sum(
        1 for m, vk, _, own in keys if vk == config.hotkey.vk and m in (0x100, 0x104) and not own
    )
    say(
        f"hooks: {sum(1 for *_, own in keys if not own)} key events from people, "
        f"{sum(1 for *_, own in keys if own)} of our own; "
        f"stop key down {stop_downs}x; "
        f"max callback lag {monitor.max_lag_ms} ms, {monitor.slow_callbacks} slow"
    )
    for phase, ok in passed.items():
        say(f"{phase}: {'PASS' if ok else 'FAIL'}")
    return all(passed.values()) and len(passed) == 4
