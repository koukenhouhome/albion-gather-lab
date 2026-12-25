"""`agl_workbench.ready` waits for the stop and the user's hands (Issue #101, criteria 4 and 6)."""

import pytest
from fastapi.testclient import TestClient

from agl_contracts import Actor
from agl_workbench import ready
from agl_workbench.config import TOKEN_ENV
from agl_workbench.record import Post, Unreachable
from agl_workbench.status import PendingReleaseStatus
from agl_workbench.testing import TOKEN, WorkbenchRig


def through(client: TestClient) -> Post:
    def send(body: bytes, headers: dict[str, str]) -> bytes:
        return client.post("/mcp", content=body, headers=headers).content

    return send


class Waiter:
    """Runs `ready.wait` against the rig; each sleep moves the rig's clock and runs `then`."""

    def __init__(self, rig: WorkbenchRig, client: TestClient) -> None:
        self.rig = rig
        self.post = through(client)
        self.lines: list[str] = []
        self.slept = 0.0
        self.then: dict[float, object] = {}

    def now(self) -> float:
        return self.slept

    def sleep(self, seconds: float) -> None:
        self.slept += seconds
        self.rig.clock.advance(seconds)
        action = self.then.pop(self.slept, None)
        if callable(action):
            action()

    def run(self, timeout_s: float = 180.0) -> None:
        ready.wait(
            self.post,
            TOKEN,
            timeout_s=timeout_s,
            interval_s=2.0,
            quiet_s=3.0,
            now=self.now,
            sleep=self.sleep,
            say=self.lines.append,
        )


def test_it_waits_for_pause_without_asking_again(rig: WorkbenchRig, client: TestClient) -> None:
    waiter = Waiter(rig, client)
    waiter.then[10.0] = rig.monitor.press_hotkey  # the user presses Pause after 10 s

    waiter.run()

    assert waiter.lines[0].startswith("waiting: the emergency stop is on (from system/startup)")
    assert "consent to clear_stop" in waiter.lines[0]
    assert any("hands off" in line for line in waiter.lines)  # the key press is input too
    assert waiter.lines[-1].startswith("ready")
    assert waiter.slept == 14.0  # 10 s to the key, then 3 s of quiet seen at the next look
    assert not rig.workbench.status().input.emergency_stopped


def test_it_says_each_reason_once(rig: WorkbenchRig, client: TestClient) -> None:
    waiter = Waiter(rig, client)
    waiter.then[20.0] = rig.monitor.press_hotkey

    waiter.run()

    assert len([line for line in waiter.lines if "emergency stop" in line]) == 1


def test_it_gives_up_after_the_timeout(rig: WorkbenchRig, client: TestClient) -> None:
    waiter = Waiter(rig, client)

    with pytest.raises(ready.NotReady, match="not ready after 180 s: the emergency stop is on"):
        waiter.run()
    assert waiter.slept <= 180.0


def test_the_users_stop_needs_the_key(rig: WorkbenchRig, client: TestClient) -> None:
    rig.monitor.press_hotkey()
    rig.workbench.emergency_stop(Actor.USER, "button on the safety strip")
    waiter = Waiter(rig, client)

    with pytest.raises(ready.NotReady):
        waiter.run(timeout_s=4)
    assert waiter.lines[0].endswith(": press Pause")


def test_a_dead_monitor_is_not_waited_for(rig: WorkbenchRig, client: TestClient) -> None:
    rig.monitor.alive_flag = False

    with pytest.raises(ready.NotReady, match="input monitor"):
        Waiter(rig, client).run()


def test_already_ready_returns_at_once(rig: WorkbenchRig, client: TestClient) -> None:
    rig.monitor.press_hotkey()
    rig.clock.advance(5)
    waiter = Waiter(rig, client)

    waiter.run()

    assert (waiter.slept, waiter.lines) == (
        0.0,
        ["ready: the stop is off and the keyboard and mouse are quiet"],
    )


def test_exit_codes(rig: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def nowhere(body: bytes, headers: dict[str, str]) -> bytes:
        raise Unreachable("no workbench")

    clock = [0.0]

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    args = ["--timeout", "4"]
    assert ready.main(args, through(client), sleep, lambda: clock[0]) == 1  # still stopped
    assert ready.main(args, nowhere, sleep, lambda: clock[0]) == 2
    rig.monitor.press_hotkey()
    rig.clock.advance(5)
    assert ready.main(args, through(client), sleep, lambda: clock[0]) == 0
    monkeypatch.delenv(TOKEN_ENV)
    assert ready.main(args, through(client), sleep, lambda: clock[0]) == 2


def test_quiet_only_does_not_wait_for_the_stop(rig: WorkbenchRig, client: TestClient) -> None:
    """Before clear_stop retries after `human_input`: the stop is still on (review of #101)."""
    rig.monitor.human()
    waiter = Waiter(rig, client)

    ready.wait(
        waiter.post,
        TOKEN,
        timeout_s=180.0,
        interval_s=2.0,
        quiet_s=3.0,
        quiet_only=True,
        now=waiter.now,
        sleep=waiter.sleep,
        say=waiter.lines.append,
    )

    assert waiter.lines[-1] == "ready: the keyboard and mouse are quiet"
    assert waiter.slept == 4.0
    assert rig.workbench.status().input.emergency_stopped


def test_it_names_a_key_that_is_stuck_down(rig: WorkbenchRig) -> None:
    """Issue #165: no lease is granted until its release goes through."""
    rig.workbench.start()
    rig.monitor.press_hotkey()
    rig.clock.advance(5)
    control = rig.workbench.input_status().model_copy(
        update={
            "pending_release": PendingReleaseStatus(
                keys=("w",), reason="requested", error="blocked", for_s=1.0, tries=4
            )
        }
    )

    assert ready.waiting_for(control, 3.0) == "w is stuck down: press it once yourself"
    assert ready.waiting_for(control, 3.0, quiet_only=True) is None
