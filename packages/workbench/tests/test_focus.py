"""Bringing the game to the foreground from the workbench (Issue #39 criterion 6), on fakes.

`act` focuses the game once when it is behind and Claude holds the lease, then runs the action;
when Windows keeps another window in front it beeps and the action is refused as before.
"""

from typing import Any

from fastapi.testclient import TestClient

from agl_contracts import AuditKind, AuditOutcome
from agl_io.input import FocusMethod, RawButton
from agl_io.testing import HWND
from agl_workbench.testing import WorkbenchRig, ready_to_act
from agl_workbench.web import FOCUS_SHOWN_S, strip

from .test_hands import click, tool

OTHER = 0x999


def behind(rig: WorkbenchRig) -> None:
    rig.windows.foreground = OTHER


def focus_audits(rig: WorkbenchRig) -> list[tuple[AuditOutcome, str | None]]:
    return [(r.outcome, r.reason) for r in rig.audit.records if r.kind is AuditKind.FOCUS]


def test_act_brings_the_game_forward_then_clicks(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = ready_to_act(rig)
    behind(rig)

    result = tool(client, "act", **click(snapshot_id))

    assert result["outcome"] == "executed"
    assert result["focus"]["outcome"] == "executed"
    assert result["focus"]["method"] == "set_foreground_window"
    assert rig.windows.foreground == HWND
    assert any(isinstance(event, RawButton) for event in rig.input.events)
    assert focus_audits(rig) == [(AuditOutcome.EXECUTED, None)]
    assert rig.beeps == 0
    last = result["input"]["last_focus"]
    assert (last["outcome"], last["automatic"]) == ("executed", True)


def test_act_falls_back_to_attach_thread_input(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = ready_to_act(rig)
    behind(rig)
    rig.focus.set_foreground_works = False

    result = tool(client, "act", **click(snapshot_id))

    assert result["outcome"] == "executed"
    assert result["focus"]["method"] == "attach_thread_input"
    assert result["focus"]["tried"] == [method.value for method in FocusMethod]


def test_when_windows_refuses_it_beeps_and_says_why(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = ready_to_act(rig)
    behind(rig)
    rig.focus.set_foreground_works = rig.focus.attach_works = False

    result = tool(client, "act", **click(snapshot_id))

    assert (result["outcome"], result["reason"]) == ("rejected", "game_not_foreground")
    assert "click the game window" in result["hint"]
    assert (result["focus"]["outcome"], result["focus"]["reason"]) == ("failed", "focus_failed")
    assert rig.beeps == 1
    assert rig.input.batches == []
    # One action record per intent: the reconciliation stays clean (decision 1).
    actions = [r for r in rig.audit.records if r.kind is AuditKind.ACTION]
    assert len(actions) == 1


def test_in_front_already_nothing_is_tried(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = ready_to_act(rig)

    result = tool(client, "act", **click(snapshot_id))

    assert result["focus"] is None
    assert rig.focus.calls == []
    assert focus_audits(rig) == []


def test_without_the_lease_nothing_is_tried(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = ready_to_act(rig)
    tool(client, "release_input")
    behind(rig)

    result = tool(client, "act", **click(snapshot_id))

    assert result["reason"] == "no_lease"
    assert result["focus"] is None
    assert rig.focus.calls == []
    assert rig.windows.foreground == OTHER


def test_the_focus_game_tool(rig: WorkbenchRig, client: TestClient) -> None:
    ready_to_act(rig)
    behind(rig)

    result: dict[str, Any] = tool(client, "focus_game")

    assert (result["outcome"], result["method"]) == ("executed", "set_foreground_window")
    assert result["input"]["last_focus"]["automatic"] is False
    assert rig.input.batches == []


def test_the_focus_game_tool_needs_the_lease(rig: WorkbenchRig, client: TestClient) -> None:
    ready_to_act(rig)
    tool(client, "release_input")
    behind(rig)

    result = tool(client, "focus_game")

    assert (result["outcome"], result["reason"]) == ("rejected", "no_lease")
    assert rig.focus.calls == []


def test_a_minimized_game_beeps_and_is_not_restored(rig: WorkbenchRig, client: TestClient) -> None:
    ready_to_act(rig)
    rig.windows.windows[HWND].minimized = True

    result = tool(client, "focus_game")

    assert result["reason"] == "game_minimized"
    assert rig.beeps == 1
    assert rig.windows.windows[HWND].minimized


def test_the_strip_asks_for_a_click_after_a_refusal(rig: WorkbenchRig, client: TestClient) -> None:
    assert strip(rig.workbench.status(), "").focus == "还没切过"
    ready_to_act(rig)
    behind(rig)
    rig.focus.set_foreground_works = rig.focus.attach_works = False
    tool(client, "focus_game")

    shown = strip(rig.workbench.status(), "")
    assert shown.focus_failed
    assert "请点一下游戏窗口" in shown.focus
    assert "请点一下游戏窗口" in client.get("/status/strip").text

    rig.clock.advance(FOCUS_SHOWN_S + 1)
    assert not strip(rig.workbench.status(), "").focus_failed
