"""Claude's input tools (Issue #27): through the controller, with a lease, audited, observed.

All on fakes: `FakeInput` records what would be sent; nothing reaches the operating system.
"""

import ast
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agl_contracts import (
    Actor,
    AuditKind,
    AuditOutcome,
    FrameRef,
    InputAudit,
    Issuer,
    MouseButton,
)
from agl_io.input import RawButton, RawKey, RawMove, Reason
from agl_io.testing import GEOMETRY, gradient
from agl_workbench.eyes import PINNED_FRAMES
from agl_workbench.hands import hint_for
from agl_workbench.testing import WorkbenchRig, call_mcp, ready_to_act

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "agl_workbench"


def tool(client: TestClient, name: str, **arguments: Any) -> dict[str, Any]:
    result = call_mcp(client, "tools/call", {"name": name, "arguments": arguments})
    assert not result.get("isError"), result
    return result["structuredContent"]


def tool_error(client: TestClient, name: str, **arguments: Any) -> str:
    result = call_mcp(client, "tools/call", {"name": name, "arguments": arguments})
    assert result.get("isError"), result
    return result["content"][0]["text"]


def decided(snapshot_id: str) -> dict[str, Any]:
    """The snapshot, decision and reason every input call needs (Issue #44)."""
    return {"snapshot_id": snapshot_id, "decision": "test input", "reason": "a test sends it"}


def click(snapshot_id: str, x: int = 960, y: int = 540) -> dict[str, Any]:
    return {"action": {"action_type": "mouse_click", "at": {"x": x, "y": y}}} | decided(snapshot_id)


def latest_frame(rig: WorkbenchRig) -> int:
    """The newest frame: right after `ready_to_act`, the frame of its snapshot."""
    frame = rig.eyes.latest()
    assert frame is not None
    return frame.meta.frame_id


def actions(rig: WorkbenchRig) -> list[InputAudit]:
    return [r for r in rig.audit.records if r.kind is AuditKind.ACTION]


def patched(x: int, y: int, size: int = 40) -> np.ndarray[Any, np.dtype[np.uint8]]:
    """The test picture with a white square at (x, y)."""
    pixels = gradient(GEOMETRY.height, GEOMETRY.width)
    pixels[y : y + size, x : x + size, :3] = 255
    return pixels


# --- criterion 2: the three layers ------------------------------------------------------------


def test_a_click_is_sent_and_reports_frames_and_where_the_picture_changed(
    rig: WorkbenchRig, client: TestClient
) -> None:
    snapshot_id = ready_to_act(rig)
    frame_id = latest_frame(rig)
    # The game reacts 100 ms after the click: a square appears near the target.
    rig.clock.call_at(0.1, lambda: rig.push(pixels=patched(1000, 500)))
    result = tool(client, "act", **click(snapshot_id), observe_after_ms=300)

    assert (result["outcome"], result["reason"], result["steps_done"]) == ("executed", None, 1)
    assert result["based_on_frame"] == result["before_frame"] == frame_id
    assert result["after_frame"] > frame_id
    change = result["change"]
    assert change["space"] == "client_px"
    assert (change["from_frame"], change["to_frame"]) == (frame_id, result["after_frame"])
    (region,) = change["regions"]
    assert (region["x"], region["y"]) == (992, 496)  # the square, widened to 16 px blocks
    assert (region["width"], region["height"]) == (48, 48)
    assert 0 < change["changed_share"] < 0.01
    screen = GEOMETRY.origin.offset(960, 540)
    assert rig.input.events == [
        RawMove(screen),
        RawButton(MouseButton.LEFT, True),
        RawButton(MouseButton.LEFT, False),
    ]


def test_every_basic_action_reaches_the_controller(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = ready_to_act(rig)
    at = {"x": 100, "y": 100}
    basic = [
        {"action_type": "mouse_move", "to": at},
        {"action_type": "mouse_click", "at": at, "button": "right"},
        {"action_type": "mouse_down", "at": at},
        {"action_type": "mouse_up", "at": at},
        {"action_type": "mouse_hold", "at": at, "duration_ms": 50},
        {"action_type": "mouse_drag", "start": at, "end": {"x": 200, "y": 120}},
        {"action_type": "mouse_wheel", "at": at, "clicks": -2},
        {"action_type": "key_tap", "key": "i"},
        {"action_type": "key_down", "key": "shift"},
        {"action_type": "key_up", "key": "shift"},
        {"action_type": "key_hold", "scan_code": 0x11, "duration_ms": 50},
        {"action_type": "key_chord", "keys": [{"key": "ctrl"}, {"key": "a"}]},
    ]
    for action in basic:
        rig.push()  # keep the newest frame fresh (at most 0.5 s old)
        result = tool(client, "act", action=action, **decided(snapshot_id), observe_after_ms=0)
        assert result["outcome"] == "executed", (action, result)
    assert len(actions(rig)) == len(basic)
    assert RawKey(0x17, False, True) in rig.input.events  # key "i"


def test_key_names_and_scan_codes_become_the_same_scan_codes(
    rig: WorkbenchRig, client: TestClient
) -> None:
    snapshot_id = ready_to_act(rig)
    for action in (
        {"action_type": "key_tap", "key": "up"},
        {"action_type": "key_tap", "scan_code": 0x48, "extended": True},
    ):
        tool(client, "act", action=action, **decided(snapshot_id), observe_after_ms=0)
    assert rig.input.events == [RawKey(0x48, True, True), RawKey(0x48, True, False)] * 2


def test_a_sequence_runs_on_millisecond_times(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = ready_to_act(rig)
    steps = [
        {"at_ms": 0, "action": {"action_type": "key_down", "key": "w"}},
        {"at_ms": 800, "action": {"action_type": "key_up", "key": "w"}},
        {"at_ms": 850, "action": {"action_type": "mouse_click", "at": {"x": 10, "y": 10}}},
    ]
    result = tool(client, "act_sequence", steps=steps, **decided(snapshot_id))
    assert (result["outcome"], result["steps_done"]) == ("executed", 3)
    assert rig.input.batches[:2] == [(RawKey(0x11, False, True),), (RawKey(0x11, False, False),)]
    sent = rig.input.sent_ns
    assert (sent[1] - sent[0], sent[2] - sent[0]) == (800_000_000, 850_000_000)


def test_an_invalid_sequence_is_refused_before_the_controller(
    rig: WorkbenchRig, client: TestClient
) -> None:
    snapshot_id = ready_to_act(rig)
    late_first = [
        {"at_ms": 100, "action": {"action_type": "key_tap", "key": "a"}},
        {"at_ms": 0, "action": {"action_type": "key_tap", "key": "b"}},
    ]
    message = tool_error(client, "act_sequence", steps=late_first, **decided(snapshot_id))
    assert "ordered by at_ms" in message
    assert actions(rig) == []


@pytest.mark.parametrize(
    "key",
    [
        {"key": "w", "scan_code": 0x11},
        {},
        {"key": "pause"},
        {"key": "w", "extended": True},
    ],
)
def test_a_key_needs_exactly_one_known_spelling(
    rig: WorkbenchRig, client: TestClient, key: dict[str, Any]
) -> None:
    snapshot_id = ready_to_act(rig)
    tool_error(client, "act", action={"action_type": "key_tap", **key}, **decided(snapshot_id))
    assert actions(rig) == []


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("act", {"action": {"action_type": "key_tap", "scan_code": True}}),
        ("act", {"action": {"action_type": "key_tap", "scan_code": "17"}}),
        ("act", {"action": {"action_type": "key_hold", "key": "w", "duration_ms": 1.5}}),
        (
            "act_sequence",
            {"steps": [{"at_ms": False, "action": {"action_type": "key_tap", "key": "a"}}]},
        ),
    ],
)
def test_wrong_json_types_are_not_coerced(
    rig: WorkbenchRig, client: TestClient, name: str, arguments: dict[str, Any]
) -> None:
    snapshot_id = ready_to_act(rig)
    tool_error(client, name, **arguments, **decided(snapshot_id))
    assert actions(rig) == []


def test_an_action_sent_as_a_json_string_is_understood(
    rig: WorkbenchRig, client: TestClient
) -> None:
    snapshot_id = ready_to_act(rig)
    action = json.dumps({"action_type": "key_tap", "key": "i"})
    steps = json.dumps([{"at_ms": 0, "action": {"action_type": "key_tap", "key": "i"}}])
    tool(client, "act", action=action, **decided(snapshot_id), observe_after_ms=0)
    tool(client, "act_sequence", steps=steps, **decided(snapshot_id), observe_after_ms=0)
    assert [r.outcome for r in actions(rig)] == [AuditOutcome.EXECUTED] * 2


def test_the_action_tools_are_marked_destructive(client: TestClient) -> None:
    tools = {t["name"]: t["annotations"] for t in call_mcp(client, "tools/list")["tools"]}
    assert tools["act"]["destructiveHint"] is True
    assert tools["act_sequence"]["destructiveHint"] is True
    assert tools["acquire_input"]["destructiveHint"] is False


def test_without_a_newer_frame_the_result_says_so(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = ready_to_act(rig)
    frame_id = latest_frame(rig)
    result = tool(client, "act", **click(snapshot_id), observe_after_ms=0)
    assert result["after_frame"] == frame_id
    assert result["change"]["regions"] == []
    assert "no newer frame" in result["change_note"]


# --- criteria 3 and 4: one way in, and it is audited -------------------------------------------


def test_every_call_is_audited_as_claude_with_its_frame(
    rig: WorkbenchRig, client: TestClient
) -> None:
    snapshot_id = ready_to_act(rig)
    frame_id = latest_frame(rig)
    ok = tool(client, "act", **click(snapshot_id), observe_after_ms=0)
    refused = tool(client, "act", **click(snapshot_id, x=5000))
    executed, rejected = actions(rig)
    for record, result in ((executed, ok), (rejected, refused)):
        assert record.actor is Actor.CLAUDE
        assert record.intent is not None
        assert record.intent.issuer is Issuer.CLAUDE
        assert record.intent.based_on.frame_id == frame_id
        assert record.intent.intent_id == result["intent_id"]
    assert executed.outcome is AuditOutcome.EXECUTED
    assert executed.before is not None
    assert executed.before.frame_id == frame_id
    assert (rejected.outcome, rejected.reason) == (AuditOutcome.REJECTED, "outside_client_area")


def test_the_lease_is_taken_and_given_back_explicitly(
    rig: WorkbenchRig, client: TestClient
) -> None:
    ready_to_act(rig)
    assert tool(client, "release_input")["lease_holder"] is None
    status = tool(client, "acquire_input", duration_s=60)
    assert (status["lease_holder"], status["lease_left_s"]) == ("claude", 60.0)
    leases = [r for r in rig.audit.records if r.kind is AuditKind.LEASE]
    assert [(r.outcome, r.actor) for r in leases] == [
        (AuditOutcome.GRANTED, Actor.CLAUDE),
        (AuditOutcome.RELEASED, Actor.CLAUDE),
        (AuditOutcome.GRANTED, Actor.CLAUDE),
    ]


def test_overlapping_lease_calls_leave_the_cache_matching_the_controller(
    rig: WorkbenchRig,
) -> None:
    ready_to_act(rig)
    threads = [threading.Thread(target=rig.workbench.acquire_input) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert rig.workbench.release_input().lease_holder is None


def test_a_refused_lease_tells_why(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    message = tool_error(client, "acquire_input")
    assert "emergency_stop" in message
    assert "Pause" in message
    rig.monitor.press_hotkey()
    assert "human_input" in tool_error(client, "acquire_input")  # the key itself, just now


def test_a_lease_refused_for_the_audit_log_says_to_tell_the_user(
    rig: WorkbenchRig, client: TestClient
) -> None:
    """Issue #57: without a hint Claude did not know what to do about `audit_unavailable`."""
    rig.see_game()
    rig.audit.fail = True
    message = tool_error(client, "acquire_input")
    assert "audit_unavailable" in message
    assert "tell the user" in message
    assert "never edit" in message
    assert hint_for(Reason.AUDIT_UNAVAILABLE) is not None


def test_the_workbench_never_sends_input_itself() -> None:
    """Only `__main__` may know the Win32 input system: it builds the controller."""
    forbidden = {"agl_io.input.win32", "ctypes", "win32api", "win32con"}
    for path in PACKAGE.glob("*.py"):
        text = path.read_text("utf-8")
        assert "SendInput" not in text, path.name
        if path.name == "__main__.py":
            continue
        imported: set[str] = set()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        assert not imported & forbidden, path.name


# --- criterion 6: refusals and why ------------------------------------------------------------


def _no_lease(rig: WorkbenchRig, client: TestClient, snapshot_id: str) -> dict[str, Any]:
    tool(client, "release_input")
    return click(snapshot_id)


def _stopped(rig: WorkbenchRig, client: TestClient, snapshot_id: str) -> dict[str, Any]:
    tool(client, "emergency_stop", reason="test")
    return click(snapshot_id)


def _not_in_front(rig: WorkbenchRig, client: TestClient, snapshot_id: str) -> dict[str, Any]:
    rig.windows.foreground = None
    rig.focus.set_foreground_works = rig.focus.attach_works = False  # Windows refuses (#39)
    return click(snapshot_id)


def _outside(rig: WorkbenchRig, client: TestClient, snapshot_id: str) -> dict[str, Any]:
    return click(snapshot_id, x=GEOMETRY.width, y=10)


def _too_many(rig: WorkbenchRig, client: TestClient, snapshot_id: str) -> dict[str, Any]:
    taps = [{"at_ms": 100 * i, "action": {"action_type": "key_tap", "key": "a"}} for i in range(21)]
    return {"steps": taps, **decided(snapshot_id)}


def _too_fast(rig: WorkbenchRig, client: TestClient, snapshot_id: str) -> dict[str, Any]:
    taps = [{"at_ms": 0, "action": {"action_type": "key_tap", "key": "a"}} for _ in range(31)]
    return {"steps": taps, **decided(snapshot_id)}


def _stale(rig: WorkbenchRig, client: TestClient, snapshot_id: str) -> dict[str, Any]:
    tool(client, "acquire_input", duration_s=120)
    rig.clock.advance(31)  # the snapshot's frame is now older than 30 s
    rig.push()
    return click(snapshot_id)


def _unknown(rig: WorkbenchRig, client: TestClient, snapshot_id: str) -> dict[str, Any]:
    for _ in range(PINNED_FRAMES):  # newer screenshots push the snapshot's frame out
        rig.push()
        rig.workbench.screenshot()
    return click(snapshot_id)


def _changed(rig: WorkbenchRig, client: TestClient, snapshot_id: str) -> dict[str, Any]:
    rig.push(pixels=patched(950, 530))
    return click(snapshot_id)


@pytest.mark.parametrize(
    ("setup", "name", "reason"),
    [
        (_no_lease, "act", "no_lease"),
        (_stopped, "act", "emergency_stop"),
        (_not_in_front, "act", "game_not_foreground"),
        (_outside, "act", "outside_client_area"),
        (_too_many, "act_sequence", "rate_limited"),
        (_too_fast, "act_sequence", "hard_rate_limit"),
        (_stale, "act", "frame_stale"),
        (_unknown, "act", "frame_unknown"),
        (_changed, "act", "target_changed"),
    ],
)
def test_a_refusal_says_why_and_sends_nothing(
    rig: WorkbenchRig, client: TestClient, setup: Any, name: str, reason: str
) -> None:
    snapshot_id = ready_to_act(rig)
    arguments = setup(rig, client, snapshot_id)
    result = tool(client, name, **arguments)
    assert (result["outcome"], result["reason"]) == ("rejected", reason)
    assert result["hint"]
    assert result["change"] is None
    assert result["change_note"] == "nothing was sent"
    assert rig.input.batches == []
    (record,) = actions(rig)
    assert (record.outcome, record.reason, record.actor) == (
        AuditOutcome.REJECTED,
        reason,
        Actor.CLAUDE,
    )


def test_the_users_input_takes_the_lease_and_claude_is_told_to_ask(
    rig: WorkbenchRig, client: TestClient
) -> None:
    snapshot_id = ready_to_act(rig)
    rig.monitor.human()
    result = tool(client, "act", **click(snapshot_id))
    assert result["reason"] == "no_lease"
    assert "ask the user" in result["hint"]
    assert result["input"]["lease_holder"] is None


def test_the_snapshots_frame_stays_usable_after_newer_frames(rig: WorkbenchRig) -> None:
    ready_to_act(rig)
    frame_id = latest_frame(rig)
    rig.push(5)
    found = rig.eyes.frame(FrameRef(frame_id=frame_id))
    assert found is not None
    assert found.meta.frame_id == frame_id


def test_only_the_last_pinned_frames_are_kept(rig: WorkbenchRig) -> None:
    rig.see_game()
    pinned: list[int] = []
    for _ in range(PINNED_FRAMES + 1):
        rig.push()
        pinned.append(rig.workbench.screenshot().info.frame_id)
    rig.push()
    assert rig.eyes.frame(FrameRef(frame_id=pinned[0])) is None
    assert all(rig.eyes.frame(FrameRef(frame_id=i)) is not None for i in pinned[1:])
