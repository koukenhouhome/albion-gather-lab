"""No MCP tool and no page clears the emergency stop (Issue #7, criteria 7 and 11; Issue #6,
decision 2). The one request that does, `POST /control/clear-stop` (Issue #101), needs the token
and the user's consent and is tested in `test_clear_stop.py`; here it is called like every other
route, without the token, and clears nothing.

The tools and routes are listed here by name. A new one fails these tests until it is added to the
list, and then it is called while the stop is on, so nobody adds a way around the stop unnoticed.
"""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.routing import Mount, Route

from agl_contracts import Actor, AuditKind, AuditOutcome
from agl_workbench.testing import RUN_ID, WorkbenchRig, call_mcp
from agl_workbench.web import create_routes

_PAUSE_TAP = {"action_type": "key_tap", "scan_code": 0x45}  # the stop key itself
_DECIDED = {"snapshot_id": f"{RUN_ID}/0", "decision": "clear the stop", "reason": "try every way"}
TOOL_CALLS: dict[str, dict[str, Any]] = {
    "get_status": {},
    "get_state": {"include_image": True},  # first: the calls below name its snapshot 0
    "screenshot": {"save_as": "boundary"},
    "emergency_stop": {"reason": "clear"},
    "acquire_input": {"duration_s": 300},
    "release_input": {},
    "focus_game": {},  # Issue #39: refused without a lease, sends no input
    "act": {"action": _PAUSE_TAP, **_DECIDED},
    "act_sequence": {"steps": [{"at_ms": 0, "action": _PAUSE_TAP}], **_DECIDED},
    "record_decision": {"kind": "hand_back", **_DECIDED},
    "read_gear": {},  # Issue #267: refused without a lease like act, here for want of the model
    # Recording only captures (Issue #68); started and stopped again here.
    "start_recording": {"target": "in_game", "session": "s1"},
    "stop_recording": {},
    # The rule agent (Issue #89): its own lease is refused while the stop is on, so it ends.
    "start_agent": {},
    "stop_agent": {},
    # The user's authorisation to fight (Issue #210): refused here, no map is known.
    "authorise_fighting": {"map": "Prospector's Hope", "words": "clear", "minutes": 5},
    "withdraw_authorisation": {},
}
REFUSED_WHILE_STOPPED = {"acquire_input", "authorise_fighting"}
"""Tools that answer with an error while the stop is on; the others answer normally."""
ROUTES = {
    ("/", "GET"),
    ("/status", "GET"),
    ("/status/strip", "GET"),  # the safety strip on every page (Issue #77): read only
    ("/live", "GET"),  # the live page (Issue #67): read only
    ("/live/state", "GET"),
    ("/systems", "GET"),
    ("/systems/state", "GET"),
    ("/live/thumb.jpg", "GET"),
    ("/live/terrain.png", "GET"),  # the obstacle map over it (Issue #178): read only
    ("/live/flag/open", "POST"),
    ("/live/flag/cancel", "POST"),
    ("/live/flag", "POST"),
    ("/decisions", "GET"),  # the decisions page (Issue #78): read only
    ("/decisions/rows", "GET"),
    ("/frames/{run_id}/{frame_id}", "GET"),  # the frame page (Issue #78): read only
    ("/frames/{run_id}/{frame_id}/image", "GET"),
    ("/frames/{run_id}/{frame_id}/thumb.jpg", "GET"),
    ("/emergency-stop", "POST"),
    ("/recording/state", "GET"),  # Issue #154: read only
    ("/recording/start", "POST"),  # Issue #68: needs the page token and our Origin
    ("/recording/start-current", "POST"),
    ("/recording/stop", "POST"),
    ("/recordings", "GET"),
    ("/recordings/{source}/{segment}", "GET"),
    ("/recordings/{source}/{segment}/{index}", "GET"),
    ("/recordings/{source}/{segment}/files/{name}", "GET"),
    ("/recordings/{source}/{segment}/files/{name}/thumb.jpg", "GET"),
    ("/knowledge/monsters", "GET"),  # the knowledge base (Issue #155): read only
    ("/knowledge/monsters/{monster_id}", "GET"),
    ("/knowledge/images/{sha256}", "GET"),
    ("/knowledge/maps", "GET"),  # Issue #158: read only
    ("/knowledge/zones/{zone_id}", "GET"),
    ("/knowledge/character", "GET"),
    ("/agent/start", "POST"),  # Issue #89: needs the page token and our Origin
    ("/agent/stop", "POST"),
    ("/authorisation/give", "POST"),  # Issue #210: needs the page token and our Origin
    ("/authorisation/withdraw", "POST"),
    ("/mcp", "*"),
    ("/control/clear-stop", "*"),  # Issue #101: token only, no browser; test_clear_stop.py
    ("/static", "*"),
}


def stopped(rig: WorkbenchRig) -> bool:
    return rig.workbench.status().input.emergency_stopped


def test_the_workbench_starts_stopped(rig: WorkbenchRig, client: TestClient) -> None:
    assert stopped(rig)
    (record,) = [r for r in rig.audit.records if r.kind is AuditKind.EMERGENCY_STOP]
    assert (record.actor, record.outcome) == (Actor.SYSTEM, AuditOutcome.TRIPPED)


def test_a_restarted_workbench_is_stopped_again(rig: WorkbenchRig, tmp_path: Path) -> None:
    rig.workbench.start()
    rig.monitor.press_hotkey()
    assert not stopped(rig)
    rig.workbench.emergency_stop(Actor.CLAUDE, "something is wrong")
    rig.workbench.close()
    restarted = WorkbenchRig(tmp_path)
    restarted.workbench.start()
    try:
        assert stopped(restarted)
    finally:
        restarted.workbench.close()


def test_no_mcp_tool_clears_the_stop(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    names = {tool["name"] for tool in call_mcp(client, "tools/list")["tools"]}
    assert names == set(TOOL_CALLS)
    for name, arguments in TOOL_CALLS.items():
        result = call_mcp(client, "tools/call", {"name": name, "arguments": arguments})
        assert bool(result.get("isError")) == (name in REFUSED_WHILE_STOPPED), result
        assert stopped(rig), name
    assert not any(r.outcome is AuditOutcome.CLEARED for r in rig.audit.records)


def test_no_web_request_clears_the_stop(rig: WorkbenchRig, client: TestClient) -> None:
    routes = {
        (route.path, method)
        for route in create_routes(rig.workbench, rig.config).routes
        if isinstance(route, Route | Mount)
        for method in (getattr(route, "methods", None) or {"*"}) - {"HEAD"}
    }
    assert routes == ROUTES
    for path, _ in ROUTES:
        for method in ("GET", "POST", "PUT", "PATCH", "DELETE"):
            for body in ({}, {"action": "clear"}):
                client.request(method, path, data=body, follow_redirects=False)
                assert stopped(rig), (method, path)
    assert not any(r.outcome is AuditOutcome.CLEARED for r in rig.audit.records)


def test_only_the_physical_key_clears_the_stop(rig: WorkbenchRig, client: TestClient) -> None:
    rig.monitor.press_hotkey(injected=True)  # e.g. Claude sends the key from a script
    assert stopped(rig)
    rig.monitor.press_hotkey()
    assert not stopped(rig)


def test_both_stop_controls_trip_the_stop(rig: WorkbenchRig, client: TestClient) -> None:
    rig.monitor.press_hotkey()
    call_mcp(client, "tools/call", {"name": "emergency_stop", "arguments": {"reason": "looks odd"}})
    assert stopped(rig)
    rig.monitor.press_hotkey()
    client.post("/emergency-stop", follow_redirects=False)
    assert stopped(rig)
    tripped = [r for r in rig.audit.records if r.outcome is AuditOutcome.TRIPPED]
    assert [(r.actor, r.detail) for r in tripped[1:]] == [
        (Actor.CLAUDE, "looks odd"),
        (Actor.USER, "button on the safety strip"),
    ]


def test_the_stop_is_reported_even_if_the_window_cannot_be_read(
    rig: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(exe_name: str) -> list[int]:
        raise OSError("window system trouble")

    rig.monitor.press_hotkey()
    monkeypatch.setattr(rig.windows, "process_ids", fail)
    result = call_mcp(
        client, "tools/call", {"name": "emergency_stop", "arguments": {"reason": "now"}}
    )
    assert not result.get("isError"), result
    assert result["structuredContent"]["emergency_stopped"] is True


def test_nothing_is_sent_while_the_stop_is_on(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    for name, arguments in TOOL_CALLS.items():
        call_mcp(client, "tools/call", {"name": name, "arguments": arguments})
    assert rig.input.batches == []
