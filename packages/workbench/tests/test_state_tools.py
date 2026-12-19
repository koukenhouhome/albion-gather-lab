"""get_state, decision records and record_decision (Issue #44, criteria 4-6; ADR 0012)."""

import datetime
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agl_agent.state import GAME_TREE
from agl_contracts import (
    AuditKind,
    DecisionKind,
    DecisionRecord,
    FrameRef,
    InputAudit,
    Issuer,
    StateSnapshot,
    read_jsonl,
)
from agl_workbench.decisions import DecisionLog, new_run_id
from agl_workbench.service import SNAPSHOTS_KEPT
from agl_workbench.testing import RUN_ID, WorkbenchRig, call_mcp, ready_to_act


def call(client: TestClient, name: str, **arguments: Any) -> dict[str, Any]:
    return call_mcp(client, "tools/call", {"name": name, "arguments": arguments})


def tool(client: TestClient, name: str, **arguments: Any) -> dict[str, Any]:
    result = call(client, name, **arguments)
    assert not result.get("isError"), result
    return result["structuredContent"]


def tool_error(client: TestClient, name: str, **arguments: Any) -> str:
    result = call(client, name, **arguments)
    assert result.get("isError"), result
    return result["content"][0]["text"]


def snapshot_of(data: dict[str, Any]) -> StateSnapshot:
    """Strict models take JSON forms (lists for tuples) only from JSON text."""
    return StateSnapshot.model_validate_json(json.dumps(data))


CLICK = {"action_type": "mouse_click", "at": {"x": 960, "y": 540}}


def act(snapshot_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "action": CLICK,
        "snapshot_id": snapshot_id,
        "decision": "click the tin ore node",
        "reason": "One node in reach, nothing in the way.",
        "observe_after_ms": 0,
    } | extra


def actions(rig: WorkbenchRig) -> list[InputAudit]:
    return [r for r in rig.audit.records if r.kind is AuditKind.ACTION]


def minimize(rig: WorkbenchRig) -> None:
    for window in rig.windows.windows.values():
        window.minimized = True


# --- criterion 4: get_state -------------------------------------------------------------------


def test_get_state_returns_the_snapshot_and_pins_its_frame(
    rig: WorkbenchRig, client: TestClient
) -> None:
    rig.see_game()
    result = call(client, "get_state")
    snapshot = StateSnapshot.model_validate_json(result["content"][0]["text"])
    assert snapshot_of(result["structuredContent"]) == snapshot
    assert [c["type"] for c in result["content"]] == ["text"]
    assert snapshot.states == ("visible",)
    assert (snapshot.run_id, snapshot.tree_version, snapshot.snapshot_id) == (
        RUN_ID,
        GAME_TREE.version,
        f"{RUN_ID}/0",
    )
    assert snapshot.frame is not None
    rig.push(3)
    assert rig.eyes.frame(snapshot.frame) is not None, "the judged frame stays findable"


def test_the_image_is_the_snapshots_own_frame(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    result = call(client, "get_state", include_image=True)
    image, text = result["content"]
    assert (image["type"], image["mimeType"], text["type"]) == ("image", "image/jpeg", "text")


@pytest.mark.parametrize(
    ("setup", "state"),
    [(WorkbenchRig.close_game, "no_window"), (minimize, "minimized")],
    ids=["no-window", "minimized"],
)
def test_without_a_picture_the_snapshot_has_probe_results_only(
    rig: WorkbenchRig, client: TestClient, setup: Any, state: str
) -> None:
    rig.see_game()
    setup(rig)
    snapshot = snapshot_of(tool(client, "get_state", include_image=True))
    assert snapshot.states == (state,)
    assert snapshot.frame is None
    assert all(element.source.frame is None for element in snapshot.elements)


def test_a_snapshot_without_a_frame_cannot_be_the_basis_of_input(
    rig: WorkbenchRig, client: TestClient
) -> None:
    ready_to_act(rig)
    minimize(rig)
    snapshot_id = tool(client, "get_state")["snapshot_id"]
    message = tool_error(client, "act", **act(snapshot_id))
    assert "no frame" in message
    assert "minimized" in message
    assert actions(rig) == []
    assert rig.decisions.records == []


def test_only_the_last_snapshots_are_kept(rig: WorkbenchRig, client: TestClient) -> None:
    ready_to_act(rig)  # snapshot 0
    for _ in range(SNAPSHOTS_KEPT):
        rig.workbench.get_state()
    message = tool_error(client, "act", **act(f"{RUN_ID}/0"))
    assert "unknown or expired" in message
    assert "get_state" in message
    assert actions(rig) == []
    assert rig.decisions.records == []
    assert tool(client, "act", **act(f"{RUN_ID}/{SNAPSHOTS_KEPT}"))["outcome"] == "executed"


def test_based_on_frame_is_gone_from_the_input_tools(client: TestClient) -> None:
    tools = {t["name"]: t["inputSchema"] for t in call_mcp(client, "tools/list")["tools"]}
    for name in ("act", "act_sequence"):
        properties = tools[name]["properties"]
        assert "based_on_frame" not in properties
        assert {"snapshot_id", "decision", "reason"} <= set(tools[name]["required"])


# --- criterion 5: a decision record for every input call ---------------------------------------


def test_each_input_call_has_a_decision_record_with_the_same_intent_id(
    rig: WorkbenchRig, client: TestClient
) -> None:
    snapshot_id = ready_to_act(rig)
    ok = tool(client, "act", **act(snapshot_id, expect="the gathering bar appears"))
    steps = [{"at_ms": 0, "action": {"action_type": "key_tap", "key": "a"}}]
    sequence = tool(
        client,
        "act_sequence",
        steps=steps,
        snapshot_id=snapshot_id,
        decision="tap a",
        reason="test",
        observe_after_ms=0,
    )
    first, second = rig.decisions.records
    assert [first.intent_id, second.intent_id] == [ok["intent_id"], sequence["intent_id"]]
    assert [first.decision_id, second.decision_id] == [ok["decision_id"], sequence["decision_id"]]
    assert first.kind is DecisionKind.INPUT
    assert first.decider is Issuer.CLAUDE
    assert (first.decision, first.expect) == ("click the tin ore node", "the gathering bar appears")
    assert first.snapshot.snapshot_id == ok["snapshot_id"] == snapshot_id
    assert first.snapshot.run_id == RUN_ID
    assert first.snapshot.frame == FrameRef(frame_id=ok["based_on_frame"])
    audited = [r.intent.intent_id for r in actions(rig) if r.intent is not None]
    assert audited == [first.intent_id, second.intent_id]
    assert all(
        r.intent is not None and r.intent.based_on == first.snapshot.frame for r in actions(rig)
    )


def test_a_refused_call_has_a_decision_record_too(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = ready_to_act(rig)
    tool(client, "release_input")
    result = tool(client, "act", **act(snapshot_id))
    assert (result["outcome"], result["reason"]) == ("rejected", "no_lease")
    (record,) = rig.decisions.records
    (audit,) = actions(rig)
    assert audit.intent is not None
    assert record.intent_id == audit.intent.intent_id == result["intent_id"]


def test_the_record_is_written_before_the_input_layer_sees_the_intent(
    rig: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_id = ready_to_act(rig)
    seen: list[int] = []
    append = rig.decisions.append

    def spy(record: DecisionRecord) -> None:
        seen.append(len(actions(rig)))
        append(record)

    monkeypatch.setattr(rig.decisions, "append", spy)
    tool(client, "act", **act(snapshot_id))
    assert seen == [0]


def test_when_the_record_cannot_be_written_nothing_is_sent(
    rig: WorkbenchRig, client: TestClient
) -> None:
    snapshot_id = ready_to_act(rig)
    rig.decisions.fail = True
    message = tool_error(client, "act", **act(snapshot_id))
    assert "decision log cannot be written" in message
    assert "nothing was sent" in message
    assert rig.input.batches == []
    assert actions(rig) == []


def test_a_decision_too_long_is_refused_before_anything(
    rig: WorkbenchRig, client: TestClient
) -> None:
    snapshot_id = ready_to_act(rig)
    tool_error(client, "act", **act(snapshot_id, decision="x" * 81))
    tool_error(client, "act", **act(snapshot_id, reason=""))
    assert actions(rig) == []
    assert rig.decisions.records == []


# --- criterion 6: decisions without input ------------------------------------------------------


def test_a_wait_is_recorded_without_an_intent(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    snapshot_id = tool(client, "get_state")["snapshot_id"]
    receipt = tool(
        client,
        "record_decision",
        kind="wait",
        snapshot_id=snapshot_id,
        decision="wait for the bar",
        reason="The gathering bar is still filling.",
    )
    (record,) = rig.decisions.records
    assert receipt == {
        "decision_id": record.decision_id,
        "kind": "wait",
        "snapshot_id": snapshot_id,
        "run_id": RUN_ID,
        "frames_saved": True,
        "frames_note": None,
        "clip_dir": None,
        "clip_frames_before": None,
        "clip_frames_after": None,
    }
    assert (record.kind, record.intent_id, record.frames) == (DecisionKind.WAIT, None, ())
    assert rig.input.batches == []


def test_a_probe_only_snapshot_can_back_a_hand_back(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = tool(client, "get_state")["snapshot_id"]  # no game at all
    tool(
        client,
        "record_decision",
        kind="hand_back",
        snapshot_id=snapshot_id,
        decision="ask the user to start the game",
        reason="No client window: the launcher is the user's.",
    )
    assert rig.decisions.records[0].snapshot.states == ("no_window",)


def test_node_done_must_name_its_frames(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    rig.workbench.screenshot()  # pins frame 0
    rig.push()  # frame 1, the snapshot's
    snapshot_id = tool(client, "get_state")["snapshot_id"]
    done = {
        "kind": "node_done",
        "snapshot_id": snapshot_id,
        "decision": "node used up",
        "reason": "The node is gone in two frames in a row.",
    }
    assert "node_done" in tool_error(client, "record_decision", **done)
    assert rig.decisions.records == []
    assert "not been captured" in tool_error(client, "record_decision", **done, frames=[1, 2])
    tool(client, "record_decision", **done, frames=[0, 1])
    assert rig.decisions.records[0].frames == (FrameRef(frame_id=0), FrameRef(frame_id=1))


def test_frames_cannot_be_cited_before_any_capture(rig: WorkbenchRig, client: TestClient) -> None:
    snapshot_id = tool(client, "get_state")["snapshot_id"]  # no game: no frame yet
    message = tool_error(
        client,
        "record_decision",
        kind="give_up",
        snapshot_id=snapshot_id,
        decision="give up",
        reason="nothing to see",
        frames=[0],
    )
    assert "not been captured" in message
    assert rig.decisions.records == []


# --- Codex review of #44 ------------------------------------------------------------------------


def test_a_snapshot_id_from_an_earlier_run_names_nothing(
    rig: WorkbenchRig, client: TestClient
) -> None:
    ready_to_act(rig)
    message = tool_error(client, "act", **act("20261217-090000-old0/0"))
    assert "unknown or expired" in message
    assert actions(rig) == []
    assert rig.decisions.records == []


@pytest.mark.parametrize("value", [False, True, 0])
def test_ids_are_not_coerced_from_other_json_types(
    rig: WorkbenchRig, client: TestClient, value: object
) -> None:
    ready_to_act(rig)
    tool_error(client, "act", **act(value))  # type: ignore[arg-type]
    rig.workbench.get_state()
    base = {"kind": "wait", "snapshot_id": f"{RUN_ID}/1", "decision": "d", "reason": "r"}
    tool_error(client, "record_decision", **base, frames=[True])
    assert actions(rig) == []
    assert rig.decisions.records == []


def test_a_lease_replaced_while_the_record_is_written_does_not_carry_the_input(
    rig: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_id = ready_to_act(rig)
    append = rig.decisions.append

    def slow_write(record: DecisionRecord) -> None:
        rig.workbench.release_input()  # another tool call, while the record is being written
        rig.workbench.acquire_input()
        append(record)

    monkeypatch.setattr(rig.decisions, "append", slow_write)
    result = tool(client, "act", **act(snapshot_id))
    assert (result["outcome"], result["reason"]) == ("rejected", "no_lease")
    assert rig.input.batches == []


def test_a_cut_off_last_line_stops_further_records(rig: WorkbenchRig, tmp_path: Path) -> None:
    rig.see_game()
    snapshot = rig.workbench.get_state().snapshot
    rig.workbench.record_decision(DecisionKind.WAIT, snapshot.snapshot_id, "wait", "testing")
    (record,) = rig.decisions.records
    log = DecisionLog(tmp_path)
    path = log.path_for(datetime.date.today())
    path.write_bytes(b'{"record_type": "decis')  # a write that stopped half-way
    with pytest.raises(OSError, match="incomplete line"):
        log.append(record)
    assert path.read_bytes() == b'{"record_type": "decis'


def test_an_oversized_image_is_left_out_with_a_note(
    rig: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agl_workbench.mcp_tools.MAX_IMAGE_BYTES", 10)
    rig.see_game()
    result = call(client, "get_state", include_image=True)
    assert [c["type"] for c in result["content"]] == ["text", "text"]
    assert "too large" in result["content"][1]["text"]


def test_record_decision_takes_no_input_kind_and_no_unknown_snapshot(
    rig: WorkbenchRig, client: TestClient
) -> None:
    rig.see_game()
    snapshot_id = tool(client, "get_state")["snapshot_id"]
    base = {"snapshot_id": snapshot_id, "decision": "d", "reason": "r"}
    tool_error(client, "record_decision", kind="input", **base)
    assert "unknown or expired" in tool_error(
        client, "record_decision", kind="wait", **(base | {"snapshot_id": f"{RUN_ID}/99"})
    )
    rig.decisions.fail = True
    assert "cannot be written" in tool_error(client, "record_decision", kind="wait", **base)
    assert rig.decisions.records == []


# --- the log on disk ---------------------------------------------------------------------------


def test_the_decision_log_appends_one_line_per_record(rig: WorkbenchRig, tmp_path: Path) -> None:
    rig.see_game()
    snapshot = rig.workbench.get_state().snapshot
    rig.workbench.record_decision(DecisionKind.WAIT, snapshot.snapshot_id, "wait", "testing")
    (record,) = rig.decisions.records
    log = DecisionLog(tmp_path / "decisions")
    log.append(record)
    log.append(record)
    path = log.path_for(datetime.date.today())
    assert path.name == f"decisions-{datetime.date.today():%Y%m%d}.jsonl"
    assert read_jsonl(path) == [record, record]


def test_a_run_id_is_readable() -> None:
    moment = datetime.datetime(2026, 12, 18, 15, 30, 12)
    run_id = new_run_id(moment)
    assert run_id.startswith("20261218-153012-")
    assert len(run_id) == len("20261218-153012-a3f9")
