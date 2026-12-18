"""State snapshots and decision records (Issue #44, criterion 1)."""

from typing import Any

import pytest
from pydantic import ValidationError

from agl_contracts import (
    MAX_DECISION_CHARS,
    SCHEMA_VERSION,
    DecisionKind,
    DecisionRecord,
    FrameRef,
    Issuer,
    LayerResult,
    StateSnapshot,
    Timestamp,
)

TS = Timestamp(monotonic_ns=5_000, session_ns=1_000)
VISIBLE = LayerResult(layer="window", matched=("visible",), state="visible", confidence=1.0)
UNKNOWN = LayerResult(layer="client", matched=(), state=None, confidence=None)


def snapshot(**overrides: Any) -> StateSnapshot:
    fields: dict[str, Any] = {
        "snapshot_id": "run/0",
        "run_id": "run",
        "ts": TS,
        "tree_version": 1,
        "frame": FrameRef(frame_id=7),
        "path": (VISIBLE,),
        "elements": (),
    }
    return StateSnapshot.model_validate(fields | overrides)


def decision(**overrides: Any) -> DecisionRecord:
    fields: dict[str, Any] = {
        "decision_id": "d1",
        "ts": TS,
        "decider": Issuer.CLAUDE,
        "kind": DecisionKind.INPUT,
        "intent_id": "claude-1",
        "snapshot": snapshot(),
        "decision": "click",
        "reason": "because",
    }
    return DecisionRecord.model_validate(fields | overrides)


def test_new_records_carry_type_and_the_current_version() -> None:
    assert SCHEMA_VERSION == 4
    assert (snapshot().record_type, snapshot().schema_version) == ("state_snapshot", 4)
    assert (decision().record_type, decision().schema_version) == ("decision", 4)


def test_a_layer_is_decided_by_exactly_one_matching_state() -> None:
    assert not VISIBLE.unknown
    assert UNKNOWN.unknown
    assert LayerResult(layer="l", matched=("a", "b"), state=None, confidence=None).unknown


@pytest.mark.parametrize(
    "fields",
    [
        {"matched": ("a",), "state": None, "confidence": None},
        {"matched": ("a",), "state": "b", "confidence": 1.0},
        {"matched": ("a",), "state": "a", "confidence": None},
        {"matched": ("a", "b"), "state": "a", "confidence": 1.0},
        {"matched": (), "state": None, "confidence": 0.5},
        {"matched": ("a",), "state": "a", "confidence": 1.5},
    ],
)
def test_an_inconsistent_layer_is_refused(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        LayerResult.model_validate({"layer": "l", **fields})


def test_only_the_last_layer_may_be_unknown() -> None:
    assert snapshot(path=(VISIBLE, UNKNOWN)).states == ("visible",)
    with pytest.raises(ValidationError, match="only the last"):
        snapshot(path=(UNKNOWN, VISIBLE))
    with pytest.raises(ValidationError):
        snapshot(path=())


def test_a_snapshot_id_belongs_to_its_run() -> None:
    with pytest.raises(ValidationError, match="run_id"):
        snapshot(snapshot_id="other/0")
    with pytest.raises(ValidationError, match="run_id"):
        snapshot(snapshot_id="run0")


def test_a_probe_only_snapshot_has_no_frame() -> None:
    assert snapshot(frame=None).frame is None


def test_input_decisions_and_intent_ids_go_together() -> None:
    with pytest.raises(ValidationError, match="intent_id"):
        decision(intent_id=None)
    with pytest.raises(ValidationError, match="intent_id"):
        decision(kind=DecisionKind.WAIT)
    assert decision(kind=DecisionKind.WAIT, intent_id=None).intent_id is None


def test_input_needs_a_snapshot_with_a_frame() -> None:
    with pytest.raises(ValidationError, match="frame"):
        decision(snapshot=snapshot(frame=None))


def test_node_done_names_its_frames() -> None:
    done = {"kind": DecisionKind.NODE_DONE, "intent_id": None}
    with pytest.raises(ValidationError, match="node_done"):
        decision(**done)
    assert decision(**done, frames=(FrameRef(frame_id=3),)).frames == (FrameRef(frame_id=3),)


@pytest.mark.parametrize(
    "fields",
    [{"decision": ""}, {"decision": "x" * (MAX_DECISION_CHARS + 1)}, {"reason": ""}],
)
def test_decision_and_reason_are_short_and_present(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        decision(**fields)
