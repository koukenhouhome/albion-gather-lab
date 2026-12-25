"""What a record of the counterattack rules' shadow mode may say (Issue #139)."""

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from agl_contracts import (
    FightAct,
    FightActKind,
    FightDecision,
    FightKey,
    FrameRef,
    Gauge,
    GaugeProblem,
    HudReading,
    Situation,
    TargetReading,
    TargetStanding,
    Timestamp,
    dump_record,
    load_record,
)

AT = datetime(2026, 12, 25, 20, 0, tzinfo=UTC)
UNREAD = Gauge(confidence=0.0, problem=GaugeProblem.NOT_READ)
KNOWN = Gauge(current=95, maximum=171, confidence=0.9)


def reading(*, target: bool = True) -> HudReading:
    return HudReading(
        ts=Timestamp(monotonic_ns=2_000, session_ns=1_000),
        frame=FrameRef(frame_id=7),
        detector="combat_hud",
        version="1",
        situation=Situation.FIGHTING,
        hp=KNOWN,
        mp=UNREAD,
        target=TargetReading(hp=KNOWN, mp=UNREAD, level=3, level_confidence=1.0)
        if target
        else None,
    )


def decision(**overrides: Any) -> FightDecision:
    fields: dict[str, Any] = {
        "run_id": "run",
        "fight": 1,
        "captured_at": AT,
        "rule": "attack_q",
        "key": FightKey.SKILL_Q,
        "reason": "attack_q: Q is ready",
        "standing": TargetStanding.CONFIRMED,
        "q_ready": True,
        "reading": reading(),
    }
    return FightDecision.model_validate(fields | overrides)


def test_records_survive_a_line_of_json() -> None:
    act = FightAct(
        run_id="run",
        fight=1,
        captured_at=AT,
        kind=FightActKind.SKILL,
        amount=14,
        before_frame=FrameRef(frame_id=6),
        reading=reading(),
    )
    for record in (decision(), act):
        assert load_record(dump_record(record)) == record


def test_a_decision_to_stop_presses_nothing() -> None:
    assert decision(key=None, stops=True).stops
    with pytest.raises(ValidationError, match="presses nothing"):
        decision(stops=True)


def test_a_standing_goes_with_a_target_frame() -> None:
    assert decision(key=None, standing=None, reading=reading(target=False)).standing is None
    with pytest.raises(ValidationError, match="only with one"):
        decision(standing=None)
    with pytest.raises(ValidationError, match="only with one"):
        decision(reading=reading(target=False))


def test_the_record_has_no_place_for_an_intent() -> None:
    """Nothing was sent, so there is nothing to match with the input audit log."""
    with pytest.raises(ValidationError):
        decision(intent_id="agent-1")
