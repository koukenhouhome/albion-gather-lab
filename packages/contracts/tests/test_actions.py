"""The input actions of Issue #6 (acceptance criterion 1): shapes and limits."""

from collections.abc import Callable

import pytest
from pydantic import ValidationError

from agl_contracts import (
    MAX_HOLD_MS,
    MAX_SEQUENCE_MS,
    MAX_SEQUENCE_STEPS,
    ActionIntent,
    ActionSequence,
    ClientPoint,
    FrameRef,
    Issuer,
    Key,
    KeyChord,
    KeyHold,
    KeyTap,
    MouseDrag,
    MouseHold,
    MouseWheel,
    TimedStep,
    Timestamp,
)

P = ClientPoint(x=10, y=20)


def test_sequence_steps_must_be_ordered() -> None:
    with pytest.raises(ValidationError, match="ordered"):
        ActionSequence(
            steps=(
                TimedStep(at_ms=20, action=KeyTap(scan_code=0x11)),
                TimedStep(at_ms=10, action=KeyTap(scan_code=0x11)),
            )
        )


def test_sequence_cannot_nest() -> None:
    inner = ActionSequence(steps=(TimedStep(at_ms=0, action=KeyTap(scan_code=0x11)),))
    with pytest.raises(ValidationError):
        TimedStep.model_validate({"at_ms": 0, "action": inner.model_dump()})


@pytest.mark.parametrize(
    "build",
    [
        lambda: ActionSequence(steps=()),
        lambda: ActionSequence(
            steps=tuple(
                TimedStep(at_ms=0, action=KeyTap(scan_code=0x11))
                for _ in range(MAX_SEQUENCE_STEPS + 1)
            )
        ),
        lambda: TimedStep(at_ms=MAX_SEQUENCE_MS + 1, action=KeyTap(scan_code=0x11)),
        lambda: KeyHold(scan_code=0x11, duration_ms=MAX_HOLD_MS + 1),
        lambda: KeyHold(scan_code=0x11, duration_ms=0),
        lambda: MouseHold(at=P, duration_ms=MAX_HOLD_MS + 1),
        lambda: MouseDrag(start=P, end=P, duration_ms=-1),
        lambda: MouseWheel(at=P, clicks=0),
        lambda: MouseWheel(at=P, clicks=21),
        lambda: KeyChord(keys=(Key(scan_code=0x1D),)),
        lambda: KeyChord(keys=(Key(scan_code=0x1D), Key(scan_code=0x1D))),
        lambda: KeyTap(scan_code=0),
        lambda: KeyTap(scan_code=0x100),
    ],
    ids=[
        "empty-sequence",
        "too-many-steps",
        "step-too-late",
        "key-hold-too-long",
        "key-hold-zero",
        "mouse-hold-too-long",
        "drag-negative",
        "wheel-zero",
        "wheel-too-far",
        "chord-one-key",
        "chord-repeated-key",
        "scan-code-zero",
        "scan-code-too-big",
    ],
)
def test_out_of_range_actions_are_rejected(build: Callable[[], object]) -> None:
    with pytest.raises(ValidationError):
        build()


def test_intent_accepts_a_sequence() -> None:
    intent = ActionIntent(
        intent_id="i",
        ts=Timestamp(monotonic_ns=5, session_ns=0),
        issuer=Issuer.CLAUDE,
        based_on=FrameRef(frame_id=1),
        action=ActionSequence(steps=(TimedStep(at_ms=0, action=KeyTap(scan_code=0x39)),)),
    )

    assert intent.action.action_type == "sequence"
