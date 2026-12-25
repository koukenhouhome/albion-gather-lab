"""What a HUD reading, a hit and an avatar baseline may say (Issues #134 and #135)."""

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from agl_contracts import (
    AvatarBaseline,
    FrameRef,
    Gauge,
    GaugeProblem,
    HitEvent,
    HudReading,
    Situation,
    TargetReading,
    Timestamp,
)

TS = Timestamp(monotonic_ns=2_000, session_ns=1_000)
KNOWN = Gauge(current=2278, maximum=2307, confidence=0.9)
UNREAD = Gauge(confidence=0.0, problem=GaugeProblem.NOT_READ)
TARGET = TargetReading(hp=KNOWN, mp=UNREAD, level=3, level_confidence=1.0)


def reading(**overrides: Any) -> HudReading:
    fields: dict[str, Any] = {
        "ts": TS,
        "frame": FrameRef(frame_id=7),
        "detector": "combat_hud",
        "version": "1",
        "situation": Situation.NO_TARGET,
        "hp": KNOWN,
        "mp": UNREAD,
    }
    return HudReading.model_validate(fields | overrides)


def hit(**overrides: Any) -> HitEvent:
    fields: dict[str, Any] = {
        "hit_id": "run/hit-1",
        "ts": TS,
        "frame": FrameRef(frame_id=7),
        "before_frame": FrameRef(frame_id=6),
        "hp_before": 2307,
        "hp_after": 2278,
        "maximum": 2307,
        "damage": 29,
        "flash": True,
        "target_shown": False,
        "target_hp": None,
        "confidence": 0.9,
    }
    return HitEvent.model_validate(fields | overrides)


@pytest.mark.parametrize(
    "fields",
    [
        {"current": 5, "confidence": 0.9},
        {"current": 9, "maximum": 5, "confidence": 0.9},
        {"current": 5, "maximum": 9, "confidence": 0.0, "problem": GaugeProblem.BAD_FORMAT},
        {"confidence": 0.5, "problem": GaugeProblem.BAD_FORMAT},
    ],
    ids=["one-number", "over-maximum", "unknown-with-numbers", "unknown-with-confidence"],
)
def test_a_gauge_has_both_numbers_or_a_reason(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Gauge.model_validate(fields)


def test_a_reading_without_the_hud_has_nothing_to_say() -> None:
    assert reading(situation=None, hp=None, mp=None).situation is None
    with pytest.raises(ValidationError, match="exactly while the HUD is up"):
        reading(situation=None)
    with pytest.raises(ValidationError, match="exactly while the HUD is up"):
        reading(hp=None)


@pytest.mark.parametrize(
    ("situation", "target", "fine"),
    [
        (Situation.NO_TARGET, None, True),
        (Situation.NO_TARGET, TARGET, False),
        (Situation.SELECTED, TARGET, True),
        (Situation.SELECTED, None, False),
        (Situation.FIGHTING, TARGET, True),
        (Situation.FIGHTING, None, True),
    ],
)
def test_the_situation_fits_the_target_frame(
    situation: Situation, target: TargetReading | None, fine: bool
) -> None:
    if fine:
        assert reading(situation=situation, target=target).target == target
    else:
        with pytest.raises(ValidationError):
            reading(situation=situation, target=target)


@pytest.mark.parametrize(
    "overrides",
    [
        {"damage": 30},
        {"hp_after": None},
        {"before_frame": None},
        {"damage": None, "flash": False},
        {"target_shown": True},
    ],
    ids=["wrong-sum", "no-after", "no-frame-before", "nothing-seen", "no-target-health"],
)
def test_a_hit_adds_up(overrides: dict[str, Any]) -> None:
    assert hit().damage == 29
    with pytest.raises(ValidationError):
        hit(**overrides)


def test_a_red_portrait_alone_is_a_hit_without_a_number() -> None:
    event = hit(damage=None, hp_before=None, hp_after=None, maximum=None, before_frame=None)
    assert (event.damage, event.flash) == (None, True)


def test_a_baseline_needs_times_with_an_offset() -> None:
    fields: dict[str, Any] = {
        "baseline_id": "run-f7",
        "run_id": "run",
        "ts": TS,
        "frame": FrameRef(frame_id=7),
        "taken_at": datetime(2026, 12, 25, 1, 0, tzinfo=UTC),
        "last_seen_at": datetime(2026, 12, 25, 1, 0, tzinfo=UTC),
        "redness": 28.0,
    }
    assert AvatarBaseline.model_validate(fields).redness == 28.0
    with pytest.raises(ValidationError, match="timezone"):
        AvatarBaseline.model_validate(fields | {"taken_at": datetime(2026, 12, 25, 1, 0)})
