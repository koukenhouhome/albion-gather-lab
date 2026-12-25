"""What a zone reading may say (Issue #92)."""

from typing import Any

import pytest
from pydantic import ValidationError

from agl_contracts import FrameRef, Timestamp, ZoneProblem, ZoneReading, ZoneSource

KNOWN: dict[str, Any] = {
    "name": "Steppe Cross",
    "tier": 2,
    "confidence": 0.9,
    "source": ZoneSource.PICTURE,
}


def reading(**fields: Any) -> ZoneReading:
    fixed = {
        "ts": Timestamp(monotonic_ns=2_000, session_ns=1_000),
        "frame": FrameRef(frame_id=7),
        "detector": "zone_line",
        "version": "1",
    }
    return ZoneReading.model_validate(fixed | fields)


def test_a_zone_is_known_or_there_is_a_reason() -> None:
    assert reading(**KNOWN).known
    assert reading(**(KNOWN | {"tier": None})).known  # its numeral could not be read
    unknown = reading(problem=ZoneProblem.CONFIRMING, text="Steppe Cross")
    assert not unknown.known
    assert unknown.name is None


@pytest.mark.parametrize(
    "fields",
    [
        {},  # neither a zone nor a reason
        KNOWN | {"name": None},
        KNOWN | {"name": ""},
        KNOWN | {"source": None},
        KNOWN | {"tier": 9},
        KNOWN | {"problem": ZoneProblem.NOT_SHOWN},
        {"problem": ZoneProblem.NOT_SHOWN, "confidence": 0.5},
        {"problem": ZoneProblem.CONFIRMING, "name": "Steppe Cross"},
        {"problem": ZoneProblem.LEARNING, "tier": 2},
    ],
)
def test_a_half_known_zone_is_refused(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        reading(**fields)
