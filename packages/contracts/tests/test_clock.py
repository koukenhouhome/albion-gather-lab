"""Timestamps and the session clock (acceptance criterion 1)."""

import pytest
from pydantic import ValidationError

from agl_contracts import SessionClock, Timestamp


class FakeTime:
    def __init__(self, now: int) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now


def test_clock_stamps_monotonic_and_session_time() -> None:
    fake = FakeTime(5_000)
    clock = SessionClock(now_ns=fake)
    fake.now = 7_500

    assert clock.started_ns == 5_000
    assert clock.stamp() == Timestamp(monotonic_ns=7_500, session_ns=2_500)


def test_clock_rejects_time_before_session_start() -> None:
    fake = FakeTime(5_000)
    clock = SessionClock(now_ns=fake)
    fake.now = 4_999

    with pytest.raises(ValueError, match="backwards"):
        clock.stamp()


def test_default_clock_uses_real_monotonic_time() -> None:
    clock = SessionClock()
    first, second = clock.stamp(), clock.stamp()

    assert first.monotonic_ns >= clock.started_ns
    assert second.session_ns >= first.session_ns


@pytest.mark.parametrize(
    ("monotonic_ns", "session_ns"),
    [(-1, 0), (10, -1), (10, 11)],
    ids=["negative-monotonic", "negative-session", "session-after-monotonic"],
)
def test_timestamp_rejects_impossible_values(monotonic_ns: int, session_ns: int) -> None:
    with pytest.raises(ValidationError):
        Timestamp(monotonic_ns=monotonic_ns, session_ns=session_ns)


def test_timestamp_rejects_float_nanoseconds() -> None:
    with pytest.raises(ValidationError):
        Timestamp.model_validate_json('{"monotonic_ns": 1.5, "session_ns": 0}')
