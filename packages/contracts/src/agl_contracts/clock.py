"""Timestamps: monotonic clock time plus session-relative time, both in integer nanoseconds.

Integer nanoseconds avoid float rounding, so a timestamp survives a JSON round trip exactly.
"""

import time
from collections.abc import Callable
from typing import Annotated, Self

from pydantic import Field, model_validator

from agl_contracts._model import ContractModel

type NonNegativeInt = Annotated[int, Field(ge=0)]


class Timestamp(ContractModel):
    """When something happened, on the monotonic clock and relative to the session start."""

    monotonic_ns: NonNegativeInt
    """Value of `time.monotonic_ns()`; only comparable within one boot of one machine."""
    session_ns: NonNegativeInt
    """Nanoseconds since the session started."""

    @model_validator(mode="after")
    def _session_within_monotonic(self) -> Self:
        # The session started at monotonic_ns - session_ns, which cannot be negative.
        if self.session_ns > self.monotonic_ns:
            raise ValueError("session_ns cannot exceed monotonic_ns")
        return self


class SessionClock:
    """Stamps records with monotonic and session-relative time.

    `now_ns` is injectable so tests can drive time by hand instead of sleeping.
    """

    def __init__(self, now_ns: Callable[[], int] = time.monotonic_ns) -> None:
        self._now_ns = now_ns
        self._started_ns = now_ns()
        if self._started_ns < 0:
            raise ValueError("clock returned a negative start time")

    @property
    def started_ns(self) -> int:
        """Monotonic time at which the session started."""
        return self._started_ns

    def stamp(self) -> Timestamp:
        """Return the current time as a `Timestamp`."""
        now = self._now_ns()
        if now < self._started_ns:
            raise ValueError("clock went backwards past the session start")
        return Timestamp(monotonic_ns=now, session_ns=now - self._started_ns)
