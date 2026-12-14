"""Action rate limits: a token bucket plus a hard cap per second (Issue #6, decision 3).

Counting: one action is one token (a click is press and release, a drag ignores its moves); each
step of a timed sequence is one token. No random delay is ever added (ADR 0001): these limits stop
a runaway program, they do not imitate a person.
"""

from collections import deque
from collections.abc import Sequence
from typing import Final

from agl_io.input.config import HARD_RATE_LIMIT_PER_S

_SECOND_NS: Final = 1_000_000_000


class TokenBucket:
    """Refills `rate_per_s` tokens per second up to `capacity`; starts full."""

    def __init__(self, rate_per_s: float, capacity: int, now_ns: int) -> None:
        self._rate = rate_per_s
        self._capacity = capacity
        self._tokens = float(capacity)
        self._at_ns = now_ns

    def available(self, now_ns: int) -> float:
        self._refill(now_ns)
        return self._tokens

    def take(self, count: int, now_ns: int) -> bool:
        """Take `count` tokens if all of them are there; otherwise take none."""
        self._refill(now_ns)
        if count > self._tokens:
            return False
        self._tokens -= count
        return True

    def _refill(self, now_ns: int) -> None:
        elapsed = max(0, now_ns - self._at_ns)
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate / _SECOND_NS)
        self._at_ns = max(self._at_ns, now_ns)


class HardRateCap:
    """At most `HARD_RATE_LIMIT_PER_S` actions in any one-second window.

    The limit is a module constant, not a parameter: no configuration reaches it.
    """

    def __init__(self) -> None:
        self._starts: deque[int] = deque()

    def admits(self, planned_ns: Sequence[int], now_ns: int) -> bool:
        """Whether actions starting at `planned_ns` (sorted, all >= now) keep every window legal."""
        self._forget(now_ns)
        times = [*self._starts, *planned_ns]
        left = 0
        for right, t in enumerate(times):
            while t - times[left] >= _SECOND_NS:
                left += 1
            if right - left + 1 > HARD_RATE_LIMIT_PER_S:
                return False
        return True

    def record(self, start_ns: int) -> None:
        self._starts.append(start_ns)

    def _forget(self, now_ns: int) -> None:
        while self._starts and now_ns - self._starts[0] >= _SECOND_NS:
            self._starts.popleft()
