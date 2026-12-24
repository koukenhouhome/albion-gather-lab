"""The transition watchdog on hand-made snapshots (Issue #66, criterion 1).

The replay of real network trouble from `recordings/i46/s6-06` is in `test_watchdog_real.py`.
"""

import pytest

from agl_agent.state import (
    CLIENT_LAYER,
    GAME_LAYER,
    IN_GAME,
    LOADING,
    MINIMIZED,
    OPERABLE,
    VISIBLE,
    WINDOW_LAYER,
)
from agl_agent.watchdog import (
    DEFAULT_TIMEOUT_S,
    RULE,
    Cause,
    TransitionWatchdog,
    transition_cause,
)
from agl_contracts import (
    DecisionKind,
    FrameRef,
    Issuer,
    LayerResult,
    StateSnapshot,
    Timestamp,
)

RUN = "20261223-120000-ab12"
START_NS = 1_000_000_000_000
SECOND = 1_000_000_000


TIMEOUT = 15.0
"""The tests below check the mechanism at #66's first timeout; the default is checked on its own."""


def at(seconds: float) -> Timestamp:
    """A time `seconds` after the agent started watching."""
    offset = round(seconds * SECOND)
    return Timestamp(monotonic_ns=START_NS + offset, session_ns=offset)


def layer(name: str, state: str | None) -> LayerResult:
    if state is None:
        return LayerResult(layer=name, matched=(), state=None, confidence=None)
    return LayerResult(layer=name, matched=(state,), state=state, confidence=1.0)


WINDOW = layer(WINDOW_LAYER, VISIBLE)
OPERABLE_PATH = (WINDOW, layer(CLIENT_LAYER, IN_GAME), layer(GAME_LAYER, OPERABLE))
UNKNOWN_PATH = (WINDOW, layer(CLIENT_LAYER, None))
LOADING_PATH = (WINDOW, layer(CLIENT_LAYER, LOADING))
MINIMIZED_PATH = (layer(WINDOW_LAYER, MINIMIZED),)
GAME_UNKNOWN_PATH = (WINDOW, layer(CLIENT_LAYER, IN_GAME), layer(GAME_LAYER, None))


class Feed:
    """Snapshots as the main loop would make them: one per new frame, ids counting up."""

    def __init__(self) -> None:
        self.n = 0

    def snapshot(
        self, seconds: float, path: tuple[LayerResult, ...], *, frame_id: int | None = -1
    ) -> StateSnapshot:
        """`frame_id` -1 is a new frame; None is no picture; a number repeats that frame."""
        self.n += 1
        frame = (
            None if frame_id is None else FrameRef(frame_id=self.n if frame_id < 0 else frame_id)
        )
        if path[0].state != VISIBLE:
            frame = None
        return StateSnapshot(
            snapshot_id=f"{RUN}/{self.n}",
            run_id=RUN,
            ts=at(seconds),
            tree_version=8,
            frame=frame,
            path=path,
            elements=(),
        )


def run(
    watchdog: TransitionWatchdog, steps: list[tuple[float, tuple[LayerResult, ...]]]
) -> list[tuple[float, Cause]]:
    """Feed one snapshot per step; return when and why the watchdog fired."""
    feed = Feed()
    fired: list[tuple[float, Cause]] = []
    for seconds, path in steps:
        expiry = watchdog.observe(feed.snapshot(seconds, path))
        if expiry is not None:
            fired.append((seconds, expiry.cause))
    return fired


def every(start: float, stop: float, path: tuple[LayerResult, ...], step: float = 0.25):
    """Snapshots every `step` seconds from `start` up to, not including, `stop`."""
    count = round((stop - start) / step)
    return [(start + i * step, path) for i in range(count)]


@pytest.mark.parametrize(
    ("path", "cause"),
    [
        (OPERABLE_PATH, None),
        (UNKNOWN_PATH, Cause.UNKNOWN),
        (GAME_UNKNOWN_PATH, Cause.UNKNOWN),
        (LOADING_PATH, Cause.LOADING),
        (MINIMIZED_PATH, Cause.NO_PICTURE),
    ],
)
def test_transition_cause(path: tuple[LayerResult, ...], cause: Cause | None) -> None:
    assert transition_cause(Feed().snapshot(0, path)) == cause


def test_default_timeout_covers_the_longest_recorded_reconnect() -> None:
    # recordings/i88/s18-05: a reconnect that recovered by itself was unknown for about 20 s;
    # the timeout is that times 1.5 to 2 (#89, decision 1).
    assert 20 * 1.5 <= DEFAULT_TIMEOUT_S <= 20 * 2


def test_a_transition_that_recovers_in_time_does_not_fire() -> None:
    watchdog = TransitionWatchdog(at(0), TIMEOUT)
    steps = (
        every(0, 10, OPERABLE_PATH)
        + every(10, 16.5, UNKNOWN_PATH)  # the reconnect dim
        + every(16.5, 30, OPERABLE_PATH)
        + every(30, 31, UNKNOWN_PATH)  # fade to black
        + every(31, 33, LOADING_PATH)
        + every(33, 34, UNKNOWN_PATH)
        + every(34, 60, OPERABLE_PATH)
    )
    assert run(watchdog, steps) == []
    assert not watchdog.fired


def test_the_timer_restarts_after_a_settled_frame() -> None:
    # Two transitions of 10 s each, split by one settled frame: neither reaches 15 s.
    watchdog = TransitionWatchdog(at(0), TIMEOUT)
    steps = [*every(0, 10, UNKNOWN_PATH), (10, OPERABLE_PATH), *every(10.25, 20.25, UNKNOWN_PATH)]
    assert run(watchdog, steps) == []


def test_unknown_for_longer_than_the_timeout_fires_once() -> None:
    watchdog = TransitionWatchdog(at(0), TIMEOUT)
    steps = every(0, 5, OPERABLE_PATH) + every(5, 40, UNKNOWN_PATH)
    assert run(watchdog, steps) == [(20, Cause.UNKNOWN)]
    assert watchdog.fired


def test_mixed_unknown_and_loading_count_as_one_transition() -> None:
    watchdog = TransitionWatchdog(at(0), TIMEOUT)
    steps = every(0, 5, UNKNOWN_PATH) + every(5, 10, LOADING_PATH) + every(10, 30, UNKNOWN_PATH)
    assert run(watchdog, steps) == [(15, Cause.UNKNOWN)]


def test_a_stuck_loading_screen_fires() -> None:
    watchdog = TransitionWatchdog(at(0), TIMEOUT)
    assert run(watchdog, every(0, 20, LOADING_PATH)) == [(15, Cause.LOADING)]


def test_no_picture_fires_as_no_picture_not_no_frame() -> None:
    watchdog = TransitionWatchdog(at(0), TIMEOUT)
    steps = every(0, 5, OPERABLE_PATH) + every(5, 25, MINIMIZED_PATH)
    assert run(watchdog, steps) == [(20, Cause.NO_PICTURE)]


def test_it_fires_again_only_after_the_picture_settles() -> None:
    watchdog = TransitionWatchdog(at(0), TIMEOUT)
    steps = every(0, 20, UNKNOWN_PATH) + every(20, 22, OPERABLE_PATH) + every(22, 40, UNKNOWN_PATH)
    assert run(watchdog, steps) == [(15, Cause.UNKNOWN), (37, Cause.UNKNOWN)]


def test_no_new_frame_fires_from_check() -> None:
    watchdog = TransitionWatchdog(at(0), TIMEOUT)
    feed = Feed()
    assert watchdog.observe(feed.snapshot(1, OPERABLE_PATH, frame_id=7)) is None
    # The main loop keeps judging the same frame: no new frame arrives.
    assert watchdog.observe(feed.snapshot(10, OPERABLE_PATH, frame_id=7)) is None
    assert watchdog.check(at(15.9)) is None
    expiry = watchdog.check(at(16))
    assert expiry is not None
    assert expiry.cause is Cause.NO_FRAME
    assert expiry.elapsed_s == pytest.approx(15)
    assert expiry.first is not None
    assert expiry.first.frame == FrameRef(frame_id=7)
    assert watchdog.check(at(30)) is None


def test_the_old_frame_after_a_gap_without_picture_is_not_new() -> None:
    watchdog = TransitionWatchdog(at(0), TIMEOUT)
    feed = Feed()
    assert watchdog.observe(feed.snapshot(1, OPERABLE_PATH, frame_id=7)) is None
    assert watchdog.observe(feed.snapshot(5, MINIMIZED_PATH)) is None
    # Restored, but the capture still hands out frame 7: no new frame since second 1.
    expiry = watchdog.observe(feed.snapshot(16, OPERABLE_PATH, frame_id=7))
    assert expiry is not None
    assert expiry.cause is Cause.NO_FRAME
    assert expiry.elapsed_s == pytest.approx(15)


def test_no_frame_at_all_counts_from_the_start() -> None:
    watchdog = TransitionWatchdog(at(0), TIMEOUT)
    assert watchdog.check(at(14)) is None
    expiry = watchdog.check(at(15))
    assert expiry is not None
    assert expiry.cause is Cause.NO_FRAME
    assert expiry.last is None
    with pytest.raises(ValueError, match="needs a snapshot"):
        expiry.hand_back("decision-1")


def test_a_custom_timeout() -> None:
    watchdog = TransitionWatchdog(at(0), timeout_s=5)
    assert run(watchdog, every(0, 10, UNKNOWN_PATH)) == [(5, Cause.UNKNOWN)]
    with pytest.raises(ValueError, match="positive"):
        TransitionWatchdog(at(0), timeout_s=0)


def test_the_hand_back_decision() -> None:
    watchdog = TransitionWatchdog(at(0), TIMEOUT)
    feed = Feed()
    first = feed.snapshot(2, UNKNOWN_PATH)
    assert watchdog.observe(first) is None
    last = feed.snapshot(17, UNKNOWN_PATH)
    expiry = watchdog.observe(last)
    assert expiry is not None
    record = expiry.hand_back("decision-1")
    assert record.kind is DecisionKind.HAND_BACK
    assert record.decider is Issuer.AGENT
    assert record.intent_id is None
    assert record.snapshot == last
    assert record.ts == at(17)
    assert record.frames == (first.frame, last.frame)
    assert record.reason == f"{RULE}: unknown for 15.0 s since frame 1, timeout 15 s"
