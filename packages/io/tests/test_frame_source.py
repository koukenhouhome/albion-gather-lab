"""Frame source interface: newest frame only, no queue (acceptance criterion 2)."""

import threading

import numpy as np
import pytest

from agl_contracts import ClientGeometry, CoordinateSpace, ScreenPoint, SessionClock
from agl_io.capture import Frame, FrameSource, LatestFrameSlot
from agl_io.testing import FakeFrameSource, gradient

GEOMETRY = ClientGeometry(origin=ScreenPoint(x=10, y=20), width=8, height=6, dpi=96)


class TickClock:
    """A monotonic clock that advances 1 ms per reading."""

    def __init__(self) -> None:
        self.now = 1_000_000_000

    def __call__(self) -> int:
        self.now += 1_000_000
        return self.now


def started_source() -> FakeFrameSource:
    source = FakeFrameSource(SessionClock(TickClock()))
    source.start()
    return source


def test_fake_source_satisfies_the_protocol() -> None:
    source: FrameSource = FakeFrameSource()
    assert source.source == "fake"


def test_nothing_before_the_first_frame() -> None:
    source = started_source()

    assert source.latest() is None
    assert source.wait_newer(None, timeout=0.01) is None


def test_frame_metadata_declares_client_space_geometry_and_source() -> None:
    source = started_source()
    source.push(gradient(6, 8), GEOMETRY, present_ns=1_000_500_000)

    frame = source.latest()

    assert frame is not None
    meta = frame.meta
    assert (meta.frame_id, meta.source, meta.space) == (0, "fake", CoordinateSpace.CLIENT_PX)
    assert meta.geometry == GEOMETRY
    assert frame.pixels.shape == (6, 8, 4)
    assert frame.latency_ns == meta.ts.monotonic_ns - 1_000_500_000


def test_pixels_are_a_read_only_copy() -> None:
    source = started_source()
    buffer = gradient(6, 8)
    source.push(buffer, GEOMETRY)
    buffer[...] = 0  # the backend reuses its buffer for the next frame

    frame = source.latest()

    assert frame is not None
    assert frame.pixels[5, 7, 0] == 7
    with pytest.raises(ValueError, match="read-only"):
        frame.pixels[0, 0, 0] = 1


def test_slow_consumer_gets_only_the_newest_frame() -> None:
    source = started_source()
    for _ in range(5):
        source.push(gradient(6, 8), GEOMETRY)

    frame = source.wait_newer(None, timeout=0.01)

    # Frames 0-3 were replaced, not queued; the id gap shows how many were skipped.
    assert frame is not None
    assert frame.meta.frame_id == 4
    assert source.wait_newer(4, timeout=0.01) is None
    assert source.stats().published == 5


def test_wait_newer_wakes_up_on_a_new_frame() -> None:
    source = started_source()
    source.push(gradient(6, 8), GEOMETRY)
    received: list[Frame | None] = []
    waiter = threading.Thread(target=lambda: received.append(source.wait_newer(0, timeout=5)))
    waiter.start()

    source.push(gradient(6, 8), GEOMETRY)
    waiter.join(timeout=5)

    assert [f.meta.frame_id for f in received if f is not None] == [1]


def test_stop_wakes_waiters_and_is_idempotent() -> None:
    source = started_source()
    received: list[Frame | None] = []
    waiter = threading.Thread(target=lambda: received.append(source.wait_newer(None, timeout=5)))
    waiter.start()

    source.stop()
    source.stop()
    waiter.join(timeout=5)

    assert received == [None]
    assert source.stopped


def test_a_source_starts_once() -> None:
    source = started_source()

    with pytest.raises(RuntimeError, match="already started"):
        source.start()


def test_a_stopped_source_cannot_start() -> None:
    source = FakeFrameSource()
    source.stop()

    with pytest.raises(RuntimeError, match="already started or stopped"):
        source.start()
    assert not source.started


def test_context_manager_starts_and_stops() -> None:
    with FakeFrameSource() as source:
        assert source.started
    assert source.stopped


def test_frame_rejects_pixels_that_do_not_match_the_metadata() -> None:
    source = started_source()
    source.push(gradient(6, 8), GEOMETRY)
    frame = source.latest()
    assert frame is not None
    wrong = np.zeros((6, 9, 4), dtype=np.uint8)
    wrong.flags.writeable = False

    with pytest.raises(ValueError, match="expected uint8"):
        Frame(meta=frame.meta, pixels=wrong)


def test_frame_rejects_writable_pixels() -> None:
    source = started_source()
    source.push(gradient(6, 8), GEOMETRY)
    frame = source.latest()
    assert frame is not None

    with pytest.raises(ValueError, match="read-only"):
        Frame(meta=frame.meta, pixels=gradient(6, 8))


def test_slot_close_returns_the_frame_already_there() -> None:
    slot = LatestFrameSlot()
    source = started_source()
    source.push(gradient(6, 8), GEOMETRY)
    frame = source.latest()
    assert frame is not None
    slot.put(frame)
    slot.close()

    assert slot.wait_newer(None, timeout=1) is frame
    assert slot.wait_newer(frame.meta.frame_id, timeout=1) is None
