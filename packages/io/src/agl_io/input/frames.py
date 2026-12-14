"""Frame-referenced checks: has the target changed since the frame a decision was based on?

ADR 0004: a request names the frame it was based on; if the target region changed more than a
threshold since then, the input layer refuses. Issue #6 decision 7 fixes the measure: the mean
absolute grey-level difference of a square around the target point.
"""

import threading
from collections import OrderedDict

import numpy as np
from numpy.typing import NDArray

from agl_contracts import ClientPoint, FrameRef
from agl_io.capture import Frame, FrameSource

# ITU-R BT.601 luma weights, in BGRA channel order.
_GREY_WEIGHTS = np.array([0.114, 0.587, 0.299], dtype=np.float32)


def _grey(pixels: NDArray[np.uint8]) -> NDArray[np.float32]:
    return pixels[..., :3].astype(np.float32) @ _GREY_WEIGHTS


def region_change(before: Frame, after: Frame, at: ClientPoint, size: int) -> float:
    """Mean absolute grey difference (0-255) of the `size` square around `at`, clipped to the
    frame. Both frames must have the same size."""
    if before.pixels.shape != after.pixels.shape:
        raise ValueError("frames differ in size")
    height, width = before.pixels.shape[:2]
    half = size // 2
    x0, y0 = max(0, at.x - half), max(0, at.y - half)
    x1, y1 = min(width, at.x - half + size), min(height, at.y - half + size)
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"{at!r} is outside the frame")
    a = _grey(before.pixels[y0:y1, x0:x1])
    b = _grey(after.pixels[y0:y1, x0:x1])
    return float(np.abs(a - b).mean())


class PinnedFrames:
    """A `FrameLookup` over a frame source that also remembers frames a caller pinned.

    The source keeps only its newest frame (ADR 0005). A caller that decides on a frame pins it,
    so the input layer can compare against it later. Bounded: the oldest pins drop out.
    """

    def __init__(self, source: FrameSource, capacity: int = 8) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._source = source
        self._capacity = capacity
        self._pinned: OrderedDict[int, Frame] = OrderedDict()
        self._lock = threading.Lock()

    def pin(self, frame: Frame) -> FrameRef:
        with self._lock:
            self._pinned[frame.meta.frame_id] = frame
            self._pinned.move_to_end(frame.meta.frame_id)
            while len(self._pinned) > self._capacity:
                self._pinned.popitem(last=False)
        return frame.meta.ref

    def frame(self, ref: FrameRef) -> Frame | None:
        with self._lock:
            pinned = self._pinned.get(ref.frame_id)
        if pinned is not None:
            return pinned
        latest = self._source.latest()
        return latest if latest is not None and latest.meta.frame_id == ref.frame_id else None

    def latest(self) -> Frame | None:
        return self._source.latest()

    def wait_newer(self, after: int | None, timeout: float) -> Frame | None:
        return self._source.wait_newer(after, timeout)
