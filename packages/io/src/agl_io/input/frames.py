"""Frame-referenced checks: has the target changed since the frame a decision was based on?

ADR 0004: a request names the frame it was based on; if the target region changed more than a
threshold since then, the input layer refuses. Issue #6 decision 7 fixed the first measure: the
mean absolute grey-level difference of a square around the target point. Issue #25 compares it
with measures that ignore lighting changes; all of them live here so the input layer and the
offline report (`agl_io.framereport`) compute exactly the same numbers.
"""

import threading
from collections import OrderedDict
from typing import Final, Literal, get_args

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_contracts import ClientPoint, FrameRef
from agl_io.capture import Frame, FrameSource

type Grey = NDArray[np.float32]

type ChangeMeasure = Literal[
    "grey_mad", "global_offset_mad", "local_offset_mad", "ssim", "edge_mad"
]
"""How a target region's change is measured (Issue #25, options A-D); larger means more changed.

- `grey_mad` (A): mean absolute grey difference, 0-255.
- `global_offset_mad` (B): the same after subtracting the change of the whole frame's mean grey.
- `local_offset_mad` (B, variant): the same after subtracting the change of the region's own mean.
- `ssim` (C): 1 - mean structural similarity (Wang et al. 2004), 0-2; ignores brightness and
  contrast changes to a large degree.
- `edge_mad` (D): mean absolute difference of Sobel gradient magnitudes.
"""
CHANGE_MEASURES: Final[tuple[ChangeMeasure, ...]] = get_args(ChangeMeasure.__value__)

# ITU-R BT.601 luma weights, in BGR(A) channel order.
_GREY_WEIGHTS = np.array([0.114, 0.587, 0.299], dtype=np.float32)
_MEAN_STRIDE: Final = 4
"""The whole-frame mean grey reads every 4th pixel each way: same value to ~0.1, 16x faster."""
# SSIM constants from the paper: 11x11 Gaussian window, sigma 1.5, K1 = 0.01, K2 = 0.03, L = 255.
_SSIM_SIGMA: Final = 1.5
_SSIM_C1: Final = (0.01 * 255) ** 2
_SSIM_C2: Final = (0.03 * 255) ** 2


def grey(pixels: NDArray[np.uint8]) -> Grey:
    """Luma of BGR or BGRA pixels, float32."""
    return pixels[..., :3].astype(np.float32) @ _GREY_WEIGHTS


def mean_grey(pixels: NDArray[np.uint8]) -> float:
    """Mean luma of a whole frame (sampled on a 4-pixel grid)."""
    return float(grey(pixels[::_MEAN_STRIDE, ::_MEAN_STRIDE]).mean())


def region_box(at: ClientPoint, size: int, width: int, height: int) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the `size` square around `at`, clipped to a `width` x `height` frame."""
    half = size // 2
    x0, y0 = max(0, at.x - half), max(0, at.y - half)
    x1, y1 = min(width, at.x - half + size), min(height, at.y - half + size)
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"{at!r} is outside the frame")
    return x0, y0, x1, y1


def _blur(image: Grey) -> Grey:
    blurred = cv2.GaussianBlur(image, (11, 11), _SSIM_SIGMA, borderType=cv2.BORDER_REFLECT)
    return np.asarray(blurred, dtype=np.float32)


def _ssim(a: Grey, b: Grey) -> float:
    mu_a, mu_b = _blur(a), _blur(b)
    var_a = _blur(a * a) - mu_a * mu_a
    var_b = _blur(b * b) - mu_b * mu_b
    cov = _blur(a * b) - mu_a * mu_b
    numerator = (2 * mu_a * mu_b + _SSIM_C1) * (2 * cov + _SSIM_C2)
    denominator = (mu_a * mu_a + mu_b * mu_b + _SSIM_C1) * (var_a + var_b + _SSIM_C2)
    return float((numerator / denominator).mean())


def _gradient(image: Grey) -> Grey:
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT)
    return np.asarray(cv2.magnitude(gx, gy), dtype=np.float32)


def crop_change(measure: ChangeMeasure, a: Grey, b: Grey, frame_offset: float = 0.0) -> float:
    """Change between two grey crops of the same region; `frame_offset` is the whole frame's mean
    grey after minus before (used by `global_offset_mad` only)."""
    if a.shape != b.shape:
        raise ValueError("crops differ in size")
    match measure:
        case "grey_mad":
            return float(np.abs(b - a).mean())
        case "global_offset_mad":
            return float(np.abs(b - a - frame_offset).mean())
        case "local_offset_mad":
            return float(np.abs((b - b.mean()) - (a - a.mean())).mean())
        case "ssim":
            return 1.0 - _ssim(a, b)
        case "edge_mad":
            return float(np.abs(_gradient(b) - _gradient(a)).mean())


def region_change(
    before: Frame,
    after: Frame,
    at: ClientPoint,
    size: int,
    measure: ChangeMeasure = "grey_mad",
) -> float:
    """How much the `size` square around `at` (clipped to the frame) changed, by `measure`.
    Both frames must have the same size."""
    if before.pixels.shape != after.pixels.shape:
        raise ValueError("frames differ in size")
    height, width = before.pixels.shape[:2]
    x0, y0, x1, y1 = region_box(at, size, width, height)
    a = grey(before.pixels[y0:y1, x0:x1])
    b = grey(after.pixels[y0:y1, x0:x1])
    offset = 0.0
    if measure == "global_offset_mad":
        offset = mean_grey(after.pixels) - mean_grey(before.pixels)
    return crop_change(measure, a, b, offset)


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
