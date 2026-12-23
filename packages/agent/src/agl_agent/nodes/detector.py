"""The node detector interface and the live path from a captured frame to node observations.

Pure Python plus NumPy: no Ultralytics here, so CI tests the live path with a fake detector
(`agl_agent.nodes.testing`). The V2 implementation is `agl_agent.nodes.ultralytics_detector`.

Coordinates: a captured frame covers exactly the client area, so pixel (x, y) of the image the
detector sees is `ClientPoint(x, y)` (`agl_io.capture.Frame`). The detector reports boxes in the
image's pixels; `observe_frame` only clamps them to the frame and labels them as client pixels.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from agl_contracts import ClientBox, DetectedNode, NodeObservations, SessionClock
from agl_io.capture import Frame

DEFAULT_MIN_CONFIDENCE = 0.25
"""Floor of the live path (Issue #87, decision 4): low on purpose, the decider filters further."""

type BgrImage = NDArray[np.uint8]
"""BGR pixels, shape (height, width, 3): what OpenCV and Ultralytics take."""


@dataclass(frozen=True, slots=True)
class RawDetection:
    """One box as a detector reports it, in the pixels of the image it was given."""

    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class NodeDetector(Protocol):
    """Finds resource nodes in one BGR image."""

    @property
    def model(self) -> str:
        """The model's asset id, e.g. "tin_ore_v2"."""
        ...

    @property
    def model_version(self) -> str:
        """Names the exact weights, e.g. "sha256:b6952cec960e"."""
        ...

    @property
    def names(self) -> Mapping[int, str]:
        """Class id -> class name."""
        ...

    @property
    def min_confidence(self) -> float:
        """Detections below this are dropped by the detector itself."""
        ...

    def detect(self, image: BgrImage) -> Sequence[RawDetection]:
        """Every detection at or above `min_confidence`, in image pixels."""
        ...


def bgra_to_bgr(pixels: NDArray[np.uint8]) -> BgrImage:
    """Drop the alpha channel of a captured frame; a contiguous copy, the frame stays untouched."""
    if pixels.ndim != 3 or pixels.shape[2] != 4:
        raise ValueError(f"expected BGRA pixels (h, w, 4), got shape {pixels.shape}")
    return np.ascontiguousarray(pixels[:, :, :3])


def observe_frame(
    detector: NodeDetector,
    frame: Frame,
    clock: SessionClock,
    *,
    perf_ns: Callable[[], int] = time.perf_counter_ns,
) -> NodeObservations:
    """Run the detector on one captured frame and return what it found (Issue #87).

    `inference_ms` covers the colour conversion, the detector and building the boxes.
    """
    start = perf_ns()
    raw = detector.detect(bgra_to_bgr(frame.pixels))
    width, height = frame.meta.width, frame.meta.height
    nodes: list[DetectedNode] = []
    for detection in raw:
        if detection.confidence < detector.min_confidence:
            continue
        x1, x2 = (min(max(v, 0.0), float(width)) for v in (detection.x1, detection.x2))
        y1, y2 = (min(max(v, 0.0), float(height)) for v in (detection.y1, detection.y2))
        if x2 <= x1 or y2 <= y1:
            continue  # nothing left inside the frame
        nodes.append(
            DetectedNode(
                label=detector.names[detection.class_id],
                box=ClientBox(x1=x1, y1=y1, x2=x2, y2=y2),
                confidence=min(detection.confidence, 1.0),
            )
        )
    nodes.sort(key=lambda node: node.confidence, reverse=True)
    elapsed_ms = (perf_ns() - start) / 1e6
    return NodeObservations(
        ts=clock.stamp(),
        frame=frame.meta.ref,
        width=width,
        height=height,
        model=detector.model,
        model_version=detector.model_version,
        min_confidence=detector.min_confidence,
        inference_ms=elapsed_ms,
        nodes=tuple(nodes),
    )


def model_version_from_sha256(sha256: str) -> str:
    """A short, stable name for weights: the first 12 hex digits of their SHA-256."""
    return f"sha256:{sha256[:12]}"
