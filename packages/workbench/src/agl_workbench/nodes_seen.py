"""What the rule agent's node detector found last, for people watching (Issue #153).

The model runs only while the rule agent does, on the agent's thread. `NodeWatch.wrap` puts a thin
layer round the detector the agent gets, which remembers the last answer and passes it on
unchanged. It never runs the model itself.
"""

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from agl_agent.nodes import BgrImage, NodeDetector, RawDetection
from agl_workbench.agent_task import DetectorFactory


@dataclass(frozen=True, slots=True)
class SeenNode:
    label: str
    confidence: float
    x: float
    y: float
    """The middle of its box. The detector sees the whole client area, so this is `client_px`."""


@dataclass(frozen=True, slots=True)
class NodesSeen:
    at_ns: int
    """On the workbench's monotonic clock."""
    nodes: tuple[SeenNode, ...]


class NodeWatch:
    """Remembers the last detections of the present run of the agent. Thread-safe."""

    def __init__(self, now_ns: Callable[[], int]) -> None:
        self._now_ns = now_ns
        self._lock = threading.Lock()
        self._last: NodesSeen | None = None

    def wrap(self, factory: DetectorFactory) -> DetectorFactory:
        """`factory` for a new run. What an earlier run saw is forgotten when the new one loads its
        detector, not before: the host may refuse to start it."""

        def load() -> NodeDetector:
            with self._lock:
                self._last = None
            return _Watched(factory(), self._note)

        return load

    def last(self) -> NodesSeen | None:
        """The last detections; None before the first of this run. Check their age, and whether
        the agent still runs."""
        with self._lock:
            return self._last

    def _note(self, names: Mapping[int, str], found: Sequence[RawDetection]) -> None:
        nodes = tuple(
            SeenNode(
                label=names.get(d.class_id, str(d.class_id)),
                confidence=d.confidence,
                x=(d.x1 + d.x2) / 2,
                y=(d.y1 + d.y2) / 2,
            )
            for d in found
        )
        with self._lock:
            self._last = NodesSeen(self._now_ns(), nodes)


class _Watched(NodeDetector):
    def __init__(
        self,
        detector: NodeDetector,
        note: Callable[[Mapping[int, str], Sequence[RawDetection]], None],
    ) -> None:
        self._detector = detector
        self._note = note

    @property
    def model(self) -> str:
        return self._detector.model

    @property
    def model_version(self) -> str:
        return self._detector.model_version

    @property
    def names(self) -> Mapping[int, str]:
        return self._detector.names

    @property
    def min_confidence(self) -> float:
        return self._detector.min_confidence

    def detect(self, image: BgrImage) -> Sequence[RawDetection]:
        found = self._detector.detect(image)
        self._note(self._detector.names, found)
        return found
