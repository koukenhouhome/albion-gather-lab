"""A fake node detector for tests without the `detect` dependency group (Issue #87)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from agl_agent.nodes.detector import DEFAULT_MIN_CONFIDENCE, BgrImage, RawDetection

FAKE_NAMES: Mapping[int, str] = {0: "ore_t3_tin_available", 1: "ore_t3_tin_after"}


@dataclass
class FakeNodeDetector:
    """Returns the same detections for every image and remembers the images it was given."""

    detections: Sequence[RawDetection] = ()
    model: str = "fake_nodes"
    model_version: str = "1"
    names: Mapping[int, str] = field(default_factory=lambda: dict(FAKE_NAMES))
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    seen: list[BgrImage] = field(default_factory=lambda: [])

    def detect(self, image: BgrImage) -> Sequence[RawDetection]:
        self.seen.append(image)
        return [d for d in self.detections if d.confidence >= self.min_confidence]
