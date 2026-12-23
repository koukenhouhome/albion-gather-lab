"""Resource node observations from a detection model (Issue #87).

A `NodeObservations` record is what one detector found in one frame: every node above the
detector's confidence floor, each with a box in client-area pixels, a class label and a
confidence. It is a world observation, not a screen state (ADR 0012, decision 1), so it is a
record of its own and not part of the state tree.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from agl_contracts._model import ContractModel, Identifier, PositiveInt
from agl_contracts.clock import Timestamp
from agl_contracts.coords import ClientPoint, CoordinateSpace
from agl_contracts.records import SCHEMA_VERSION, CompatibleVersionSince5, FrameRef
from agl_contracts.state import Confidence

type ClientPx = Annotated[float, Field(ge=0.0)]
"""A coordinate in client-area pixels; detectors report sub-pixel corners, so it is a float."""


class ClientBox(ContractModel):
    """An axis-aligned box in client-area pixels: (x1, y1) top-left, (x2, y2) bottom-right."""

    space: Literal[CoordinateSpace.CLIENT_PX] = CoordinateSpace.CLIENT_PX
    x1: ClientPx
    y1: ClientPx
    x2: ClientPx
    y2: ClientPx

    @model_validator(mode="after")
    def _not_empty(self) -> Self:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("a box needs x2 > x1 and y2 > y1")
        return self

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> ClientPoint:
        """The pixel the box's centre falls in, e.g. where to click the node."""
        return ClientPoint(x=int((self.x1 + self.x2) / 2), y=int((self.y1 + self.y2) / 2))


class DetectedNode(ContractModel):
    """One resource node the detector found."""

    label: Identifier
    """The model's class name, e.g. "ore_t3_tin_available" (docs/models/tin_ore_v2.md)."""
    box: ClientBox
    confidence: Confidence


class NodeObservations(ContractModel):
    """Every node one detector found in one frame (Issue #87)."""

    record_type: Literal["node_observations"] = "node_observations"
    schema_version: CompatibleVersionSince5 = SCHEMA_VERSION
    ts: Timestamp
    """When detection finished; the frame's own capture time is in its `FrameMeta`."""
    frame: FrameRef
    """The frame the detector looked at."""
    width: PositiveInt
    """Frame width in pixels, equal to the client area's; every box lies inside it."""
    height: PositiveInt
    model: Identifier
    """Which model detected the nodes, e.g. "tin_ore_v2" (the asset manifest id)."""
    model_version: Identifier
    """Names the exact weights, e.g. "sha256:b6952cec960e", so a changed model is visible."""
    min_confidence: Confidence
    """The confidence floor: nodes below it were left out, so absence means "below this"."""
    inference_ms: Annotated[float, Field(ge=0.0)]
    """How long detection took, from the frame's pixels to this record."""
    nodes: tuple[DetectedNode, ...]
    """Highest confidence first."""

    @model_validator(mode="after")
    def _nodes_fit(self) -> Self:
        for node in self.nodes:
            if node.confidence < self.min_confidence:
                raise ValueError("a node below min_confidence must be left out")
            if node.box.x2 > self.width or node.box.y2 > self.height:
                raise ValueError("a node's box must lie inside the frame")
        confidences = [node.confidence for node in self.nodes]
        if confidences != sorted(confidences, reverse=True):
            raise ValueError("nodes must be ordered by confidence, highest first")
        return self
