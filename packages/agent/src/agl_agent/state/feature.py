"""What the picture layers measure: named shares of fixed rectangles (ADR 0012, decision 1).

A `Feature` names its rectangles once. `measure` cuts them out of the frame and hands only the
cut-outs to `read`, so nothing outside `regions` can change the value, and a page that draws
`regions` (the workbench's live page, Issue #80) draws exactly what is measured.
"""

from collections.abc import Callable
from dataclasses import dataclass

from agl_io.capture import Frame, Pixels


@dataclass(frozen=True, slots=True)
class ClientRect:
    """A rectangle in `client_px`: (x, y) is its top-left pixel of the client area."""

    x: int
    y: int
    width: int
    height: int

    def cut(self, frame: Frame) -> Pixels:
        """The frame's BGRA pixels inside the rectangle, as a view."""
        return frame.pixels[self.y : self.y + self.height, self.x : self.x + self.width]


type Read = Callable[[tuple[Pixels, ...]], float]
"""Turns the cut-outs of a feature's own rectangles, in their order, into its value."""


@dataclass(frozen=True, slots=True)
class Gate:
    """Another feature that must (`holds=True`) or must not hold for a feature to be read."""

    feature: Feature
    holds: bool


@dataclass(frozen=True, slots=True)
class Feature:
    """One measured value with its threshold.

    `absent` and `present` are the values seen when the thing is clearly missing or clearly
    there; the threshold lies between them.
    """

    name: str
    rects: tuple[ClientRect, ...]
    """Where the thing itself is looked for, on the calibrated client size."""
    read: Read
    threshold: float
    absent: float
    present: float
    gate: Gate | None = None
    """When it is not met, the value is 0 and `rects` are not read."""

    @property
    def regions(self) -> tuple[ClientRect, ...]:
        """Every rectangle `measure` may look at: its own and its gate's."""
        return self.rects if self.gate is None else (*self.rects, *self.gate.feature.regions)

    def measure(self, frame: Frame) -> float:
        gate = self.gate
        if gate is not None and gate.feature.holds(gate.feature.measure(frame)) != gate.holds:
            return 0.0
        return self.read(tuple(rect.cut(frame) for rect in self.rects))

    def holds(self, value: float) -> bool:
        return value >= self.threshold

    def certainty(self, value: float) -> float:
        """How sure the verdict `holds(value)` is: 0.5 at the threshold, 1.0 at absent/present."""
        if self.holds(value):
            span = self.present - self.threshold
            distance = value - self.threshold
        else:
            span = self.threshold - self.absent
            distance = self.threshold - value
        return round(0.5 + 0.5 * min(1.0, distance / span), 3) if span > 0 else 1.0
