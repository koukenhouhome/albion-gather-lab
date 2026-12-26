"""One obstacle map that one thread keeps and another may show (Issues #178 and #183).

The rule agent and the live page each have a `MapKeeper`. While the agent uses its map, the page
shows that very one, so what is seen on the page is what the agent plans its way on.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass

from agl_agent.motion import Shift
from agl_agent.state.combat import mounted
from agl_agent.terrain.chart import Chart, TerrainMapper
from agl_agent.terrain.outline import Box
from agl_agent.terrain.relief import FRAME_SIZE, Relief, Unusable
from agl_io.capture import Frame


@dataclass(frozen=True, slots=True)
class MapLook:
    """What came of the last frame the map was given."""

    frame: Frame
    seen: Relief | Unusable
    shift: Shift | None
    ms: float

    @property
    def at_s(self) -> float:
        return seconds(self.frame)


@dataclass(frozen=True, slots=True)
class MapState:
    """The map at one moment, with everything that belongs to the same frame."""

    look: MapLook
    chart: Chart
    updated_s: float | None
    """When something was last measured; None before the first time."""
    cleared: tuple[float, Unusable] | None
    """`TerrainMapper.cleared`."""


def seconds(frame: Frame) -> float:
    return frame.meta.ts.monotonic_ns / 1e9


def on_mount(frame: Frame) -> bool:
    """Whether the character is on a mount, which hides more of the ground than it does on foot."""
    return frame.pixels.shape[1::-1] == FRAME_SIZE and mounted(frame)


class MapKeeper:
    """A `TerrainMapper` behind a lock. Sends nothing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        """Held for a whole look and for making a chart: the mapper is not thread safe."""
        self._mapper = TerrainMapper()
        self._look: MapLook | None = None
        self._updated_s: float | None = None

    @property
    def last_frame(self) -> Frame | None:
        with self._lock:
            return None if self._look is None else self._look.frame

    def see(self, frame: Frame, shift: Shift | None, zone: str | None = None) -> None:
        """Take the next frame, with how far the picture moved since the one before."""
        with self._lock:
            started = time.perf_counter()
            seen = self._mapper.see(
                frame.pixels, shift, seconds(frame), zone, mounted=on_mount(frame)
            )
            if isinstance(seen, Relief):
                self._updated_s = seconds(frame)
            self._look = MapLook(frame, seen, shift, 1000 * (time.perf_counter() - started))

    def stopped(self, towards: tuple[float, float]) -> None:
        """The character was stopped on its way to this client pixel: marks what stands there."""
        with self._lock:
            self._mapper.stopped(self._mapper.chart().to_world(towards))

    def things(self, boxes: Sequence[Box]) -> None:
        """Ores the detector found in the last frame."""
        with self._lock:
            self._mapper.things(boxes)

    def chart(self) -> Chart:
        with self._lock:
            return self._mapper.chart()

    def outlined(self) -> Chart:
        """The map to plan a way on (`TerrainMapper.outlined`)."""
        with self._lock:
            return self._mapper.outlined()

    def state(self) -> MapState | None:
        """None before the first frame."""
        with self._lock:
            if self._look is None:
                return None
            return MapState(self._look, self._mapper.chart(), self._updated_s, self._mapper.cleared)
