"""The live page's view of the state tree (Issue #67): what the tree concludes right now, read
only.

Every request of the page asks `Workbench.peek_state`, which pins nothing and keeps no snapshot,
so watching never pushes out a snapshot Claude's input names. The page knows nothing of the tree
but its shape: layers, states and elements are read from `GAME_TREE` and the results, so a new
tree version (another element, another state) shows up without changes here.

The timeline keeps the changes of the decided path over the last `TIMELINE_S` seconds, from the
moment the page first asked; nothing runs while no page is open (decision 3 of #67).
"""

import datetime
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np
from pydantic import JsonValue

from agl_agent.state import GAME_TREE, Layer, Scene
from agl_contracts import ElementResult, LayerResult
from agl_io.capture import Pixels
from agl_workbench.screenshot import JPEG_QUALITY
from agl_workbench.service import Peek, Workbench

TIMELINE_S: Final = 60
"""How far back the timeline of state changes reaches."""
THUMB_SIZE: Final = (480, 270)
"""The thumbnail's width and height: a quarter of 1920x1080 on each side."""
UNKNOWN: Final = "unknown"


@dataclass(frozen=True, slots=True)
class ElementRow:
    """One detection element as the page shows it."""

    name: str
    value: str
    threshold: str
    """`-` for elements that state no threshold (the window probe's)."""
    passed: bool
    required: bool
    confidence: float


@dataclass(frozen=True, slots=True)
class StateRow:
    """One candidate state of a layer and its elements."""

    name: str
    held: bool
    chosen: bool
    elements: tuple[ElementRow, ...]


@dataclass(frozen=True, slots=True)
class LayerRow:
    """One layer the tree went through, with every state it measured there."""

    name: str
    state: str | None
    """The state the tree went into; None when the layer is unknown."""
    matched: tuple[str, ...]
    confidence: float | None
    states: tuple[StateRow, ...]


@dataclass(frozen=True, slots=True)
class Change:
    """The decided path changed: from this moment on it read `path`."""

    clock: str
    """Wall-clock time, HH:MM:SS, to match the user's own notes and recordings."""
    frame_id: int | None
    path: str


@dataclass(frozen=True, slots=True)
class LiveView:
    """Everything the live fragment shows."""

    path: str
    """The decided states from the root down, with `unknown` where the tree stopped undecided."""
    layers: tuple[LayerRow, ...]
    tree_version: int
    tree_ms: float
    thumb_ms: float | None
    frame_id: int | None
    frame_clock: str | None
    frame_age_ms: int | None
    run_id: str
    changes: tuple[Change, ...]
    """Newest first."""


@dataclass(frozen=True, slots=True)
class _Thumb:
    frame_id: int
    jpeg: bytes
    ms: float


class LiveMonitor:
    """Turns looks of the state tree into page views and keeps the timeline of changes."""

    def __init__(
        self,
        workbench: Workbench,
        *,
        wall: Callable[[], datetime.datetime] = datetime.datetime.now,
    ) -> None:
        self._workbench = workbench
        self._wall = wall
        self._lock = threading.Lock()
        self._last: Peek | None = None
        self._changes: deque[tuple[int, Change]] = deque()
        """(at_ns, change), oldest first."""
        self._thumb: _Thumb | None = None
        self._layers = _layer_of_states()
        self._thresholds = _thresholds()

    def view(self) -> LiveView:
        """Look now (or reuse the last look of the same frame) and describe it."""
        peek = self._workbench.peek_state()
        # Age from now, not from the look: a reused look of a frame that stopped coming must
        # show the frame growing old (capture stalled), not frozen at its first age.
        now_ns = self._workbench.now_ns()
        with self._lock:
            if peek is not self._last:
                self._note(peek)
            changes = tuple(change for _, change in reversed(self._changes))
            thumb = self._thumb
        frame = peek.frame
        age_ms = None if frame is None else max(0, (now_ns - frame.meta.ts.monotonic_ns) // 10**6)
        return LiveView(
            path=path_text(peek.result.path),
            layers=self._rows(peek),
            tree_version=peek.tree_version,
            tree_ms=round(peek.tree_ms, 2),
            thumb_ms=None if thumb is None or frame is None else round(thumb.ms, 2),
            frame_id=None if frame is None else frame.meta.frame_id,
            frame_clock=None if age_ms is None else self._clock(age_ms),
            frame_age_ms=age_ms,
            run_id=self._workbench.run_id,
            changes=changes,
        )

    def thumbnail(self) -> tuple[int, bytes] | None:
        """The JPEG of the last frame the page looked at, with its frame id; None before any."""
        with self._lock:
            thumb = self._thumb
        return None if thumb is None else (thumb.frame_id, thumb.jpeg)

    def _note(self, peek: Peek) -> None:
        """Remember a new look: a timeline entry when the path changed, and its thumbnail."""
        self._last = peek
        path = path_text(peek.result.path)
        frame = peek.frame
        if not self._changes or self._changes[-1][1].path != path:
            change = Change(
                clock=self._clock(0),
                frame_id=None if frame is None else frame.meta.frame_id,
                path=path,
            )
            self._changes.append((peek.at_ns, change))
        while self._changes and peek.at_ns - self._changes[0][0] > TIMELINE_S * 10**9:
            # Keep the entry that is still in force, however old: it says what the path reads.
            if len(self._changes) == 1:
                break
            self._changes.popleft()
        if frame is not None and (
            self._thumb is None or self._thumb.frame_id != frame.meta.frame_id
        ):
            started = time.perf_counter_ns()
            jpeg = thumbnail_jpeg(frame.pixels)
            self._thumb = _Thumb(
                frame.meta.frame_id, jpeg, (time.perf_counter_ns() - started) / 1e6
            )

    def _clock(self, ago_ms: int) -> str:
        return (self._wall() - datetime.timedelta(milliseconds=ago_ms)).strftime("%H:%M:%S")

    def _rows(self, peek: Peek) -> tuple[LayerRow, ...]:
        by_state: dict[str, list[ElementResult]] = {}
        for element in peek.result.elements:
            by_state.setdefault(element.state, []).append(element)
        rows: list[LayerRow] = []
        for layer in peek.result.path:
            states = tuple(
                StateRow(
                    name=state,
                    held=state in layer.matched,
                    chosen=state == layer.state,
                    elements=tuple(self._element(e) for e in by_state.get(state, [])),
                )
                for state in self._layers.get(layer.layer, ())
            )
            rows.append(
                LayerRow(
                    name=layer.layer,
                    state=layer.state,
                    matched=layer.matched,
                    confidence=layer.confidence,
                    states=states,
                )
            )
        return tuple(rows)

    def _element(self, result: ElementResult) -> ElementRow:
        return ElementRow(
            name=result.name,
            value=value_text(result.value),
            threshold=self._thresholds.get((result.state, result.name)) or "-",
            passed=result.passed,
            required=result.required,
            confidence=result.confidence,
        )


def thumbnail_jpeg(pixels: Pixels) -> bytes:
    """A `THUMB_SIZE` JPEG of BGRA pixels; the aspect ratio is not kept for other sizes."""
    bgr = np.ascontiguousarray(pixels[..., :3])
    small = cv2.resize(bgr, THUMB_SIZE, interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("could not encode the thumbnail")
    return buffer.tobytes()


def value_text(value: JsonValue) -> str:
    """A measured value in one line: mappings as `key=value`, lists in brackets."""
    match value:
        case None:
            return "-"
        case bool():
            return "true" if value else "false"
        case Mapping():
            return ", ".join(f"{key}={value_text(item)}" for key, item in value.items())
        case str():
            return value
        case Sequence():
            return "[" + ", ".join(value_text(item) for item in value) + "]"
        case _:
            return str(value)


def path_text(path: Sequence[LayerResult]) -> str:
    """The decided states from the root down, `unknown` where the tree stopped undecided."""
    return " > ".join(layer.state or UNKNOWN for layer in path)


def _walk() -> list[Layer[Scene]]:
    layers: list[Layer[Scene]] = []
    stack = [GAME_TREE.root]
    while stack:
        layer = stack.pop()
        layers.append(layer)
        stack.extend(state.below for state in layer.states if state.below is not None)
    return layers


def _layer_of_states() -> dict[str, tuple[str, ...]]:
    """Each layer's states in the tree's order."""
    return {layer.name: tuple(state.name for state in layer.states) for layer in _walk()}


def _thresholds() -> dict[tuple[str, str], str | None]:
    """(state, element) -> the element's threshold text."""
    return {
        (state.name, element.name): element.threshold
        for layer in _walk()
        for state in layer.states
        for element in state.elements
    }
