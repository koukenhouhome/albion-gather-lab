"""Keeps one capture attached to the game window, whatever the game does (Issue #7).

A watcher thread looks for the window twice a second: it starts a capture when the window appears,
stops it when the window is gone, and starts over when Windows ended the capture on its own.

Frame ids: every frame source counts from 0. `Eyes` shifts the ids of each new capture past those
of the previous one, so within one workbench run a frame id names exactly one frame. Only the
newest frame is kept (ADR 0005), plus the few frames shown to Claude: a screenshot pins its
frame so an input tool can later name it as the frame its decision was based on (Issue #27).
Pins belong to the capture that made them: they are dropped when it detaches, and a pin from an
earlier capture is never returned, so a screenshot of an old window cannot authorize input in a
new one.
"""

import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final

from agl_contracts import FrameRef, SessionClock
from agl_io.capture import CaptureError, CaptureStats, Frame, FrameSource, open_frame_source
from agl_io.window import ALBION_EXE, GameProbe, WindowSystem, probe_game

BACKEND: Final = "wgc"
"""ADR 0010: the window itself, even when something covers it."""
_PERIOD_S: Final = 0.5
_RETRY_S: Final = 5.0
_FPS_WINDOW_S: Final = 2.0
PINNED_FRAMES: Final = 8
"""How many frames shown to Claude stay findable; the oldest drop out."""

type OpenSource = Callable[[int], FrameSource]


@dataclass(frozen=True, slots=True)
class CaptureView:
    """What the capture is doing right now."""

    running: bool
    fps: float | None
    """None until the capture has run long enough to measure it."""
    stats: CaptureStats


@dataclass(frozen=True, slots=True)
class _Attached:
    hwnd: int
    source: FrameSource
    first_id: int


class Eyes:
    """A `FrameLookup` over the game window that survives restarts of the game."""

    def __init__(
        self,
        windows: WindowSystem,
        *,
        open_source: OpenSource | None = None,
        now: Callable[[], float] = time.monotonic,
        exe_name: str = ALBION_EXE,
    ) -> None:
        self._windows = windows
        self._clock = SessionClock()
        self._open = open_source or self._open_default
        self._now = now
        self._exe_name = exe_name
        self._lock = threading.Lock()
        self._attached: _Attached | None = None
        self._next_first_id = 0
        self._samples: deque[tuple[float, int]] = deque()
        self._pinned: OrderedDict[int, Frame] = OrderedDict()
        self._retry_at = 0.0
        self._last_error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _open_default(self, hwnd: int) -> FrameSource:
        return open_frame_source(BACKEND, hwnd, self._windows, self._clock)

    # --- lifecycle ---------------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._watch, name="agl-eyes", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._detach()

    def _watch(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as error:  # the watcher must outlive any single failure
                self._last_error = f"{type(error).__name__}: {error}"
            self._stop.wait(_PERIOD_S)

    def tick(self) -> None:
        """Look once: attach, detach or reattach, and sample the frame count."""
        window = self.probe().window
        attached = self._attached
        if attached is not None and (
            window is None or window.hwnd != attached.hwnd or _ended(attached.source)
        ):
            self._detach()
            attached = None
        # A minimized window has no client area to capture; wait until it is back.
        if (
            attached is None
            and window is not None
            and window.geometry is not None
            and self._now() >= self._retry_at
        ):
            self._attach(window.hwnd)
        self._sample()

    def _attach(self, hwnd: int) -> None:
        source = self._open(hwnd)
        try:
            source.start()
        except CaptureError as error:
            self._last_error = str(error)
            self._retry_at = self._now() + _RETRY_S
            return
        with self._lock:
            # A slow start can outlast close(); then nobody else would stop this capture.
            abandoned = self._stop.is_set()
            if not abandoned:
                self._attached = _Attached(hwnd, source, self._next_first_id)
                self._samples.clear()
                self._last_error = None
        if abandoned:
            source.stop()

    def _detach(self) -> None:
        with self._lock:
            attached = self._attached
            self._attached = None
            self._samples.clear()
            self._pinned.clear()
        if attached is None:
            return
        try:
            attached.source.stop()
        finally:
            # After stop() no more frames arrive, so the count is final.
            self._next_first_id = attached.first_id + attached.source.stats().published

    def _sample(self) -> None:
        with self._lock:
            if self._attached is None:
                return
            now = self._now()
            self._samples.append((now, self._attached.source.stats().published))
            while len(self._samples) > 2 and now - self._samples[0][0] > _FPS_WINDOW_S:
                self._samples.popleft()

    # --- views -------------------------------------------------------------------------------

    def probe(self) -> GameProbe:
        """Look at the game window now."""
        return probe_game(self._windows, self._exe_name)

    def view(self) -> CaptureView:
        with self._lock:
            attached = self._attached
            samples = list(self._samples)
            last_error = self._last_error
        if attached is None:
            return CaptureView(False, None, CaptureStats(0, 0, last_error))
        fps = None
        if len(samples) >= 2:
            (t0, n0), (t1, n1) = samples[0], samples[-1]
            fps = (n1 - n0) / (t1 - t0) if t1 > t0 else None
        return CaptureView(True, fps, attached.source.stats())

    # --- FrameLookup -------------------------------------------------------------------------

    def _live(self) -> _Attached | None:
        """The capture, unless its window is gone and the watcher has not noticed yet."""
        with self._lock:
            attached = self._attached
        if attached is None or _ended(attached.source) or not self._windows.exists(attached.hwnd):
            return None
        return attached

    def latest(self) -> Frame | None:
        attached = self._live()
        return None if attached is None else _shifted(attached.source.latest(), attached.first_id)

    def frame(self, ref: FrameRef) -> Frame | None:
        attached = self._live()
        if attached is None:
            return None
        with self._lock:
            pinned = self._pinned.get(ref.frame_id)
        if pinned is not None:
            return pinned if pinned.meta.frame_id >= attached.first_id else None
        latest = _shifted(attached.source.latest(), attached.first_id)
        return latest if latest is not None and latest.meta.ref == ref else None

    def pin(self, frame: Frame) -> FrameRef:
        """Keep `frame` findable by `frame()` until `PINNED_FRAMES` newer pins push it out, or
        until its capture detaches."""
        with self._lock:
            attached = self._attached
            if attached is None or frame.meta.frame_id < attached.first_id:
                return frame.meta.ref  # from a capture that is gone: nothing to keep
            self._pinned[frame.meta.frame_id] = frame
            self._pinned.move_to_end(frame.meta.frame_id)
            while len(self._pinned) > PINNED_FRAMES:
                self._pinned.popitem(last=False)
        return frame.meta.ref

    def wait_newer(self, after: int | None, timeout: float) -> Frame | None:
        attached = self._live()
        if attached is None:
            return None
        # An id from before this capture: any frame of it is newer.
        local = None if after is None or after < attached.first_id else after - attached.first_id
        return _shifted(attached.source.wait_newer(local, timeout), attached.first_id)


def _ended(source: FrameSource) -> bool:
    """Whether Windows ended the capture on its own. Only `WgcFrameSource` can tell."""
    return bool(getattr(source, "closed", False))


def _shifted(frame: Frame | None, first_id: int) -> Frame | None:
    if frame is None or first_id == 0:
        return frame
    meta = frame.meta.model_copy(update={"frame_id": frame.meta.frame_id + first_id})
    return replace(frame, meta=meta)
