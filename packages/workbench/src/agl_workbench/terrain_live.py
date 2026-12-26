"""The obstacle map drawn over the live page's picture, while somebody asks for it (Issue #178).

`TerrainWatch` runs `agl_agent.terrain` on a thread of its own, on the newest frame every
`LOOK_PERIOD_S`. There is no queue: a look that comes late takes the frame that is newest then. The
thread starts with the first `ask` and ends `IDLE_S` after the last one, and the map ends with it:
nobody followed the character in between, so nobody knows where the old map lies.

It only shows. It is given frames and the zone's name, no controller and no workbench, and
import-linter checks that it cannot reach the input layer. The rule agent does not use the map.
"""

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.policy.motion import PanEstimator, Shift
from agl_agent.terrain import Chart, Ground, Reason, Relief, Source, TerrainMapper, Unusable
from agl_agent.terrain.relief import FRAME_SIZE, GROUND, HEIGHT, SHRINK, TERRAIN, WIDTH
from agl_io.capture import Frame

LOOK_PERIOD_S: Final = 0.25
"""The pace of the recordings the map was tuned on."""
IDLE_S: Final = 5.0
"""How long after the last `ask` the thread goes on; the page asks every second."""
STALE_S: Final = 2.0
"""With no look at a new frame for this long the map is not drawn any more."""
CLEARED_SHOWN_S: Final = 30.0
"""How long the page goes on saying why the map was cleared."""
STILL_PX: Final = 2.0
"""A picture that shifts less than this between two looks stands still."""

COLOURS: Final = np.array(
    [[150, 150, 150, 70], [60, 200, 60, 90], [50, 50, 235, 110], [255, 200, 0, 130]], np.uint8
)
"""BGRA of unknown, ground, obstacle and walked; workbench.css repeats them for the legend."""
WALKED_COLOUR: Final = 3
REASONS: Final = {
    Reason.FRAME_SIZE: "画面不是 1920x1080",
    Reason.FEW_MATCHES: "两帧之间能对上的点太少",
    Reason.LITTLE_GROUND: "和地面一致的点太少",
    Reason.WRONG_WALK: "地面移动的距离和角色走的对不上",
    Reason.LOST: "画面平移量未知，跟丢了位置",
    Reason.NEW_ZONE: "换了区域",
}


@dataclass(frozen=True, slots=True)
class TerrainView:
    """The map as the page shows it for one frame."""

    text: str
    alert: bool = False
    overlay: bytes | None = None
    """A PNG with transparency that covers the whole frame; None when there is no map or it does
    not fit the frame."""


@dataclass(frozen=True, slots=True)
class _Look:
    frame: Frame
    seen: Relief | Unusable
    shift: Shift | None
    ms: float

    @property
    def at_s(self) -> float:
        return self.frame.meta.ts.monotonic_ns / 1e9


class TerrainWatch:
    """Keeps the map while the page asks for it."""

    def __init__(
        self,
        latest: Callable[[], Frame | None],
        *,
        zone: Callable[[], str | None] = lambda: None,
        now_ns: Callable[[], int] = time.monotonic_ns,
        background: bool = True,
    ) -> None:
        """Without `background` there is no thread: tests call `look_once`."""
        self._latest = latest
        self._zone = zone
        self._now_ns = now_ns
        self._background = background
        self._lock = threading.Lock()
        """Guards when somebody last asked, and the thread."""
        self._asked_ns: int | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._map_lock = threading.Lock()
        """Held for a whole look and for a whole drawing: the mapper is not thread safe."""
        self._forget()

    def _forget(self) -> None:
        self._mapper = TerrainMapper()
        self._pan = PanEstimator()
        self._last: _Look | None = None
        self._updated_s: float | None = None
        self._problem: str | None = None

    # --- lifecycle -----------------------------------------------------------------------------

    def ask(self) -> None:
        """Somebody is looking: keep the map from now on."""
        with self._lock:
            self._asked_ns = self._now_ns()
            if self._background and self._thread is None and not self._stop.is_set():
                self._thread = threading.Thread(target=self._loop, name="agl-terrain", daemon=True)
                self._thread.start()

    def close(self) -> None:
        with self._lock:
            self._stop.set()
            thread = self._thread
        if thread is not None:
            thread.join(timeout=5)

    @property
    def running(self) -> bool:
        with self._lock:
            return self._thread is not None

    def _loop(self) -> None:
        while self.look_once() and not self._stop.wait(LOOK_PERIOD_S):
            pass

    # --- one look ------------------------------------------------------------------------------

    def look_once(self) -> bool:
        """Look at the newest frame unless it was looked at already. False, with the map thrown
        away, when nobody has asked for `IDLE_S`. Never raises: the page shows the failure."""
        with self._lock:
            idle = self._asked_ns is None or self._now_ns() - self._asked_ns > IDLE_S * 1e9
            if idle:
                self._thread = None
                with self._map_lock:
                    self._forget()
                return False
        with self._map_lock:
            try:
                self._look()
                self._problem = None
            except Exception as error:
                problem = f"{type(error).__name__}: {error}"
                if problem != self._problem:
                    print(f"warning: the obstacle map failed: {problem}", file=sys.stderr)
                self._problem = problem
        return True

    def _look(self) -> None:
        frame = self._latest()
        if frame is None or (self._last is not None and self._last.frame.meta == frame.meta):
            return
        started = time.perf_counter()
        shift = self._pan.update(frame.pixels)
        at_s = frame.meta.ts.monotonic_ns / 1e9
        seen = self._mapper.see(frame.pixels, shift, at_s, self._zone())
        if isinstance(seen, Relief):
            self._updated_s = at_s
        self._last = _Look(frame, seen, shift, 1000 * (time.perf_counter() - started))

    # --- showing it ----------------------------------------------------------------------------

    def view(self, frame: Frame) -> TerrainView:
        """The map over this frame, which may be a little older or newer than the last look."""
        with self._map_lock:
            if self._problem is not None:
                return TerrainView(f"出错：{self._problem}", alert=True)
            last = self._last
            if last is None:
                return TerrainView("正在启动")
            now_s = self._now_ns() / 1e9
            if now_s - last.at_s > STALE_S:
                return TerrainView(f"{now_s - last.at_s:.0f} 秒没有新的画面，不显示", alert=True)
            text, alert = self._say(last, now_s)
            if self._updated_s is None and self._mapper.character.distance(START) < STILL_PX:
                return TerrainView(text, alert)
            pan = PanEstimator()
            pan.update(last.frame.pixels)
            shift = pan.update(frame.pixels)
            if shift is None:
                return TerrainView(f"{text}。和这一帧对不上，不显示", alert=True)
            return TerrainView(text, alert, overlay_png(self._mapper.chart(), shift))

    def _say(self, last: _Look, now_s: float) -> tuple[str, bool]:
        """What the map is doing, and whether that is a warning."""
        seen, cleared = last.seen, self._mapper.cleared
        alert = False
        if isinstance(seen, Relief):
            text = f"正常更新，这次耗时 {last.ms:.0f} 毫秒"
        elif seen.reason is Reason.FRAME_SIZE:
            return f"用不了：{REASONS[seen.reason]}", True
        elif cleared is not None and cleared[0] == last.at_s:
            text, alert = "刚刚清空，重新开始", True
        elif seen.reason in REASONS:
            text, alert = f"这次没看清（{REASONS[seen.reason]}），保留原来的图", True
        elif last.shift is None or last.shift.length < STILL_PX:
            text = "站着不动，所以不更新"
        else:
            text = "正在走，还没走够测量一次的距离"
        if self._updated_s is None:
            text += "。还没有图，走一小段路就有"
        elif not isinstance(seen, Relief):
            text += f"。图是 {now_s - self._updated_s:.0f} 秒前更新的"
        if cleared is not None and now_s - cleared[0] <= CLEARED_SHOWN_S:
            why = REASONS.get(cleared[1].reason, str(cleared[1].reason))
            text += f"。{now_s - cleared[0]:.0f} 秒前清空过：{why}"
        return text, alert


START: Final = TerrainMapper().character
"""Where a mapper that has not moved stands."""


def overlay_png(chart: Chart, shift: Shift) -> bytes:
    """The map as a transparent picture over a frame that shows it `shift` client pixels further.

    A pixel of that frame shows the ground that the chart's own frame showed `shift` before it.
    Drawn on the shrunken view the map is made from; the HUD and the skill bar stay clear."""
    at = np.array([chart.character.x - shift.dx, chart.character.y - shift.dy])
    rows, columns, inside = chart.index(GROUND.astype(np.float64) + at)
    what: NDArray[np.uint8] = np.where(inside, chart.cells[rows, columns], Ground.UNKNOWN)
    walked = inside & (chart.sources[rows, columns] == Source.WALKED)
    picture = np.zeros((FRAME_SIZE[1] // SHRINK, WIDTH, 4), np.uint8)
    picture[:HEIGHT] = COLOURS[np.where(walked, WALKED_COLOUR, what)]
    picture[:HEIGHT][~TERRAIN] = 0
    ok, png = cv2.imencode(".png", picture)
    if not ok:
        raise RuntimeError("could not encode the obstacle map")
    return png.tobytes()
