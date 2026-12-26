"""The obstacle map drawn over the live page's picture, while somebody asks for it (Issue #178).

`TerrainWatch` runs `agl_agent.terrain` on a thread of its own, on the newest frame every
`LOOK_PERIOD_S`. There is no queue: a look that comes late takes the frame that is newest then. The
thread starts with the first `ask` and ends `IDLE_S` after the last one, and the map ends with it:
nobody followed the character in between, so nobody knows where the old map lies.

While the rule agent plans on a map of its own (Issue #180), the page shows that one and this
module keeps none (Issue #183).

It only shows. It is given frames, the zone's name and the agent's map, no controller and no
workbench, and import-linter checks that it cannot reach the input layer.
"""

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from agl_agent.motion import PanEstimator, Shift, WorldPoint
from agl_agent.terrain import (
    Chart,
    Ground,
    MapKeeper,
    MapState,
    Reason,
    Relief,
    Source,
)
from agl_agent.terrain.relief import GROUND, NO_HUD, Mask, terrain_in
from agl_io.capture import Frame

LOOK_PERIOD_S: Final = 0.25
"""From one look to the next, the time it takes included: the pace of the recordings the map was
tuned on. After half a second on the run the picture's shift is often unknown (Issue #193)."""
IDLE_S: Final = 5.0
"""How long after the last `ask` the thread goes on; the page asks every second."""
STALE_S: Final = 2.0
"""With no look at a new frame for this long the map is not drawn any more."""
CLEARED_SHOWN_S: Final = 30.0
"""How long the page goes on saying why the map was cleared."""
STILL_PX: Final = 2.0
"""A picture that shifts less than this between two looks stands still."""

COLOURS: Final = np.array(
    [
        [150, 150, 150, 70],
        [60, 200, 60, 90],
        [50, 50, 235, 110],
        [255, 200, 0, 130],
        [230, 60, 200, 120],
        [0, 220, 255, 150],
    ],
    np.uint8,
)
"""BGRA of unknown, ground, obstacle, walked, outlined and ore; workbench.css repeats them for the
legend. An obstacle that was only measured differs from one whose closed region in the picture was
judged (Issue #188), so the page shows whether that was done yet."""
WALKED_COLOUR: Final = 3
OUTLINED_COLOUR: Final = 4
ORE_COLOUR: Final = 5
REASONS: Final = {
    Reason.FRAME_SIZE: "画面不是 1920x1080",
    Reason.FEW_MATCHES: "两帧之间能对上的点太少",
    Reason.LITTLE_GROUND: "和地面一致的点太少",
    Reason.WRONG_WALK: "地面移动的距离和角色走的对不上",
    Reason.LOST: "画面平移量未知，跟丢了位置",
    Reason.NEW_ZONE: "换了区域",
}
KEEPS_THE_WAY: Final = {Reason.FEW_MATCHES, Reason.LITTLE_GROUND, Reason.WRONG_WALK}
"""Cleared for one of these the map has lost its heights only (`TerrainMapper.cleared`)."""


@dataclass(frozen=True, slots=True)
class TerrainView:
    """The map as the page shows it for one frame."""

    text: str
    alert: bool = False
    overlay: bytes | None = None
    """A PNG with transparency that covers the whole frame; None when there is no map or it does
    not fit the frame."""


class TerrainWatch:
    """Keeps the map while the page asks for it."""

    def __init__(
        self,
        latest: Callable[[], Frame | None],
        *,
        zone: Callable[[], str | None] = lambda: None,
        agent: Callable[[], MapKeeper | None] = lambda: None,
        now_ns: Callable[[], int] = time.monotonic_ns,
        background: bool = True,
    ) -> None:
        """`agent` gives the map the rule agent is using, if it uses one. Without `background`
        there is no thread: tests call `look_once`."""
        self._latest = latest
        self._zone = zone
        self._agent = agent
        self._now_ns = now_ns
        self._background = background
        self._lock = threading.Lock()
        """Guards when somebody last asked, and the thread."""
        self._asked_ns: int | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._forget()

    def _forget(self) -> None:
        self._map = MapKeeper()
        self._pan = PanEstimator()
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
        while True:
            started_ns = self._now_ns()
            if not self.look_once():
                return
            took_s = (self._now_ns() - started_ns) / 1e9
            if self._stop.wait(max(0.0, LOOK_PERIOD_S - took_s)):
                return

    # --- one look ------------------------------------------------------------------------------

    def look_once(self) -> bool:
        """Look at the newest frame unless it was looked at already. False, with the map thrown
        away, when nobody has asked for `IDLE_S`. Never raises: the page shows the failure."""
        with self._lock:
            idle = self._asked_ns is None or self._now_ns() - self._asked_ns > IDLE_S * 1e9
            if idle:
                self._thread = None
                self._forget()
                return False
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
        if self._agent() is not None:
            if self._map.last_frame is not None:
                self._forget()  # nobody follows the character on it from here on
            return
        frame, last = self._latest(), self._map.last_frame
        if frame is None or (last is not None and last.meta == frame.meta):
            return
        self._map.see(frame, self._pan.update(frame.pixels), self._zone())

    # --- showing it ----------------------------------------------------------------------------

    def view(self, frame: Frame) -> TerrainView:
        """The map over this frame, which may be a little older or newer than the last look."""
        agents = self._agent()
        if agents is None and self._problem is not None:
            return TerrainView(f"出错：{self._problem}", alert=True)
        state = (agents or self._map).state()
        if state is None:
            return TerrainView("正在启动")
        found = self._draw(state, frame)
        if agents is None:
            return found
        return replace(found, text=f"agent 正在用的图。{found.text}")

    def _draw(self, state: MapState, frame: Frame) -> TerrainView:
        last, now_s = state.look, self._now_ns() / 1e9
        if now_s - last.at_s > STALE_S:
            return TerrainView(f"{now_s - last.at_s:.0f} 秒没有新的画面，不显示", alert=True)
        text, alert = say(state, now_s)
        if state.updated_s is None and state.chart.character.distance(START) < STILL_PX:
            return TerrainView(text, alert)
        pan = PanEstimator()
        pan.update(last.frame.pixels)
        shift = pan.update(frame.pixels)
        if shift is None:
            return TerrainView(f"{text}。和这一帧对不上，不显示", alert=True)
        return TerrainView(text, alert, overlay_png(state.chart, shift, terrain_in(frame.pixels)))


def say(state: MapState, now_s: float) -> tuple[str, bool]:
    """What the map is doing, and whether that is a warning."""
    last, cleared, updated_s = state.look, state.cleared, state.updated_s
    seen, alert = last.seen, False
    if isinstance(seen, Relief):
        text = f"正常更新，这次耗时 {last.ms:.0f} 毫秒"
    elif seen.reason is Reason.FRAME_SIZE:
        return f"用不了：{REASONS[seen.reason]}", True
    elif cleared is not None and cleared[0] == last.at_s:
        kept = "高低，走过的路还在" if seen.reason in KEEPS_THE_WAY else ""
        text, alert = f"刚刚清空{kept}，重新开始", True
    elif seen.reason in REASONS:
        text, alert = f"这次没看清（{REASONS[seen.reason]}），保留原来的图", True
    elif last.shift is None or last.shift.length < STILL_PX:
        text = "站着不动，所以不更新"
    else:
        text = "正在走，还没走够测量一次的距离"
    if updated_s is None:
        text += "。还没有图，走一小段路就有"
    elif not isinstance(seen, Relief):
        text += f"。图是 {now_s - updated_s:.0f} 秒前更新的"
    if cleared is not None and now_s - cleared[0] <= CLEARED_SHOWN_S:
        why = REASONS.get(cleared[1].reason, str(cleared[1].reason))
        what = "高低" if cleared[1].reason in KEEPS_THE_WAY else ""
        text += f"。{now_s - cleared[0]:.0f} 秒前清空过{what}：{why}"
    return text, alert


START: Final = WorldPoint(0.0, 0.0)
"""Where a mapper that has not moved stands."""


def overlay_png(chart: Chart, shift: Shift, terrain: Mask) -> bytes:
    """The map as a transparent picture over a frame that shows it `shift` client pixels further.

    A pixel of that frame shows the ground that the chart's own frame showed `shift` before it.
    Drawn on the shrunken view the map is made from, whose pixels are about as fine as the chart's
    cells. `terrain` is that of the frame shown. The HUD stays clear, and so does the character
    but for obstacles behind it, which a way has to keep off (Issue #184)."""
    at = np.array([chart.character.x - shift.dx, chart.character.y - shift.dy])
    rows, columns, inside = chart.index(GROUND.astype(np.float64) + at)
    what: NDArray[np.uint8] = np.where(inside, chart.cells[rows, columns], Ground.UNKNOWN)
    sources, obstacle = chart.sources[rows, columns], what == Ground.OBSTACLE
    colour = what.copy()
    colour[inside & (sources == Source.WALKED)] = WALKED_COLOUR
    colour[obstacle & (sources == Source.OUTLINE)] = OUTLINED_COLOUR
    colour[obstacle & (sources == Source.THING)] = ORE_COLOUR
    picture = COLOURS[colour]
    picture[~NO_HUD | (~terrain & ~obstacle)] = 0
    ok, png = cv2.imencode(".png", picture)
    if not ok:
        raise RuntimeError("could not encode the obstacle map")
    return png.tobytes()
