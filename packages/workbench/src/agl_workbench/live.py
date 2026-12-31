"""The live page's view of the state tree (Issue #67): what the tree concludes right now, read
only.

Every request of the page asks `Workbench.peek_state`, which pins nothing and keeps no snapshot,
so watching never pushes out a snapshot Claude's input names. The page knows nothing of the tree
but its shape: layers, states and elements are read from `GAME_TREE` and the results, so a new
tree version (another element, another state) shows up without changes here.

Once the page has asked, a watcher thread keeps looking every `WATCH_PERIOD_S`, so the timeline of
changes (the last `TIMELINE_S` seconds) goes on while the page is closed or reloaded; it stops
`WATCH_IDLE_S` after the last request, so nothing runs when nobody watches (Issue #80).

The regions drawn over the thumbnail are the tree's own `Feature.rects`: what is drawn is what is
measured. A region counts as `seen` when its feature is there, whatever the elements that use it
ask for: `target_frame_or_glow` wants the target plate, `not_engaged` wants none, and both read the
same rectangle (decision of 2026-12-24 in #80).

Next to the tree's verdict the page shows what the fast look at the health bars read last
(`agl_workbench.combat`, Issue #134): it runs whether or not a page is open.

With "show the obstacle map" ticked the page asks for `agl_workbench.terrain_live` too (Issue
#178); without it nothing of that runs.

The last `LOOKS_KEPT` looks keep their raw frame, so that the frame on the page, or one the timeline
has just listed, can still be marked as misjudged (Issue #79). Marking holds the frame (`hold`)
while the user fills in the form: at most `HELD_KEPT` frames, for `HOLD_S`. Both are bounded, about
8 MB a frame at 1080p, and the looks are dropped when the watcher stops.
"""

import contextlib
import datetime
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final

import cv2
import numpy as np
from pydantic import JsonValue

from agl_agent.policy import FightMode
from agl_agent.state import CALIBRATED_SIZE, GAME_TREE, ClientRect, Element, Feature, Layer, Scene
from agl_agent.state.combat import Skill, SkillBarLook, SkillLook, SkillState
from agl_agent.zone import ZONE_LINE_RECT
from agl_contracts import ElementResult, FrameMeta, Gauge, HitEvent, LayerResult, Situation
from agl_io.capture import Frame, Pixels
from agl_workbench.combat import LOOK_PERIOD_S, CombatView
from agl_workbench.fight_shadow import ShadowView
from agl_workbench.screenshot import JPEG_QUALITY
from agl_workbench.service import Peek, Workbench
from agl_workbench.status import ZoneStatus
from agl_workbench.terrain_live import TerrainView

TIMELINE_S: Final = 600
"""How far back the timeline of state changes reaches."""
THUMB_SIZE: Final = (480, 270)
"""The thumbnail's width and height: a quarter of 1920x1080 on each side."""
LOOKS_KEPT: Final = 15
"""How many of the last looks keep their picture, raw and as a thumbnail: a page always gets the
thumbnail of the frame it describes, and a change on the timeline can be marked for some seconds."""
OVERLAYS_KEPT: Final = 3
"""The page asks for the picture of the obstacle map right after the fragment that names it."""
HELD_KEPT: Final = 3
"""How many frames may be held for the marking form at once; the oldest is let go."""
HOLD_S: Final = 600
"""How long a frame is held for the marking form."""
WATCH_PERIOD_S: Final = 1.0
WATCH_IDLE_S: Final = 600
"""How long after the page's last request the watcher goes on."""
NEAR: Final = 0.25
"""A value closer to its threshold than this share of the way to `absent` or `present` is near."""
UNKNOWN: Final = "unknown"
HITS_SHOWN: Final = 10
STALE_READING_S: Final = 1.0
"""A reading older than this is marked as old: no new frames, or the fast look has stopped."""
SITUATIONS: Final = {
    Situation.NO_TARGET: "没有目标",
    Situation.SELECTED: "只选中",
    Situation.FIGHTING: "战斗中",
}
SHADOW_MODES: Final = {
    FightMode.IDLE: "现在没有战斗",
    FightMode.IDENTIFY: "战斗中，正在认目标",
    FightMode.ATTACK: "战斗中，会还手",
    FightMode.STOPPED: "战斗中，已经停手",
}
UNKNOWN_ZONE: Final = {
    "no_picture": "没有新的画面",
    "not_shown": "画面上没有小地图下方那一行（加载、黑屏，或者被面板挡住）",
    "confirming": "正在确认",
    "learning": "没见过的地图，换到不同的背景前多读几次后登记",
    "not_read": "没见过的地图，名字读不准",
    "too_alike": "读到的名字和见过的地图只差一两个字母，多半是读错了",
    "no_ocr": "没见过的地图，文字识别用不了",
}
PAUSED: Final = "（没有页面打开，停止记录）"
"""The timeline's entry for the moment the watcher stopped."""


@dataclass(frozen=True, slots=True)
class Margin:
    """How far one feature's value is from its threshold, scaled by `absent` and `present`."""

    feature: str
    held: bool
    percent: int
    """0 at the threshold, 100 at `present` or beyond, -100 at `absent` or beyond."""

    @property
    def near(self) -> bool:
        return abs(self.percent) < NEAR * 100


@dataclass(frozen=True, slots=True)
class RegionBox:
    """Where one feature was looked for, to draw over the thumbnail."""

    feature: str
    seen: bool
    value: float
    rects: tuple[ClientRect, ...]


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
    margins: tuple[Margin, ...] = ()
    regions: tuple[str, ...] = ()
    """The features whose regions it reads, gates included: the boxes that belong to the row."""


@dataclass(frozen=True, slots=True)
class StateRow:
    """One candidate state of a layer and its elements."""

    name: str
    held: bool
    chosen: bool
    elements: tuple[ElementRow, ...]
    expanded: bool = True
    """Shown in full at first: the state the tree went into, or one of several that held."""

    @property
    def passed(self) -> int:
        return sum(element.passed for element in self.elements)

    @property
    def regions(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for e in self.elements for name in e.regions))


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
    markable: bool = False
    """Its raw frame is still in memory, so it can be marked as misjudged (Issue #79)."""


@dataclass(frozen=True, slots=True)
class CombatLine:
    """One line of the fast look's part of the page."""

    name: str
    text: str
    alert: bool = False


@dataclass(frozen=True, slots=True)
class HitLine:
    """One hit on the player, as the page lists it."""

    clock: str
    frame_id: int
    text: str


@dataclass(frozen=True, slots=True)
class ZoneView:
    """The line under the minimap: where it is read, and what it says (Issue #142). Its own thread
    reads it twice a second, so it can be of a frame shortly before or after the thumbnail's."""

    text: str
    seen: bool
    """The line is in the picture, whether its name is known or not."""
    rect: ClientRect = ZONE_LINE_RECT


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
    boxes: tuple[RegionBox, ...] = ()
    """Large regions first, so that small ones inside them stay in reach of the mouse."""
    frame_size: tuple[int, int] = CALIBRATED_SIZE
    """The coordinate system of `boxes` (`client_px`)."""
    zone: ZoneView | None = None
    """None when the picture has another size than the line's rectangle was measured on."""
    combat: tuple[CombatLine, ...] = ()
    hits: tuple[HitLine, ...] = ()
    """Newest first."""
    terrain: TerrainView | None = None
    """The obstacle map over this frame; None when the page did not ask for it."""


@dataclass(frozen=True, slots=True)
class Look:
    """One frame the tree judged for the page, with its raw picture."""

    frame: Frame
    path: tuple[LayerResult, ...]
    tree_version: int
    captured: datetime.datetime
    """Wall-clock time of the frame."""
    jpeg: bytes
    """The thumbnail."""
    jpeg_ms: float

    @property
    def frame_id(self) -> int:
        return self.frame.meta.frame_id

    @property
    def clock(self) -> str:
        return self.captured.strftime("%H:%M:%S")


class LiveMonitor:
    """Turns looks of the state tree into page views and keeps the timeline of changes."""

    def __init__(
        self,
        workbench: Workbench,
        *,
        wall: Callable[[], datetime.datetime] = datetime.datetime.now,
        background: bool = False,
    ) -> None:
        """Without `background` no thread watches; tests call `watch_once` by hand."""
        self._workbench = workbench
        self._wall = wall
        self._background = background
        self._look_lock = threading.Lock()
        """Held for a whole look, so that the page's and the watcher's are noted in order."""
        self._lock = threading.Lock()
        self._last: Peek | None = None
        self._looked_ns: int | None = None
        self._asked_ns: int | None = None
        """When the page last asked; the watcher stops `WATCH_IDLE_S` later."""
        self._changes: deque[tuple[int, Change]] = deque()
        """(at_ns, change), oldest first."""
        self._looks: OrderedDict[int, Look] = OrderedDict()
        """By frame id, oldest first, at most `LOOKS_KEPT`."""
        self._held: OrderedDict[int, tuple[int, Look]] = OrderedDict()
        """By frame id: (held since, look), the longest held first, at most `HELD_KEPT`."""
        self._overlays: OrderedDict[int, bytes] = OrderedDict()
        """The obstacle map over the last frames shown, by frame id, at most `OVERLAYS_KEPT`."""
        self._stop = threading.Event()
        self._watcher: threading.Thread | None = None
        self._layers = _layer_of_states()
        self._elements = _elements()

    def close(self) -> None:
        """Stop the watcher; the monitor starts none again."""
        with self._lock:
            self._stop.set()
            watcher = self._watcher
        if watcher is not None:
            watcher.join(timeout=5)

    def view(self, *, terrain: bool = False) -> LiveView:
        """Look now (or reuse the last look of the same frame) and describe it, with the obstacle
        map if asked."""
        self._asked()
        if terrain:
            self._workbench.terrain.ask()
        peek = self._look()
        # Age from now, not from the look: a reused look of a frame that stopped coming must
        # show the frame growing old (capture stalled), not frozen at its first age.
        now_ns = self._workbench.now_ns()
        frame = peek.frame
        with self._lock:
            changes = tuple(
                replace(change, markable=change.frame_id in self._looks)
                for _, change in reversed(self._changes)
            )
            look = None if frame is None else self._looks.get(frame.meta.frame_id)
        age_ms = None if frame is None else max(0, (now_ns - frame.meta.ts.monotonic_ns) // 10**6)
        combat = self._workbench.combat.view()
        return LiveView(
            path=path_text(peek.result.path),
            layers=self._rows(peek),
            tree_version=peek.tree_version,
            tree_ms=round(peek.tree_ms, 2),
            thumb_ms=None if look is None else round(look.jpeg_ms, 2),
            frame_id=None if frame is None else frame.meta.frame_id,
            frame_clock=None if age_ms is None else self._clock(age_ms),
            frame_age_ms=age_ms,
            run_id=self._workbench.run_id,
            changes=changes,
            boxes=self._boxes(peek),
            zone=None if frame is None else zone_view(self._workbench.zones.status(), frame.meta),
            combat=(
                *combat_lines(
                    combat,
                    now_ns,
                    None if frame is None else (frame.meta.width, frame.meta.height),
                ),
                *shadow_lines(self._workbench.fight_shadow.view()),
            ),
            hits=tuple(
                HitLine(
                    clock=self._clock((now_ns - hit.ts.monotonic_ns) // 10**6),
                    frame_id=hit.frame.frame_id,
                    text=hit_text(hit),
                )
                for hit in combat.hits[:HITS_SHOWN]
            ),
            terrain=self._terrain(frame) if terrain and frame is not None else None,
        )

    def _terrain(self, frame: Frame) -> TerrainView:
        found = self._workbench.terrain.view(frame)
        if found.overlay is not None:
            with self._lock:
                self._overlays[frame.meta.frame_id] = found.overlay
                while len(self._overlays) > OVERLAYS_KEPT:
                    self._overlays.popitem(last=False)
        return found

    def overlay(self, frame_id: int) -> bytes | None:
        """The obstacle map drawn for a frame shown just now, as a PNG."""
        with self._lock:
            return self._overlays.get(frame_id)

    def thumbnail(self, frame_id: int | None = None) -> tuple[int, bytes] | None:
        """The JPEG of a frame looked at lately, by default the last one, with its frame id; None
        when it is not kept (any more): never another frame instead."""
        with self._lock:
            if frame_id is None:
                look = next(reversed(self._looks.values()), None)
            else:
                look = self._find(frame_id)
        return None if look is None else (look.frame_id, look.jpeg)

    # --- holding a frame to mark it (Issue #79) ------------------------------------------------

    def hold(self, frame_id: int) -> Look | None:
        """Keep this frame for the marking form; None when it is not in memory any more."""
        self._asked()  # so the watcher, which lets go of everything at its end, outlives the hold
        with self._lock:
            look = self._find(frame_id)
            if look is not None:
                self._held[frame_id] = (self._workbench.now_ns(), look)
                self._held.move_to_end(frame_id)
                while len(self._held) > HELD_KEPT:
                    self._held.popitem(last=False)
        return look

    def held(self, frame_id: int) -> Look | None:
        """The frame if it is still held."""
        with self._lock:
            self._expire()
            found = self._held.get(frame_id)
        return None if found is None else found[1]

    def release(self, frame_id: int) -> None:
        with self._lock:
            self._held.pop(frame_id, None)

    def _find(self, frame_id: int) -> Look | None:
        self._expire()
        if (look := self._looks.get(frame_id)) is not None:
            return look
        held = self._held.get(frame_id)
        return None if held is None else held[1]

    def _expire(self) -> None:
        limit = self._workbench.now_ns() - HOLD_S * 10**9
        for frame_id in [i for i, (since, _) in self._held.items() if since < limit]:
            del self._held[frame_id]

    # --- watching ----------------------------------------------------------------------------

    def _asked(self) -> None:
        """The page asked: watch from now on."""
        with self._lock:
            self._asked_ns = self._workbench.now_ns()
            if self._background and self._watcher is None and not self._stop.is_set():
                self._watcher = threading.Thread(
                    target=self._watch, name="agl-live-watcher", daemon=True
                )
                self._watcher.start()

    def _watch(self) -> None:
        while not self._stop.wait(WATCH_PERIOD_S):
            if not self.watch_once():
                return

    def watch_once(self) -> bool:
        """One turn of the watcher: look, unless the page just did. False, with a timeline entry
        saying so, when nobody has asked for `WATCH_IDLE_S`; the next request starts it again."""
        now_ns = self._workbench.now_ns()
        with self._lock:
            self._expire()
            if self._asked_ns is None or now_ns - self._asked_ns > WATCH_IDLE_S * 10**9:
                self._watcher = None
                self._last = None  # the next look counts as new even if the frame is the same
                self._looks.clear()
                self._held.clear()
                if self._changes and self._changes[-1][1].path != PAUSED:
                    self._changes.append((now_ns, Change(self._clock(0), None, PAUSED)))
                return False
            looked_ns = self._looked_ns
        if looked_ns is None or now_ns - looked_ns >= WATCH_PERIOD_S * 10**9:
            # The watcher outlives a failing look; the page shows the same failure itself.
            with contextlib.suppress(Exception):
                self._look()
        return True

    def _look(self) -> Peek:
        with self._look_lock:
            peek = self._workbench.peek_state()
            with self._lock:
                self._looked_ns = self._workbench.now_ns()
                new = peek is not self._last
                self._last = peek
                if new:
                    self._note(peek)
                frame = peek.frame
                wanted = frame is not None and frame.meta.frame_id not in self._looks
            if frame is not None and wanted:
                started = time.perf_counter_ns()
                jpeg = thumbnail_jpeg(frame.pixels)
                ms = (time.perf_counter_ns() - started) / 1e6
                age_ns = self._workbench.now_ns() - frame.meta.ts.monotonic_ns
                captured = self._wall() - datetime.timedelta(microseconds=age_ns / 1000)
                look = Look(frame, peek.result.path, peek.tree_version, captured, jpeg, ms)
                with self._lock:
                    self._looks[look.frame_id] = look
                    while len(self._looks) > LOOKS_KEPT:
                        self._looks.popitem(last=False)
            return peek

    def _note(self, peek: Peek) -> None:
        """Remember a new look: a timeline entry when the path changed."""
        path = path_text(peek.result.path)
        frame = peek.frame
        if not self._changes or self._changes[-1][1].path != path:
            change = Change(
                clock=self._clock(0),
                frame_id=None if frame is None else frame.meta.frame_id,
                path=path,
            )
            self._changes.append((peek.at_ns, change))
        # The entry still in force stays, however old: it says what the path reads.
        while len(self._changes) > 1 and peek.at_ns - self._changes[0][0] > TIMELINE_S * 10**9:
            self._changes.popleft()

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
                    expanded=state == layer.state
                    or (layer.state is None and state in layer.matched),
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
        element = self._elements.get((result.state, result.name))
        features = () if element is None else element.features
        values = feature_values(features, result.value)
        return ElementRow(
            name=result.name,
            value=value_text(result.value),
            threshold=(None if element is None else element.threshold) or "-",
            passed=result.passed,
            required=result.required,
            confidence=result.confidence,
            margins=tuple(margin(f, values[f.name]) for f in features if f.name in values),
            regions=tuple(dict.fromkeys(name for f in features for name in _read_by(f))),
        )

    def _boxes(self, peek: Peek) -> tuple[RegionBox, ...]:
        """One box per feature the tree measured in this look. A frame of another size than the
        rectangles were measured on has no values, so no boxes either."""
        boxes: dict[str, RegionBox] = {}
        for result in peek.result.elements:
            element = self._elements.get((result.state, result.name))
            if element is None:
                continue
            values = feature_values(element.features, result.value)
            for f in element.features:
                if f.name in values and f.name not in boxes:
                    value = values[f.name]
                    boxes[f.name] = RegionBox(f.name, f.holds(value), value, f.rects)
        return tuple(sorted(boxes.values(), key=_area, reverse=True))


def zone_view(zone: ZoneStatus, meta: FrameMeta) -> ZoneView | None:
    if (meta.width, meta.height) != CALIBRATED_SIZE:
        return None
    seen = zone.problem is None and zone.unknown_because not in ("no_picture", "not_shown")
    return ZoneView(zone_text(zone), seen)


def zone_text(zone: ZoneStatus) -> str:
    """The zone in words, or why nobody knows it (Issue #92)."""
    if zone.problem is not None:
        return f"未知：读取出错（{zone.problem}）"
    if zone.name is None:
        why = UNKNOWN_ZONE.get(zone.unknown_because or "", zone.unknown_because)
        read = f"，这次读到 {zone.text}" if zone.text else ""
        ocr = f"：{zone.ocr_problem}" if zone.unknown_because == "no_ocr" else ""
        return f"未知：{why}{ocr}{read}"
    tier = "等级未知" if zone.tier is None else f"等级 {zone.tier}"
    return f"{zone.name}（{tier}），置信度 {zone.confidence:.2f}"


def combat_lines(
    view: CombatView, now_ns: int, size: tuple[int, int] | None
) -> tuple[CombatLine, ...]:
    """The fast look's last reading in words. A picture of another `size` than the rectangles were
    measured on is said to be that, and not to lack the name plate."""
    lines: list[CombatLine] = []
    if view.problem is not None:
        lines.append(CombatLine("读取出错", view.problem, alert=True))
    reading = view.reading
    if reading is None:
        lines.append(CombatLine("情况", "还没有读到画面"))
        return tuple(lines)
    age_s = max(0.0, (now_ns - reading.ts.monotonic_ns) / 1e9)
    old = age_s > STALE_READING_S
    wrong_size = None if size == CALIBRATED_SIZE else size
    if wrong_size is not None:
        wanted = "x".join(map(str, CALIBRATED_SIZE))
        situation = f"读不了：画面是 {wrong_size[0]}x{wrong_size[1]}，只校准过 {wanted}"
    elif reading.situation is None:
        situation = "左上角没有玩家名牌"
    else:
        situation = SITUATIONS[reading.situation]
    fighting = reading.situation is Situation.FIGHTING and not old
    lines.append(CombatLine("情况", situation, alert=wrong_size is not None or fighting))
    if reading.hp is not None and reading.mp is not None:
        lines.append(
            CombatLine("玩家", f"HP {gauge_text(reading.hp)}，MP {gauge_text(reading.mp)}")
        )
        flash = "没有基准头像，不判断变红" if reading.flash is None else ""
        flash = flash or ("变红" if reading.flash else "没有变红")
        lines.append(CombatLine("头像", f"光圈 {reading.glow:.2f}，{flash}"))
    if reading.target is not None:
        target = reading.target
        level = "等级未知" if target.level is None else f"等级 {target.level}"
        lines.append(
            CombatLine("目标", f"{level}，HP {gauge_text(target.hp)}，MP {gauge_text(target.mp)}")
        )
    pace = "" if view.looks_per_s is None else f"，每秒 {view.looks_per_s:g} 次"
    late = "，已经停了" if old else ""
    lines.append(
        CombatLine(
            "读取",
            f"第 {reading.frame.frame_id} 帧（{age_s:.2f} 秒前{late}），"
            f"耗时 {reading.read_ms:.1f} 毫秒{pace}（计划每 {LOOK_PERIOD_S * 1000:g} 毫秒一次）",
            alert=old,
        )
    )
    if view.avatar is not None:
        taken = view.avatar.record.taken_at.strftime("%Y-%m-%d %H:%M")
        lines.append(CombatLine("基准头像", f"{taken} 拍（{view.avatar.record.baseline_id}）"))
    return tuple(lines)


def shadow_lines(view: ShadowView) -> tuple[CombatLine, ...]:
    """What the counterattack rules would do. They only write it down (Issue #139)."""
    lines = [
        CombatLine("技能", skill_text(view.bar)),
        CombatLine("反击影子", f"只记录，不按键。{SHADOW_MODES[view.mode]}，已记 {view.fights} 场"),
    ]
    if view.last is not None:
        lines.append(CombatLine("最近的打算", f"第 {view.last.fight} 场，{view.last.reason}"))
    if view.problem is not None:
        lines.append(CombatLine("反击影子出错", view.problem, alert=True))
    return tuple(lines)


SKILL_STATES: Final = {
    SkillState.READY: "能用",
    SkillState.COOLING: "冷却中",
    SkillState.CASTING: "施法中",
    SkillState.UNKNOWN: "不知道",
}


def skill_text(bar: SkillBarLook) -> str:
    """The three skills in words, e.g. "Q 能用，W 冷却中（还剩 12 秒），E 能用"."""
    if bar.aiming:
        return "正在瞄准或选目标"
    return "，".join(f"{skill.upper()} {_skill(bar.of(skill))}" for skill in Skill)


def _skill(look: SkillLook) -> str:
    left = "" if look.left_s is None else f"（还剩 {look.left_s} 秒）"
    return SKILL_STATES[look.state] + left


def gauge_text(gauge: Gauge) -> str:
    if gauge.problem is not None:
        read = f"，读到 {gauge.text}" if gauge.text else ""
        return f"未知（{gauge.problem.value}{read}）"
    return f"{gauge.current}/{gauge.maximum}"


def hit_text(hit: HitEvent) -> str:
    """One hit in words, e.g. "掉 29（2307 → 2278），变红，置信度 0.97"."""
    if hit.damage is None:
        loss = "掉血量未知"
    else:
        loss = f"掉 {hit.damage}（{hit.hp_before} → {hit.hp_after}）"
    red = "不知道有没有变红" if hit.flash is None else "变红" if hit.flash else "没有看到变红"
    target = "" if hit.target_shown else "，没有目标框"
    return f"{loss}，{red}{target}，置信度 {hit.confidence:.2f}"


def feature_values(features: Sequence[Feature], value: JsonValue) -> dict[str, float]:
    """Each feature's number in an element's value (`Element.features` says how it is kept); empty
    when the element measured none, e.g. on a frame of the wrong size."""
    if isinstance(value, Mapping):
        found = {f.name: value.get(f.name) for f in features}
    else:
        found = {f.name: value for f in features} if len(features) == 1 else {}
    return {
        name: float(number)
        for name, number in found.items()
        if isinstance(number, int | float) and not isinstance(number, bool)
    }


def margin(feature: Feature, value: float) -> Margin:
    """`Feature.certainty` runs from 0.5 at the threshold to 1.0 at `absent` or `present`; here
    the same distance is signed and starts at 0."""
    held = feature.holds(value)
    distance = round((feature.certainty(value) - 0.5) * 200)
    return Margin(feature.name, held, distance if held else -distance)


def _area(box: RegionBox) -> int:
    return sum(rect.width * rect.height for rect in box.rects)


def _read_by(feature: Feature) -> tuple[str, ...]:
    """The feature and the ones that gate it: their rectangles are its `regions`."""
    gate = feature.gate
    return (feature.name,) if gate is None else (feature.name, *_read_by(gate.feature))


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


def _elements() -> dict[tuple[str, str], Element[Scene]]:
    """(state, element) -> the element."""
    return {
        (state.name, element.name): element
        for layer in _walk()
        for state in layer.states
        for element in state.elements
    }
