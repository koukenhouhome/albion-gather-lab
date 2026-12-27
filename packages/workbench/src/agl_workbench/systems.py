"""The page of detections and rules, `/systems` (Issue #153): what can be told, by which rules the
agent acts, what holds input back, and how each of them stands now.

The words come from `agl_workbench.catalog`. "Now" is read from what already runs: the state
tree's last look (the safety strip on every page asks for one a second), the fast look at the
health bars, the zone, the archive, and what the agent's own detector found. Nothing here starts a
detection of its own, except the state tree when nobody has asked for `PEEK_AGE_S`. It only reads:
it changes neither the lease nor the stop, keeps no snapshot and writes no file.

Without a picture everything that looks at it says why instead of showing the last value.
"""

import datetime
import math
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from agl_agent.policy import Mode
from agl_agent.state import CALIBRATED_SIZE, GAME_TREE, WINDOW_LAYER
from agl_agent.state.chat import ChatLine, chat_line
from agl_contracts import HudReading, Issuer, LayerResult
from agl_workbench.catalog import (
    Catalog,
    CatalogError,
    Family,
    Item,
    Level,
    Limit,
    Reliability,
    RunSettings,
    SystemId,
    load_catalog,
    tree_layers,
    value_text,
)
from agl_workbench.knowledge import MAPS_PATH, MONSTERS_PATH, TABS
from agl_workbench.live import STALE_READING_S, gauge_text
from agl_workbench.nodes_seen import NodesSeen
from agl_workbench.self_defence import locked
from agl_workbench.service import Workbench
from agl_workbench.status import WorkbenchStatus, guard_silent, stuck_text
from agl_workbench.triggers import RuleHistory, Trigger

PEEK_AGE_S: Final = 1.5
"""A look of the state tree older than this is taken again: the strip asks once a second."""
OLD_PICTURE_S: Final = 2.0
"""No new frame for this long: what was read off the last one is not "now"."""
HIT_SHOWN_S: Final = 10.0
SOURCE_URL: Final = "https://github.com/koukenhouhome/albion-gather-lab/blob/main/"
"""Where the evidence can be read: the repository is public (ADR 0002)."""

_KNOWLEDGE: Final[Mapping[str, str]] = {
    "monster_name": MONSTERS_PATH,
    "zone": MAPS_PATH,
}
"""Item -> the page of the knowledge base about what it recognises."""

type Dot = Literal["on", "off", "alert"]
type Tone = Literal["good", "warn", "bad", "plain"]

_TAGS: Final[Mapping[Level, tuple[str, Tone]]] = {
    Level.NO_PICTURE: ("不看画面", "plain"),
    Level.HOLDOUT: ("独立测试达标", "good"),
    Level.WEAK: ("弱", "bad"),
    Level.PENDING: ("待实测", "warn"),
    Level.FEW: ("样本少", "warn"),
    Level.UNSUPPORTED: ("不支持", "bad"),
}
FAMILIES: Final[Mapping[Family, tuple[str, str]]] = {
    "gather": ("采矿", "agent 运行时使用"),
    "fight": ("反击", "影子模式，只记录，不按键"),
    "defence": ("采矿途中自卫", "打开自卫的 agent 运行时使用"),
}


@dataclass(frozen=True, slots=True)
class Now:
    """How something stands at this moment."""

    text: str
    dot: Dot = "off"
    detail: str = ""


@dataclass(frozen=True, slots=True)
class Tag:
    text: str
    tone: Tone


@dataclass(frozen=True, slots=True)
class Link:
    text: str
    url: str


@dataclass(frozen=True, slots=True)
class Proof:
    """Where a reliability comes from."""

    tag: Tag
    lines: tuple[str, ...]
    evidence: tuple[Link, ...]


@dataclass(frozen=True, slots=True)
class Setting:
    name: str
    value: str


@dataclass(frozen=True, slots=True)
class StateView:
    key: str
    name: str
    note: str
    held: bool
    proof: Proof
    elements: tuple[tuple[str, str], ...]
    """(name, threshold) of what the tree measures for it; "-" where there is no threshold."""


@dataclass(frozen=True, slots=True)
class ItemView:
    key: str
    name: str
    about: str
    note: str
    now: Now
    tags: tuple[Tag, ...]
    states: tuple[StateView, ...]
    proof: Proof | None
    settings: tuple[Setting, ...]
    knowledge: Link | None
    """The page of the knowledge base about what it recognises."""


@dataclass(frozen=True, slots=True)
class SystemView:
    letter: SystemId
    name: str
    asks: str
    how: str
    summary: str
    notice: str
    """What keeps the whole of it from working."""
    items: tuple[ItemView, ...]


@dataclass(frozen=True, slots=True)
class Fired:
    """When a rule last had its say."""

    text: str
    trigger: Trigger | None = None


@dataclass(frozen=True, slots=True)
class RuleView:
    name: str
    uses: tuple[SystemId, ...]
    when: str
    does: str
    settings: tuple[Setting, ...]
    fired: Fired


@dataclass(frozen=True, slots=True)
class GroupView:
    key: str
    name: str
    about: str
    uses: tuple[SystemId, ...]
    rules: tuple[RuleView, ...]
    fired: Fired
    """The latest of its rules."""


@dataclass(frozen=True, slots=True)
class FamilyView:
    name: str
    mode: str
    count: int
    groups: tuple[GroupView, ...]


@dataclass(frozen=True, slots=True)
class LimitView:
    key: str
    name: str
    about: str
    now: Now
    settings: tuple[Setting, ...]


@dataclass(frozen=True, slots=True)
class HelperView:
    name: str
    about: str
    settings: tuple[Setting, ...]


@dataclass(frozen=True, slots=True)
class SystemsView:
    tree_version: int
    systems: tuple[SystemView, ...] = ()
    helpers: tuple[HelperView, ...] = ()
    families: tuple[FamilyView, ...] = ()
    limits: tuple[LimitView, ...] = ()
    problems: tuple[str, ...] = ()


class SystemsMonitor:
    """Puts the page together. Any thread may call `view`."""

    def __init__(
        self,
        workbench: Workbench,
        decisions_dir: Path,
        fights_dir: Path,
        *,
        wall: Callable[[], datetime.datetime] = datetime.datetime.now,
    ) -> None:
        self._workbench = workbench
        self._history = RuleHistory(decisions_dir, fights_dir)
        self._wall = wall
        self._catalog: Catalog | None = None

    def view(self, status: WorkbenchStatus, zone_text: str) -> SystemsView:
        """`zone_text` is what the overview says about the zone."""
        # Read with the first request: a broken text must not keep the workbench from starting.
        if self._catalog is None:
            try:
                self._catalog = load_catalog()
            except CatalogError as error:
                return SystemsView(GAME_TREE.version, problems=(str(error),))
        catalog = self._catalog
        settings = self._workbench.settings
        values = settings.values()

        def shown(names: tuple[str, ...]) -> tuple[Setting, ...]:
            return tuple(_setting(catalog, name, values[name]) for name in names)

        path, tree_problem = self._path()
        now = {
            **_layers_now(catalog, path, status),
            **_nodes_now(catalog, status, self._workbench.node_watch.last(), self._ns(), settings),
            **self._readings_now(status, zone_text),
        }
        held = {layer.state for layer in path if layer.state is not None}
        summaries: Mapping[SystemId, str] = {
            "A": _path_summary(catalog, path, status),
            "B": _nodes_summary(now["tin_available"], status),
            "C": _readings_summary(now, status),
        }
        systems = tuple(
            SystemView(
                letter=letter,
                name=system.name,
                asks=system.asks,
                how=system.how,
                summary=summaries[letter],
                notice=_agent_notice(status) if letter == "B" else "",
                items=tuple(
                    _item_view(key, item, now[key], shown(item.params), held)
                    for key, item in catalog.items.items()
                    if item.system == letter
                ),
            )
            for letter, system in catalog.systems.items()
        )
        fired, problem = self._history.update()
        limits = self._limits_now(status, settings)
        return SystemsView(
            tree_version=GAME_TREE.version,
            systems=systems,
            helpers=tuple(HelperView(h.name, h.about, shown(h.params)) for h in catalog.helpers),
            families=tuple(self._family(catalog, family, fired, shown) for family in FAMILIES),
            limits=tuple(
                LimitView(
                    limit.value,
                    catalog.limits[limit].name,
                    catalog.limits[limit].about,
                    limits[limit],
                    shown(catalog.limits[limit].params),
                )
                for limit in Limit
            ),
            problems=tuple(p for p in (tree_problem, problem) if p is not None),
        )

    # --- now ------------------------------------------------------------------------------------

    def _ns(self) -> int:
        return self._workbench.now_ns()

    def _path(self) -> tuple[tuple[LayerResult, ...], str | None]:
        """What the tree concluded, or nothing and why it failed: the rest is still worth seeing."""
        peek = self._workbench.last_peek
        if peek is None or self._ns() - peek.at_ns > PEEK_AGE_S * 1e9:
            try:
                peek = self._workbench.peek_state()
            except Exception as error:
                return (), f"状态树出错：{type(error).__name__}: {error}"
        return peek.result.path, None

    def _readings_now(self, status: WorkbenchStatus, zone_text: str) -> dict[str, Now]:
        """System C. Each says why when it cannot tell."""
        blocked = no_picture(status)
        if blocked is not None:
            return dict.fromkeys(("figures", "hits", "monster_name", "zone", "chat_line"), blocked)
        chat = self._chat_now()
        zone = status.zone
        if zone.name is not None:
            zone_now = Now(zone.name, "on", zone_text)
        else:
            zone_now = Now("未知", "alert" if zone.problem is not None else "off", zone_text)
        combat = self._workbench.combat.view()
        reading = combat.reading
        if combat.problem is not None:
            broken = Now("读取出错", "alert", combat.problem)
        elif reading is None:
            broken = Now("还没有读到画面")
        elif (age := (self._ns() - reading.ts.monotonic_ns) / 1e9) > STALE_READING_S:
            broken = Now("读数停了", "alert", f"最后一次在 {age:.0f} 秒前")
        elif reading.situation is None:
            broken = Now("看不到", "off", "左上角没有玩家名牌")
        else:
            broken = None
        if reading is None or broken is not None:
            why = broken or Now("还没有读到画面")
            return {
                **dict.fromkeys(("figures", "hits", "monster_name"), why),
                "zone": zone_now,
                "chat_line": chat,
            }
        hit = next(iter(combat.hits), None)
        ago = None if hit is None else (self._ns() - hit.ts.monotonic_ns) / 1e9
        if hit is None or ago is None:
            hits = Now("没有", "off", "这次运行还没有挨过打")
        else:
            lost = "掉血量未知" if hit.damage is None else f"掉 {hit.damage}"
            hits = Now(f"{ago:.0f} 秒前，{lost}", "on" if ago <= HIT_SHOWN_S else "off")
        return {
            "figures": _figures_now(reading),
            "hits": hits,
            "monster_name": self._name_now(status, reading),
            "zone": zone_now,
            "chat_line": chat,
        }

    def _chat_now(self) -> Now:
        frame = self._workbench.newest_frame()
        line = ChatLine.UNKNOWN if frame is None else chat_line(frame)
        if line is ChatLine.CLOSED:
            return Now("关着", "on")
        if line is ChatLine.OPEN:
            return Now("开着，或留着没发的字", "off", "不按键")
        return Now("判不出来", "off", "当作可能开着，不按键")

    def _name_now(self, status: WorkbenchStatus, reading: HudReading) -> Now:
        archive = status.archive
        if archive is None:
            return Now("读不了", "off", "没有启用数据库，不建怪物档案")
        trouble = archive.names_problem or archive.problem
        detail = "" if trouble is None else f"读不了新的名称：{trouble}"
        if reading.target is None:
            return Now("没有目标", "off", detail)
        known = self._workbench.known_target(reading)
        if known is None:
            return Now("还没认出", "off", detail or "和档案里的都对不上，或者正在读")
        name = known.name or "名称没读准"
        return Now(name, "on", "已确认" if known.confirmed else "只是候选，还没确认")

    def _limits_now(self, status: WorkbenchStatus, settings: RunSettings) -> Mapping[Limit, Now]:
        control = status.input
        if not control.monitor_alive:
            stop = Now("停止键无效", "alert", "按键监视没有运行，请重启工作台")
        elif control.pending_release is not None:
            stop = Now("有键松不开", "alert", stuck_text(control.pending_release))
        elif control.emergency_stopped:
            stop = Now("停着", "alert")
        else:
            stop = Now("没有急停", "on")
        human = control.since_human_input_s
        if human is None:
            human_now = Now("这次运行还没动过", "on")
        elif human < settings.input.human_quiet_s:
            human_now = Now("你刚动过", "alert")
        else:
            human_now = Now(f"{human:.0f} 秒前动过", "on")
        holder = control.lease_holder
        left = control.lease_left_s or 0.0
        age_ms = status.capture.latest_frame_age_ms
        if age_ms is None:
            fresh = no_picture(status) or Now("没有画面")
        elif age_ms > settings.input.latest_frame_max_age_s * 1000:
            fresh = Now(f"太旧，{age_ms / 1000:.1f} 秒前", "alert")
        else:
            fresh = Now(f"{age_ms} 毫秒前", "on")
        return {
            Limit.STOP: stop,
            Limit.HUMAN: human_now,
            Limit.LEASE: (
                Now("没有人持有")
                if holder is None
                else Now(f"{holder.value}，还剩 {left:.0f} 秒", "on")
            ),
            Limit.FRESH: fresh,
            Limit.RATE: Now(f"每秒 {settings.input.rate_per_s:g} 次", "on"),
            Limit.GUARD: _guard_now(status),
            Limit.FIGHT_GUARD: _fight_guard_now(status),
            Limit.SELF_DEFENCE: self._self_defence_now(status),
        }

    def _self_defence_now(self, status: WorkbenchStatus) -> Now:
        """Whether the agent may strike back, and why not."""
        agent = status.agent
        if agent.running and agent.self_defence:
            return Now("打开", "on", f"这次运行战斗 {agent.fights} 次")
        why = [
            "每次启动 agent 时单独打开"
            if locked() is None
            else "锁着，要求打开也会被拒绝，等 #142 实测、你同意后才能放行"
        ]
        if status.archive is None:
            why.append("没有启用数据库，认不出目标")
        if status.authorisation.standing != "allowed":
            why.append("这张地图现在没有你的打怪授权，或者读不出地图名")
        shadow = self._workbench.fight_shadow.view()
        if shadow.problem is not None:
            why.append(f"影子记录出错：{shadow.problem}")
        return Now("关闭，影子模式", "off" if shadow.problem is None else "alert", "。".join(why))

    # --- rules ----------------------------------------------------------------------------------

    def _family(
        self,
        catalog: Catalog,
        family: Family,
        fired: Mapping[tuple[Family, str], Trigger],
        shown: Callable[[tuple[str, ...]], tuple[Setting, ...]],
    ) -> FamilyView:
        wall = self._wall()
        texts = catalog.rules[family]
        groups: list[GroupView] = []
        for key, group in catalog.groups.items():
            if group.family != family:
                continue
            mine = {name: rule for name, rule in texts.items() if rule.group == key}
            triggers = [fired[family, name] for name in mine if (family, name) in fired]
            latest = max(triggers, key=lambda t: t.at or datetime.datetime.min, default=None)
            groups.append(
                GroupView(
                    key=key,
                    name=group.name,
                    about=group.about,
                    uses=tuple(
                        letter
                        for letter in catalog.systems
                        if any(letter in rule.uses for rule in mine.values())
                    ),
                    rules=tuple(
                        RuleView(
                            name=name,
                            uses=rule.uses,
                            when=rule.when,
                            does=rule.does,
                            settings=shown(rule.params),
                            fired=_fired(fired.get((family, name)), wall),
                        )
                        for name, rule in mine.items()
                    ),
                    fired=_fired(latest, wall),
                )
            )
        name, mode = FAMILIES[family]
        if family == "defence" and locked() is not None:
            mode = "锁着，现在打不开"
        return FamilyView(name, mode, len(texts), tuple(groups))


def _guard_now(status: WorkbenchStatus) -> Now:
    if (why := guard_silent(status)) is not None:
        return Now("没有在工作", "alert", f"{why}，请重启工作台")
    if status.input.lease_holder is None:
        return Now("有人持有租约时才看")
    return Now("正在看", "on")


def _fight_guard_now(status: WorkbenchStatus) -> Now:
    agent = status.agent
    guard = _guard_now(status)
    if guard.dot == "alert":
        return guard
    if agent.running and agent.self_defence and status.input.lease_holder is Issuer.AGENT:
        return Now("正在看", "on")
    return Now("用不到", "off", "没有打开自卫的 agent，看到目标或战斗就收回租约")


# --- pieces ---------------------------------------------------------------------------------------


def no_picture(status: WorkbenchStatus) -> Now | None:
    """Why there is nothing to look at now; None when there is a fresh picture of the right size."""
    game, capture = status.game, status.capture
    if not game.window_found:
        return Now("没有画面", "off", "没有游戏窗口")
    if game.minimized:
        return Now("没有画面", "off", "游戏窗口最小化了")
    if capture.latest_frame_age_ms is None:
        return Now("没有画面", "off", capture.last_error or "刚开始截屏，还没有画面")
    if capture.latest_frame_age_ms > OLD_PICTURE_S * 1000:
        return Now(
            "没有新画面", "alert", f"最后一帧在 {capture.latest_frame_age_ms / 1000:.0f} 秒前"
        )
    area = game.client_area
    if area is not None and (area.width, area.height) != CALIBRATED_SIZE:
        wanted = "x".join(map(str, CALIBRATED_SIZE))
        return Now("读不了", "alert", f"窗口是 {area.width}x{area.height}，只校准过 {wanted}")
    return None


def _layers_now(
    catalog: Catalog, path: tuple[LayerResult, ...], status: WorkbenchStatus
) -> dict[str, Now]:
    """System A: what each layer of the tree concluded, or why it was not asked."""
    if not path:
        return dict.fromkeys(tree_layers(), Now("出错", "alert", "状态树出错"))
    blocked = no_picture(status)
    results = {layer.layer: layer for layer in path}
    now: dict[str, Now] = {}
    above = ""
    for name in tree_layers():
        states = catalog.items[name].states
        result = results.get(name)
        if blocked is not None and name != WINDOW_LAYER:
            now[name] = blocked
        elif result is None:
            now[name] = Now("不用判断", "off", f"上一层是“{above}”")
        elif result.state is None:
            both = "、".join(states[state].name for state in result.matched)
            why = f"同时像：{both}" if both else "哪一种都不像"
            now[name] = Now("判不出来", "alert", why)
            above = "判不出来"
        else:
            above = states[result.state].name
            confidence = "" if result.confidence is None else f"置信度 {result.confidence:.2f}"
            now[name] = Now(above, "on", confidence)
    return now


def _path_summary(catalog: Catalog, path: tuple[LayerResult, ...], status: WorkbenchStatus) -> str:
    if not path:
        return "出错"
    if (blocked := no_picture(status)) is not None:
        return f"{blocked.text}：{blocked.detail}"
    names = [
        "判不出来" if layer.state is None else catalog.items[layer.layer].states[layer.state].name
        for layer in path
    ]
    return " > ".join(names[1:] or names)  # "visible" goes without saying


def _agent_notice(status: WorkbenchStatus) -> str:
    agent = status.agent
    return "" if agent.available else f"现在启动不了 agent：{agent.unavailable_reason}"


def _nodes_now(
    catalog: Catalog,
    status: WorkbenchStatus,
    seen: NodesSeen | None,
    now_ns: int,
    settings: RunSettings,
) -> dict[str, Now]:
    """System B: only while the agent runs, and never a count from an earlier picture."""
    agent = status.agent
    keys = ("tin_available", "tin_after")
    unsupported = {"other_nodes": Now("认不出")}
    if not agent.running:
        idle = Now("没有在检测", "off", "只在 agent 运行时检测")
        return {**dict.fromkeys((*keys, "node_done"), idle), **unsupported}
    done = Now(
        "正在采，还没采完" if agent.mode == Mode.GATHER else "没在采",
        "on" if agent.mode == Mode.GATHER else "off",
        f"这次运行采完 {agent.nodes_done} 个",
    )
    waiting = no_picture(status)
    if waiting is None and seen is None:
        waiting = Now("还没有结果", "off", "正在加载模型，或者还没看第一帧")
    if waiting is None and seen is not None and now_ns - seen.at_ns > OLD_PICTURE_S * 1e9:
        waiting = Now("没有新结果", "off", f"最后一次在 {(now_ns - seen.at_ns) / 1e9:.0f} 秒前")
    if waiting is not None or seen is None:
        return {
            **dict.fromkeys(keys, waiting or Now("还没有结果")),
            "node_done": done,
            **unsupported,
        }
    player = settings.gather.player
    counts: dict[str, Now] = {}
    for key in keys:
        found = [
            math.hypot(node.x - player.x, node.y - player.y)
            for node in seen.nodes
            if node.label == catalog.items[key].label
            and node.confidence >= settings.gather.min_node_confidence
        ]
        near = f"最近的 {min(found):.0f} 像素" if found else ""
        counts[key] = Now(f"{len(found)} 个", "on" if found else "off", near)
    return {**counts, "node_done": done, **unsupported}


def _nodes_summary(tin: Now, status: WorkbenchStatus) -> str:
    if not status.agent.running or not tin.text.endswith("个"):
        return tin.text
    return "，".join(filter(None, [f"锡矿 {tin.text}", tin.detail]))


def _figures_now(reading: HudReading) -> Now:
    if reading.hp is None or reading.mp is None:
        return Now("看不到", "off", "左上角没有玩家名牌")
    text = f"HP {gauge_text(reading.hp)}"
    detail = f"MP {gauge_text(reading.mp)}"
    if reading.target is not None:
        level = "未知" if reading.target.level is None else str(reading.target.level)
        detail += f"，目标等级 {level}，HP {gauge_text(reading.target.hp)}"
    return Now(text, "on" if reading.hp.known else "alert", detail)


def _readings_summary(now: Mapping[str, Now], status: WorkbenchStatus) -> str:
    if (blocked := no_picture(status)) is not None:
        return blocked.text
    zone = now["zone"].text
    return f"{now['figures'].text} · {'地图未知' if status.zone.name is None else zone}"


def _setting(catalog: Catalog, name: str, value: object) -> Setting:
    space, _, field = name.partition(".")
    about, unit = catalog.params[space][field]
    return Setting(about, value_text(value, unit))


def _tag(reliability: Reliability) -> Tag:
    text, tone = _TAGS[reliability.level]
    if reliability.level is Level.HOLDOUT and reliability.outdated:
        return Tag(f"{text}（旧版本）", "warn")
    return Tag(text, tone)


def _planned(reliability: Reliability) -> Tag:
    """The tag of a state, with the Issue that will test it."""
    tag = _tag(reliability)
    plan = reliability.plan or ""
    return Tag(f"{tag.text} {plan}", tag.tone) if plan.startswith("#") else tag


def _proof(reliability: Reliability) -> Proof:
    tag = _tag(reliability)
    lines: list[str] = []
    if reliability.score is not None:
        lines.append(f"成绩 {reliability.score}")
    if reliability.outdated:
        lines.append(
            f"用状态树版本 {reliability.tree_version} 测的，现在是版本 {GAME_TREE.version}，"
            "改动以后没有重新做独立测试"
        )
    if reliability.plan is not None:
        lines.append(f"实测：{reliability.plan}")
    lines.append(f"日期 {reliability.date}")
    return Proof(tag, tuple(lines), tuple(Link(p, SOURCE_URL + p) for p in reliability.evidence))


def _item_view(
    key: str, item: Item, now: Now, settings: tuple[Setting, ...], held: set[str]
) -> ItemView:
    states: tuple[StateView, ...] = ()
    if item.reliability is not None:
        plain = _tag(item.reliability)
        more = item.reliability.score or item.reliability.plan
        tags = (Tag(f"{plain.text} {more}" if more else plain.text, plain.tone),)
    else:
        order = tree_layers()[key].states
        states = tuple(
            StateView(
                key=state.name,
                name=item.states[state.name].name,
                note=item.states[state.name].note,
                held=state.name in held and now.dot == "on",
                proof=_proof(item.states[state.name].reliability),
                elements=tuple((e.name, e.threshold or "-") for e in state.elements),
            )
            for state in order
        )
        # One tag per kind: one weak state must not hide behind four good ones.
        kinds = Counter(_planned(item.states[state.name].reliability) for state in order)
        tags = tuple(
            tag if len(kinds) == 1 else Tag(f"{tag.text} {count}/{len(states)}", tag.tone)
            for tag, count in kinds.items()
        )
    return ItemView(
        key=key,
        name=item.name,
        about=item.about,
        note=item.note,
        now=now,
        tags=tags,
        states=states,
        proof=None if item.reliability is None else _proof(item.reliability),
        settings=settings,
        knowledge=next(
            (Link(tab.label, tab.path) for tab in TABS if tab.path == _KNOWLEDGE.get(key)), None
        ),
    )


def _fired(trigger: Trigger | None, wall: datetime.datetime) -> Fired:
    if trigger is None:
        return Fired("还没有触发过")
    return Fired("时间不明" if trigger.at is None else ago_text(trigger.at, wall), trigger)


def ago_text(at: datetime.datetime, wall: datetime.datetime) -> str:
    """ "3 秒前", "12 分钟前", then the time of day, with the date when it was not today."""
    seconds = max(0.0, (wall - at).total_seconds())
    if seconds < 60:
        return f"{seconds:.0f} 秒前"
    if seconds < 3600:
        return f"{seconds // 60:.0f} 分钟前"
    if at.date() == wall.date():
        return f"今天 {at:%H:%M}"
    return f"{at:%m-%d %H:%M}" if at.year == wall.year else f"{at:%Y-%m-%d}"
