"""The web application: the status page, the stop button and the MCP endpoint (ADR 0011).

Pages are rendered here from `WorkbenchStatus`; HTMX swaps in a fresh fragment every second. The
page has no control that clears the emergency stop (decision 4). The one request that clears it is
`POST /control/clear-stop` (Issue #101, ADR 0011 decision 5 as revised), sent by the `clear_stop`
command with the user's consent: it needs the MCP token, which our page does not have, and refuses
any request carrying an `Origin`, so no browser page can send it. The input controller decides
whether the stop may be cleared (only the one the workbench started with, or Claude's own).

The live page (`/live`, Issue #67) shows what the state tree concludes, once a second, through
`LiveMonitor`. Watching only reads: no snapshot is kept and no frame pinned. Marking a frame as
misjudged (Issue #79) holds it in memory while the form is open and then writes it to the flags
directory; those requests are writes like the ones below, and touch neither the lease nor the stop.

Writes (Issue #68, ADR 0011 decision 4 as revised): starting and stopping a recording writes to
disk, and starting the rule agent (Issue #89) lets it send input, so those requests need more
than `LocalOnly`'s checks. A synchronizer token, drawn anew at
every start, is rendered into our page and sent back by HTMX in `X-AGL-CSRF` (`hx-headers`); other
sites cannot read our page, so they cannot know it. The request must also carry an `Origin`, and it
must be ours: `LocalOnly` lets requests without one through, for programs that are not browsers,
and those use the MCP tools instead. The stop button and the agent's stop button keep needing
neither: stopping is always safe, and must work from a page whose token went stale.

The recordings pages (`/recordings`, Issue #81) change no recording; `recordings` finds what they
show. The list's page has the full form that starts one (Issue #154), the overview a short one.
`POST /recording/start-current` starts a recording of what the state tree concludes at that moment
and is a write like the others.

The knowledge base (`/knowledge/...`, Issue #155) only reads; `knowledge` has its routes.

Every page extends `base.html` (Issue #77): one `<head>`, the top navigation (`NAV`) and the
safety strip, a fragment of its own (`/status/strip`) polled every second, with the stop button
next to it. So every page shows whether the stop is on and can trip it, and every page carries the
page token for its writes. The strip reads the state path with `peek_state`, which judges each
frame once however many pages ask; `get_status` does not run the tree, so the path is not in it.
"""

import datetime
import json
import math
import secrets
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Final, Literal
from urllib.parse import parse_qsl

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from agl_contracts import Actor, DecisionKind, Issuer
from agl_workbench.agent_host import AgentBusyError
from agl_workbench.agent_task import MAX_RUN_MINUTES
from agl_workbench.authorisation import (
    AUTHORISED_MINUTES,
    MAX_AUTHORISED_MINUTES,
    AuthorisationError,
)
from agl_workbench.browse import Thumbnails, clip_link, frame_view, select
from agl_workbench.config import HOST, WorkbenchConfig
from agl_workbench.evidence import KEEP_MARKER, frame_path
from agl_workbench.flags import FlagError, FlagStore, judged_path
from agl_workbench.frames import SavedFrame, check_id, scan_run
from agl_workbench.knowledge import TABS, add_knowledge_routes
from agl_workbench.ledger import Filters, LedgerReader, decided_at
from agl_workbench.live import HOLD_S, LiveMonitor, Look, path_text, zone_text
from agl_workbench.mcp_tools import build_mcp
from agl_workbench.overview import (
    Row,
    agent_faults,
    capture_failed,
    combat_row,
    detector_row,
    split,
    state_row,
    text_row,
    zone_now,
)
from agl_workbench.recorder import (
    DEFAULT_FPS,
    DEFAULT_MAX_MINUTES,
    DEFAULT_MIN_FREE_GB,
    DEFAULT_SOURCE,
    MAX_FPS,
    MAX_MINUTES,
    MAX_NOTE_CHARS,
    NO_TARGET,
    RecordingBusyError,
    RecordingError,
    RecordingParams,
    Via,
)
from agl_workbench.recordings import (
    STOPS,
    Recording,
    RecordingFilters,
    find_picture,
    find_recording,
    list_recordings,
    recorded_frame_view,
    thumbnail_page,
)
from agl_workbench.security import BearerToken, LocalOnly
from agl_workbench.self_defence import SelfDefenceRefusedError, locked
from agl_workbench.service import AgentUnavailableError, Workbench
from agl_workbench.status import (
    NO_BACKUP_ROOT,
    PAUSE_OR_CONSENT,
    ArchiveStatus,
    AuthorisationStatus,
    CaptureStatus,
    DatabaseStatus,
    FocusStatus,
    GameStatus,
    InputStatus,
    LeaseEndStatus,
    PendingReleaseStatus,
    WorkbenchStatus,
    ZoneStatus,
    guard_silent,
    stuck_names,
    stuck_text,
)
from agl_workbench.systems import SystemsMonitor

MCP_PATH: Final = "/mcp"
CLEAR_STOP_PATH: Final = "/control/clear-stop"
_MAX_CLEAR_BYTES: Final = 4096
TOKEN_HEADER: Final = "x-agl-csrf"
"""Where our page sends its synchronizer token with every write request."""
_MAX_FORM_BYTES: Final = 4096
FLAGS_SHOWN: Final = 5
"""How many of the last marks the live page lists."""
_HERE: Final = Path(__file__).parent
_GB: Final = 10**9
_SAVED_FOREVER: Final = {"cache-control": "private, max-age=31536000, immutable"}
"""Saved frames never change (`FrameStore` writes each once), so browsers may keep them."""
_ASK_AGAIN: Final = {"cache-control": "no-cache"}
"""A recording's pictures: once a recording is deleted, a new one may take its name."""


@dataclass(frozen=True, slots=True)
class NavItem:
    path: str
    label: str


NAV: Final = (
    NavItem("/", "总览"),
    NavItem("/live", "实时检测"),
    NavItem("/systems", "检测和规则"),
    NavItem(TABS[0].path, "知识库"),
    NavItem("/decisions", "决策"),
    NavItem("/recordings", "录像"),
)
"""The top navigation of every page; a new page adds its item here."""


@dataclass(frozen=True, slots=True)
class Lamp:
    """One status lamp. `text` says what the colour says, for anyone who cannot tell colours."""

    name: str
    level: Literal["on", "off", "alert"]
    text: str


def lamps(status: WorkbenchStatus) -> list[Lamp]:
    """The five lamps of acceptance criterion 4, in page order."""
    return [
        _game_lamp(status.game),
        _window_lamp(status.game),
        _capture_lamp(status.capture, status.game),
        _lease_lamp(status.input),
        _stop_lamp(status.input),
    ]


def _game_lamp(game: GameStatus) -> Lamp:
    if game.window_found:
        return Lamp("游戏", "on", "正在运行")
    return Lamp("游戏", "off", "已启动，还没有窗口" if game.running else "没有运行")


def _window_lamp(game: GameStatus) -> Lamp:
    if game.foreground:
        return Lamp("窗口", "on", "在前台")
    return Lamp("窗口", "off", "已最小化" if game.minimized else "不在前台")


def _capture_lamp(capture: CaptureStatus, game: GameStatus) -> Lamp:
    if capture.running and game.minimized:
        return Lamp("截屏", "off", "窗口已最小化，没有新画面")
    if capture.running and capture.fps is None:
        return Lamp("截屏", "on", "刚开始截屏")
    if capture.fps is not None:
        # A capture that delivers nothing is a fault, not just "off".
        failed = capture_failed(capture, minimized=game.minimized)
        return Lamp("截屏", "alert" if failed else "on", f"{capture.fps:.1f} FPS")
    if capture.last_error is not None:
        return Lamp("截屏", "alert", "启动失败")
    return Lamp("截屏", "off", "没有在截屏")


def _lease_lamp(control: InputStatus) -> Lamp:
    if control.lease_holder is None:
        return Lamp("输入租约", "off", "没有人持有")
    left = control.lease_left_s or 0.0
    return Lamp("输入租约", "on", f"{control.lease_holder.value} 持有，还剩 {left:.0f} 秒")


def _stop_lamp(control: InputStatus) -> Lamp:
    if not control.monitor_alive:
        return Lamp("急停", "alert", "按键监视没有运行，Pause 键无效，请重启工作台")
    if control.emergency_stopped:
        return Lamp("急停", "alert", _stopped_text(control))
    if control.pending_release is not None:
        return Lamp("急停", "alert", stuck_text(control.pending_release))
    return Lamp("急停", "on", "没有急停，按 Pause 可以急停")


_CAUSES: Final = {
    "system/startup": "工作台启动",
    "claude/requested": "Claude 调用 emergency_stop",
    "user/requested": "网页“紧急停止”",
    "user/hotkey": "你按了 Pause",
    "system/injected_hotkey": "程序注入的 Pause",
    "system/monitor_unresponsive": "按键监视没有反应",
    "system/release_failed": "有键一直松不开",
}


def _stopped_text(control: InputStatus) -> str:
    """The stop's text while it is on: its cause, and who may clear it (Issue #101)."""
    cause = _CAUSES.get(control.stop_cause or "", control.stop_cause or "原因不明")
    if control.clear_stop_with == PAUSE_OR_CONSENT:
        return f"已急停（{cause}），按 Pause 解除，或经你同意由 Claude 解除"
    return f"已急停（{cause}），按 Pause 解除"


def _consent_clear_text(control: InputStatus) -> str | None:
    """While no stop is on: the stop was last cleared by Claude with the user's consent."""
    last = control.last_consent_clear
    if control.emergency_stopped or last is None:
        return None
    return f"急停由 Claude 经你同意解除（{last.ago_s:.0f} 秒前，同意原文：{last.consent}）"


_RELEASE_REASONS: Final = {
    "requested": "交还或收回租约",
    "send_failed": "发送失败",
    "game_not_foreground": "游戏不在前台",
    "hold_timeout": "按住太久",
    "previous_owner_crashed": "上次运行没有正常退出",
}


def _pending_text(pending: PendingReleaseStatus) -> str:
    """The diagnosis row: what is stuck, since when, and why it had to be released (#165)."""
    why = _RELEASE_REASONS.get(pending.reason) or _REASONS.get(pending.reason, pending.reason)
    return (
        f"{stuck_names(pending)} 还按着，松不开。松开的原因：{why}，"
        f"已经 {pending.for_s:.0f} 秒，试了 {pending.tries} 次：{pending.error}"
    )


@dataclass(frozen=True, slots=True)
class Strip:
    """The safety strip at the top of every page (Issue #77)."""

    stopped: bool
    """The stop is on, the key monitor is down so the stop key goes unseen, or a key cannot be
    released (Issue #165): the strip is red."""
    stop: str
    lease: str
    capture: str
    path: str
    recording: str
    focus: str = "还没切过"
    focus_failed: bool = False
    """The last attempt to bring the game to the front failed: the user has to click it."""


FOCUS_SHOWN_S: Final = 600
"""How long the strip shows the last focus attempt (Issue #39)."""


def strip(status: WorkbenchStatus, path: str) -> Strip:
    control = status.input
    if not control.monitor_alive:
        stop = "按键监视没有运行，Pause 键无效"
    elif control.emergency_stopped:
        stop = _stopped_text(control)
    else:
        cleared = _consent_clear_text(control)
        stop = "没有急停" if cleared is None else f"没有急停，{cleared}"
    if control.pending_release is not None:
        stop = f"{stuck_text(control.pending_release)}。{stop}"
    if control.lease_holder is None:
        lease = "没有人持有"
    else:
        lease = f"{control.lease_holder.value}，还剩 {control.lease_left_s or 0.0:.0f} 秒"
    fps = status.capture.fps
    capture = (
        "没有在截屏"
        if not status.capture.running
        else ("刚开始" if fps is None else f"{fps:.1f} FPS")
    )
    active = status.recording.active
    recording = (
        "没有在录" if active is None else f"正在录 {active.target}，{active.frames_written} 帧"
    )
    focus, focus_failed = _focus_text(control.last_focus)
    return Strip(
        stopped=control.emergency_stopped
        or not control.monitor_alive
        or control.pending_release is not None,
        stop=stop,
        lease=lease,
        capture=capture,
        path=path,
        recording=recording,
        focus=focus,
        focus_failed=focus_failed,
    )


def _focus_text(last: FocusStatus | None) -> tuple[str, bool]:
    """The strip's focus item, and whether it asks the user to click the game (Issue #39)."""
    if last is None or last.ago_s > FOCUS_SHOWN_S:
        return "还没切过" if last is None else "最近没有切换", False
    ago = f"{last.ago_s:.0f} 秒前"
    if last.outcome == "executed":
        how = {
            "set_foreground_window": "SetForegroundWindow",
            "attach_thread_input": "AttachThreadInput",
        }.get(last.method or "", "已在前台")
        return f"{ago}切到游戏（{how}）", False
    if last.reason == "focus_failed":
        return f"{ago}切不过去，请点一下游戏窗口", True
    if last.reason == "game_minimized":
        return f"{ago}游戏最小化了，请还原窗口", True
    return f"{ago}没有切（{last.reason}）", False


_REASONS: Final = {
    "engaged": "正在战斗，或者选中了目标（出现目标名牌或头像光圈）",
    "guard_blind": "守卫看不到画面",
    "guard_error": "守卫出错",
    "human_input": "你动了键盘或鼠标",
    "emergency_stop": "急停",
    "lease_expired": "租约到期",
    "monitor_down": "按键监视停止",
    "release_pending": "有键松不开",
}


def diagnosis(
    status: WorkbenchStatus,
    wall: datetime.datetime,
    min_free_gb: float,
    run_id: str | None = None,
) -> list[Row]:
    """Why Claude may have stopped: human input, the last lease taken away, disk, audit log.

    With `run_id`, the last lease taken away links to the frame page of its frame (#78). The
    overview shows the rows with a fault at the top and folds the others (`overview.split`)."""
    control = status.input
    end = control.last_lease_end
    human = control.since_human_input_s
    storage = status.storage
    frames = storage.frames_bytes
    free = storage.disk_free_bytes
    unread = storage.frames_measured_ago_s is not None and frames is None
    check_disk = "看数据目录所在的磁盘有没有接好、能不能打开"
    return [
        Row(
            "按住的键",
            "没有松不开的"
            if control.pending_release is None
            else _pending_text(control.pending_release),
            alert=control.pending_release is not None,
            fix=""
            if control.pending_release is None
            else f"自己按一下 {stuck_names(control.pending_release)}，松手后它就松开了。"
            "松开之前不接受新的输入",
        ),
        Row("人类输入", "这次运行还没有" if human is None else f"{human:.0f} 秒前"),
        _guard_row(status),
        Row(
            "上次收回租约",
            _lease_end_text(end, wall),
            href=None
            if run_id is None or end is None or end.frame_id is None
            else frame_url(run_id, end.frame_id),
        ),
        Row(
            "急停解除",
            _consent_clear_text(control) or "没有由 Claude 解除过",
            alert=_consent_clear_text(control) is not None,
            fix="你同意过就不用管，没有同意过，马上点“紧急停止”，再看审计日志",
        ),
        Row(
            "画面存档",
            (
                "正在测量"
                if storage.frames_measured_ago_s is None
                else "读不出大小"
                if frames is None
                else f"{frames / _GB:.1f} GB"
            )
            + f" / 上限 {storage.frames_limit_bytes / _GB:.0f} GB（{storage.frames_dir}）",
            alert=unread or (frames is not None and frames > storage.frames_limit_bytes),
            fix=check_disk
            if unread
            else f"重启工作台会删掉最旧的运行，还超出时，自己移走或删掉带 {KEEP_MARKER} 标记的运行",
        ),
        Row(
            "剩余磁盘",
            "读不出来" if free is None else f"{free / _GB:.1f} GB",
            alert=free is None or free < min_free_gb * _GB,
            fix=check_disk
            if free is None
            else f"腾出空间：不到 {min_free_gb:.0f} GB 时不能开始录像，正在录的会停下",
        ),
        Row(
            "审计日志",
            "能写"
            if control.audit_problem is None
            else f"写不了，不能给租约，也不能发送输入：{control.audit_problem}",
            alert=control.audit_problem is not None,
            fix="磁盘满就腾出空间，目录只读就改回可写，最后一行写坏了就删掉那半行，"
            "修好后重启工作台",
        ),
        _database_row(status.database),
        _archive_row(status.archive),
        text_row(status),
        detector_row(status),
    ]


def _guard_row(status: WorkbenchStatus) -> Row:
    """Whether the guard is at work (Issue #140): without it no fight ends a lease."""
    if (why := guard_silent(status)) is not None:
        return Row(
            "守卫",
            f"没有在工作，{why}：被怪攻击时没有人收回租约",
            alert=True,
            fix="重启工作台。之前不要启动 agent，也不要让 Claude 操作游戏",
        )
    if status.input.guard_looked_ago_s is None:
        return Row("守卫", "刚启动，还没有检查过")
    return Row("守卫", "正在工作")


def _archive_row(archive: ArchiveStatus | None) -> Row:
    """The archive of creatures: what it holds, and whatever keeps it from growing. That names
    cannot be read is the fault of `overview.text_row`; here it only says what that costs."""
    if archive is None:
        return Row("怪物档案", "没有启用")
    parts = [
        f"已确认 {archive.confirmed} 种，候选 {archive.candidates} 种",
        f"这次运行遇到 {archive.encounters} 次",
    ]
    fixes: list[str] = []
    if archive.names_problem is not None:
        parts.append(f"读不了名称，新的怪停在候选：{archive.names_problem}")
    if archive.pictures_full:
        parts.append("图片数量到了上限，不再存新图片")
        fixes.append("已有的档案照常能用，要继续存图片，让 Claude 调高上限")
    if archive.dropped:
        parts.append(f"来不及处理，丢了 {archive.dropped} 次读数")
        fixes.append("只是少几条记录，一直增加时，关掉别的占用大的程序")
    if archive.problem is not None:
        parts.append(f"出过错：{archive.problem}")
        fixes.append("不影响其他功能，反复出现时把这一行发给 Claude")
    return Row("怪物档案", "，".join(parts), alert=bool(fixes), fix="。".join(fixes))


def _zone_row(zone: ZoneStatus) -> Row:
    """Which zone the player is in, or why nobody knows (Issue #92)."""
    if zone.problem is not None:
        return Row(
            "当前地图",
            f"未知：读取出错（{zone.problem}）",
            alert=True,
            fix="反复出现时重启工作台，并把这一行发给 Claude",
        )
    return Row("当前地图", zone_text(zone))


def _database_row(database: DatabaseStatus | None) -> Row:
    """The local database: nothing else depends on it, but lost rows and missing backups show."""
    if database is None:
        return Row("数据库", "没有启用")
    if database.state == "unavailable":
        return Row(
            "数据库",
            f"用不了，其他功能照常：{database.problem}",
            alert=True,
            fix="按写出的原因处理，再重启工作台，办法见 docs/modules/database.md",
        )
    if database.state != "ready":
        return Row("数据库", "正在打开" if database.state == "opening" else "已关闭")
    parts = [f"能写，结构版本 {database.schema_version}"]
    fixes: list[str] = []
    if database.failed or database.dropped:
        lost = f"丢了 {database.failed + database.dropped} 次写入"
        parts.append(lost if database.problem is None else f"{lost}（{database.problem}）")
        fixes.append("看磁盘有没有满，修好后重启工作台，丢的记录补不回来")
    if database.backup_problem == NO_BACKUP_ROOT:
        parts.append("没有备份位置（没有设置 AGL_BACKUP_ROOT）")
        fixes.append(
            "把用户环境变量 AGL_BACKUP_ROOT 设成另一块盘上的文件夹，"
            "再重启终端和 Claude 桌面应用（docs/modules/database.md）"
        )
    elif database.backup_problem is not None:
        parts.append(f"没有备份成功：{database.backup_problem}")
        fixes.append("看备份盘有没有接好、有没有满，再重启工作台")
    else:
        parts.append(f"最近的备份 {database.last_backup}")
    return Row("数据库", "，".join(parts), alert=bool(fixes), fix="。".join(fixes))


def _lease_end_text(end: LeaseEndStatus | None, wall: datetime.datetime) -> str:
    if end is None:
        return "这次运行还没有"
    clock = (wall - datetime.timedelta(seconds=end.ago_s)).strftime("%H:%M:%S")
    frame = "没有画面" if end.frame_id is None else f"帧 #{end.frame_id}"
    reason = _REASONS.get(end.reason, end.reason)
    when = f"{clock}（{end.ago_s:.0f} 秒前）"
    return f"{end.holder.value} 的租约：{reason}（{end.reason}），{when}，{frame}"


def frame_url(run_id: str, frame_id: int) -> str:
    """The frame page of one frame (Issue #78)."""
    return f"/frames/{run_id}/{frame_id}"


def duration_text(seconds: float | None) -> str:
    """`m:ss`, or `-` when it is not known."""
    if seconds is None:
        return "-"
    whole = round(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def recording_text(status: WorkbenchStatus) -> str:
    """One line on the status page about the recording, running or last."""
    recording = status.recording
    if (active := recording.active) is not None:
        return (
            f"正在录 {active.target}（{active.source}/{active.segment}），{active.frames_written} "
            f"帧，丢 {active.frames_dropped} 帧，已录 {active.elapsed_s:.0f} 秒 / 最长 "
            f"{active.max_duration_s // 60} 分钟"
        )
    if (last := recording.last) is not None:
        return (
            f"没有在录，上一段 {last.source}/{last.segment}（{last.target}）{last.frames_written} "
            f"帧，丢 {last.frames_dropped} 帧，停止原因 {last.stop_reason}"
        )
    return "没有在录"


def recording_mark(status: WorkbenchStatus) -> str:
    """Names the recording that runs or ended last; another one means the list has changed."""
    recording = status.recording
    if (active := recording.active) is not None:
        return f"{active.source}/{active.segment} running"
    return "" if (last := recording.last) is None else f"{last.source}/{last.segment}"


AGENT_OUTCOMES: Final = {
    "running": "运行中",
    "finished": "已结束（agent 自己交还）",
    "stopped": "已停止",
    "lost_input": "失去租约后结束",
    "denied": "没拿到租约，已结束",
    "crashed": "出错结束",
}
AGENT_MODES: Final = {
    "hands_off": "等你松开键盘和鼠标",
    "regrowth": "等矿重新长出来",
    "seek": "找矿",
    "approach": "走向矿",
    "detour": "绕行",
    "gather": "采集中",
    "wait": "等画面稳定",
    "finished": "已交还",
    "hold": "看到目标，先停下",
    "fight": "自卫反击中",
    "down": "被打倒了，等站起来",
    "settle": "打完了，等画面稳定",
}
AGENT_ENDS: Final = {
    "time_up": "时间到了",
    "bag_full": "背包满了",
    "left_map": "离开了原来的地图",
    "nothing_gathered": "太久没有采到矿",
    "no_nodes_in_view": "看不到能采的矿",
    "engaged": "出现了目标或战斗",
    "occluded": "有面板挡住游戏",
    "dropped_to_login": "掉回登录画面",
    "transition_watchdog": "画面太久认不出来",
    "input_refused": "点击连续被拒绝",
    "too_many_give_ups": "连续放弃了几个矿",
}
"""The rules that end a run, in words; the others keep their name."""
SELF_DEFENCE_LOCKED: Final = "自卫反击在代码里锁着，现在打不开，要你同意才能再放行"
SELF_DEFENCE_NOT_HERE: Final = "这里不能打开自卫反击：这张地图没有你的打怪授权，或者认不出地图"
GIVEN_BY: Final = {"web": "网页", "conversation": "对话"}
AUTHORISATION_ENDS: Final = {
    "time_up": "时间到了",
    "other_map": "换了地图",
    "left_game": "掉线、登出或在加载",
    "map_unread": "连续读不出地图名（面板挡住、掉线）",
    "withdrawn": "已撤回",
    "knocked_down": "被打倒的次数到了上限",
}


def authorisation_text(given: AuthorisationStatus) -> str:
    """The user's authorisation to fight in words (Issue #210)."""
    if given.map is None or given.given_by is None:
        return "打怪授权：没有"
    players = "不能打玩家的地图" if given.no_players else "可能有能攻击的玩家，只打认识的怪"
    what = f"{given.map}，{given.minutes} 分钟，{players}，在{GIVEN_BY[given.given_by]}给的"
    if given.end is not None or given.standing == "none":
        why = AUTHORISATION_ENDS.get(given.end or "time_up", given.end)
        return f"打怪授权：没有。上一次（{what}）已失效：{why}"
    left = f"还剩 {math.ceil((given.left_s or 0) / 60)} 分钟"
    pause = "" if given.standing == "allowed" else "，现在读不出地图名，暂停"
    return f"打怪授权：{what}，{left}{pause}"


def agent_text(status: WorkbenchStatus) -> str:
    """One line on the status page about the rule agent (Issue #89)."""
    agent = status.agent
    if not agent.available:
        return f"不能启动：{agent.unavailable_reason}"
    if agent.outcome is None:
        return "还没运行过"
    text = AGENT_OUTCOMES.get(agent.outcome, agent.outcome)
    if agent.reason:
        text += f"（{agent.reason}）"
    elif agent.ended_by and not agent.running:
        rule = agent.ended_by.split(":")[0]
        text += f"：{AGENT_ENDS.get(rule, rule)}"
    if agent.running and agent.mode:
        text += f"，{AGENT_MODES.get(agent.mode, agent.mode)}"
    text += "，只打怪" if agent.fights_only else f"，采完 {agent.nodes_done} 个"
    if agent.self_defence:
        text += f"，自卫已打开，战斗 {agent.fights} 次"
    if agent.elapsed_s is not None:
        long = agent.elapsed_s >= 120
        text += f"，{agent.elapsed_s / 60:.0f} 分钟" if long else f"，{agent.elapsed_s:.0f} 秒"
    if agent.run_minutes is not None:
        text += f"（连续采矿，最长 {agent.run_minutes} 分钟）" if agent.running else ""
        text += "，负重读不出" if agent.weight is None else f"，负重 {agent.weight}%"
    return text


def create_app(
    workbench: Workbench,
    config: WorkbenchConfig,
    *,
    wall: Callable[[], datetime.datetime] = datetime.datetime.now,
) -> LocalOnly:
    """The whole service as one ASGI app. Its lifespan starts and closes the workbench."""
    app = create_routes(workbench, config, wall=wall)
    return LocalOnly(app, config.hosts, config.origins)


def create_routes(
    workbench: Workbench,
    config: WorkbenchConfig,
    *,
    wall: Callable[[], datetime.datetime] = datetime.datetime.now,
) -> FastAPI:
    """The app without the `Host` and `Origin` checks; separate so tests can list its routes.

    `wall` is the wall clock the page shows times on; tests fix it."""
    templates = Jinja2Templates(directory=_HERE / "templates")
    templates.env.filters["duration"] = duration_text
    page_token = secrets.token_urlsafe(32)
    """The synchronizer token of this start; a page from an earlier start has a stale one."""
    live = LiveMonitor(workbench, wall=wall, background=workbench.background)
    systems = SystemsMonitor(workbench, config.decisions_dir, config.fights_dir, wall=wall)
    flags = FlagStore(config.flags_dir, workbench.run_id, workbench.recorder.targets)
    ledger_reader = LedgerReader(config.data_root)
    thumbnails = Thumbnails()
    mcp = build_mcp(workbench)
    # Stateless: a restarted workbench serves clients that connected to the previous one.
    mcp_app = mcp.streamable_http_app(
        streamable_http_path=MCP_PATH,
        json_response=True,
        stateless_http=True,
        host=HOST,
        transport_security=TransportSecuritySettings(
            allowed_hosts=list(config.hosts), allowed_origins=list(config.origins)
        ),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        try:
            workbench.start()
            async with mcp.session_manager.run():
                yield
        finally:
            live.close()
            workbench.close()

    def peek_path() -> str:
        try:
            return path_text(workbench.peek_state().result.path)
        except Exception as error:  # the strip must keep showing the stop
            return f"状态树出错：{type(error).__name__}"

    def status_context(status: WorkbenchStatus) -> dict[str, Any]:
        """What the overview's polled parts show: the problems, the lamps, how things stand, the
        agent, the recording and the folded details."""
        now = [
            state_row(workbench, status),
            zone_now(_zone_row(status.zone), status),
            combat_row(workbench.combat.view(), status, workbench.now_ns()),
        ]
        rows = diagnosis(status, wall(), DEFAULT_MIN_FREE_GB, workbench.run_id)
        decision = last_decision_context()
        faults = agent_faults(status, decision["last_decision_error"])
        problems, quiet = split(status, [*now, *faults], rows)
        return {
            **recording_context(status),
            "lamps": lamps(status),
            "now": now,
            "problems": problems,
            "diagnosis": quiet,
            "agent": agent_text(status),
            "authorisation": authorisation_text(status.authorisation),
            **decision,
        }

    def recording_context(status: WorkbenchStatus) -> dict[str, Any]:
        """What `recording_state.html` and `recording_now.html` show."""
        return {
            "status": status,
            "recording": recording_text(status),
            "recording_mark": recording_mark(status),
        }

    def last_decision_context() -> dict[str, Any]:
        """The agent's last decision of today, for `agent_state.html`."""
        try:
            last = ledger_reader.last_decision(wall().date(), Issuer.AGENT)
        except (ValueError, OSError) as failure:
            return {"last_decision": None, "last_decision_error": str(failure)}
        at = None if last is None else decided_at(last)
        return {"last_decision": last, "last_decision_at": at, "last_decision_error": None}

    def form_context() -> dict[str, Any]:
        """What the recording forms offer: the values of the last recording of this run."""
        last = workbench.recorder.last_params()
        return {
            "targets": workbench.recorder.targets,
            "no_target": NO_TARGET,
            "source": DEFAULT_SOURCE if last is None else last.source,
            "session": "" if last is None else last.session,
            "fps": DEFAULT_FPS if last is None else last.fps,
            "max_fps": MAX_FPS,
            # The form takes whole minutes; other entry points may have asked for less than one.
            "max_minutes": DEFAULT_MAX_MINUTES if last is None else max(1, round(last.max_minutes)),
            "max_max_minutes": MAX_MINUTES,
        }

    def shell(request: Request, status: WorkbenchStatus) -> dict[str, Any]:
        """What `base.html` needs on every page."""
        return {
            "nav": NAV,
            "current": request.url.path,
            "page_token": page_token,
            "strip": strip(status, peek_path()),
        }

    def render(request: Request, template: str) -> HTMLResponse:
        return templates.TemplateResponse(request, template, status_context(workbench.status()))

    def render_strip(request: Request) -> HTMLResponse:
        context = {"strip": strip(workbench.status(), peek_path())}
        return templates.TemplateResponse(request, "strip.html", context)

    # Plain `def`: Win32 calls and locks block, so FastAPI runs these in its thread pool.
    def page(request: Request) -> Response:
        status = workbench.status()
        context = {
            **shell(request, status),
            **status_context(status),
            **form_context(),
            "self_defence_locked": SELF_DEFENCE_LOCKED,
            "authorised_minutes": AUTHORISED_MINUTES,
            "authorised_minutes_max": MAX_AUTHORISED_MINUTES,
            "run_minutes_max": MAX_RUN_MINUTES,
        }
        return templates.TemplateResponse(request, "index.html", context)

    def refused_write(request: Request) -> Response | None:
        """Why a write request is not from our own page, or None when it is."""
        origins = request.headers.getlist("origin")
        if len(origins) != 1 or origins[0].lower() not in config.origins:
            return answer(request, "拒绝：写操作只接受工作台自己页面发来的请求（缺少 Origin）", 403)
        given = request.headers.getlist(TOKEN_HEADER)
        if len(given) != 1 or not secrets.compare_digest(
            given[0].encode("utf-8"), page_token.encode("ascii")
        ):
            return answer(request, "拒绝：页面令牌不对。工作台重启过的话，请刷新页面再试", 403)
        return None

    def answer(request: Request, message: str, status_code: int = 200) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "recording_result.html", {"message": message}, status_code=status_code
        )

    async def start_recording(request: Request) -> Response:
        return await begin_recording(request, current=False)

    async def start_recording_current(request: Request) -> Response:
        return await begin_recording(request, current=True)

    async def begin_recording(request: Request, *, current: bool) -> Response:
        """Start with the form's values; with `current`, the target is what the state tree
        concludes now and the form's is ignored (Issue #81)."""
        if (refusal := refused_write(request)) is not None:
            return refusal
        body = await request.body()
        if len(body) > _MAX_FORM_BYTES:
            return answer(request, "拒绝：表单太大", 413)
        form = dict(parse_qsl(body.decode("utf-8", errors="replace")))
        undecided = ""
        if current:
            try:
                peek = await run_in_threadpool(workbench.peek_state)
            except Exception as error:  # as in `peek_path`: say so, whatever broke in the tree
                return answer(request, f"没有开始：状态树出错：{type(error).__name__}", 409)
            path = peek.result.path
            found = workbench.recorder.targets.of_path(path)
            if found is None:
                return answer(
                    request,
                    f"没有开始：状态树判不出现在是什么画面（{path_text(path)}）。请手选目标，"
                    f"或者选 {NO_TARGET} 并写备注",
                    409,
                )
            form["target"], decided = found
            undecided = "" if decided else "，下一层判不出来"
        try:
            # Form values are text; the model turns "4" into 4.
            params = RecordingParams.model_validate(
                {
                    "target": form.get("target", ""),
                    "session": form.get("session", "").strip(),
                    "note": form.get("note"),
                    "source": form.get("source", "").strip() or DEFAULT_SOURCE,
                    "fps": form.get("fps") or DEFAULT_FPS,
                    "max_minutes": form.get("max_minutes") or DEFAULT_MAX_MINUTES,
                    "min_free_gb": DEFAULT_MIN_FREE_GB,
                }
            )
        except ValidationError as error:
            fields = "、".join(str(e["loc"][0]) for e in error.errors() if e["loc"])
            return answer(request, f"没有开始：这些项不对：{fields}", 422)
        try:
            segment = await run_in_threadpool(workbench.start_recording, params, Via.WEB)
        except RecordingBusyError as error:
            return answer(request, f"没有开始：{error}", 409)
        except RecordingError as error:
            return answer(request, f"没有开始：{error}", 422)
        return answer(request, f"已开始录 {segment.target}{undecided}：{segment.directory}")

    async def stop_recording(request: Request) -> Response:
        if (refusal := refused_write(request)) is not None:
            return refusal
        try:
            segment = await run_in_threadpool(workbench.stop_recording, Via.WEB)
        except RecordingError as error:
            return answer(request, f"没有停止：{error}", 409)
        return answer(
            request,
            f"已停止：{segment.directory}，{segment.frames_written} 帧，丢 "
            f"{segment.frames_dropped} 帧",
        )

    async def start_agent(request: Request) -> Response:
        if (refusal := refused_write(request)) is not None:
            return refusal
        body = await request.body()
        if len(body) > _MAX_FORM_BYTES:
            return answer(request, "拒绝：表单太大", 413)
        form = dict(parse_qsl(body.decode("utf-8", errors="replace")))
        self_defence = form.get("self_defence") == "on"
        run_minutes: int | None = None
        if form.get("keep_going") == "on":
            given = form.get("run_minutes", "")
            if not (given.isascii() and given.isdigit() and 1 <= int(given) <= MAX_RUN_MINUTES):
                return answer(request, f"没有启动：连续采矿要写 1 到 {MAX_RUN_MINUTES} 分钟", 400)
            run_minutes = int(given)
        fights_only = form.get("fights_only") == "on"
        if fights_only and (not self_defence or run_minutes is None):
            return answer(
                request, "没有启动：只打怪要同时勾选“打怪”和“连续采矿”（用它的时长）", 400
            )
        try:
            await run_in_threadpool(workbench.start_agent, self_defence, run_minutes, fights_only)
        except SelfDefenceRefusedError as error:
            why = SELF_DEFENCE_LOCKED if locked() else SELF_DEFENCE_NOT_HERE
            return answer(request, f"没有启动：{why}（{error}）", 409)
        except (AgentUnavailableError, AgentBusyError) as error:
            return answer(request, f"没有启动：{error}", 409)
        if fights_only:
            return answer(request, f"已启动：agent 只找怪打，不采矿，最多 {run_minutes} 分钟")
        mode = "，被怪攻击时会还手" if self_defence else ""
        if run_minutes is not None:
            mode += f"，在这里连续采最多 {run_minutes} 分钟"
        return answer(request, f"已启动：agent 会自己申请租约，开始找矿{mode}")

    async def give_authorisation(request: Request) -> Response:
        if (refusal := refused_write(request)) is not None:
            return refusal
        body = await request.body()
        if len(body) > _MAX_FORM_BYTES:
            return answer(request, "拒绝：表单太大", 413)
        form = dict(parse_qsl(body.decode("utf-8", errors="replace")))
        minutes = form.get("minutes", "")
        if not (
            minutes.isascii() and minutes.isdigit() and 1 <= int(minutes) <= MAX_AUTHORISED_MINUTES
        ):
            return answer(request, f"没有授权：时长要填 1 到 {MAX_AUTHORISED_MINUTES} 分钟", 422)
        name = form.get("map", "").strip()
        here = workbench.status().zone.name
        if here is None:
            return answer(request, "没有授权：现在读不出地图名", 409)
        if name != here:
            return answer(request, f"没有授权：角色现在在 {here}，不在 {name or '（没填）'}", 409)
        try:
            await run_in_threadpool(
                partial(
                    workbench.authorise_fighting,
                    name,
                    int(minutes),
                    "web",
                    no_players=form.get("no_players") == "1",
                )
            )
        except AuthorisationError as error:
            return answer(request, f"没有授权：{error}", 409)
        return answer(request, f"已授权：在 {name} 打怪，{minutes} 分钟")

    def withdraw_authorisation(request: Request) -> Response:
        # Like the stop button: withdrawing is always safe, so no page token is needed.
        ended = workbench.withdraw_authorisation("button on the status page")
        return answer(request, "已撤回打怪授权" if ended else "现在没有打怪授权")

    def stop_agent(request: Request) -> Response:
        # Like the stop button: stopping is always safe, so no page token is needed.
        status = workbench.stop_agent(Actor.USER, "button on the status page")
        return answer(request, f"已停止：{AGENT_OUTCOMES.get(status.outcome or '', '没有在运行')}")

    def fragment(request: Request) -> Response:
        # The problems, the agent, the recording and the folded details go along out of band: they
        # sit around things that no refresh may replace (forms, buttons, what is folded).
        return render(request, "status_fragment.html")

    def recording_fragment(request: Request, shown: str = "") -> Response:
        """The recording's state on the list's page. `shown` is the mark of the state the page
        has; once it is another, the header tells the page to fetch its list again."""
        context = recording_context(workbench.status())
        changed = shown != context["recording_mark"]
        headers = {"hx-trigger": "recording-changed"} if changed else None
        return templates.TemplateResponse(request, "recording_now.html", context, headers=headers)

    def strip_fragment(request: Request) -> Response:
        return render_strip(request)

    def stop(request: Request) -> Response:
        workbench.emergency_stop(Actor.USER, "button on the safety strip")
        if request.headers.get("hx-request") == "true":
            return render_strip(request)
        return RedirectResponse("/", status_code=303)

    def live_page(request: Request) -> Response:
        context = {**shell(request, workbench.status()), **flag_context(), "view": live.view()}
        return templates.TemplateResponse(request, "live.html", context)

    def live_fragment(request: Request, terrain: str = "") -> Response:
        view = live.view(terrain=terrain == "on")
        return templates.TemplateResponse(request, "live_state.html", {"view": view})

    def systems_context(status: WorkbenchStatus) -> dict[str, Any]:
        return {"view": systems.view(status, _zone_row(status.zone).text), "frame_url": frame_url}

    def systems_page(request: Request) -> Response:
        status = workbench.status()
        context = {**shell(request, status), **systems_context(status)}
        return templates.TemplateResponse(request, "systems.html", context)

    def systems_fragment(request: Request) -> Response:
        context = systems_context(workbench.status())
        return templates.TemplateResponse(request, "systems_state.html", context)

    def live_thumb(frame: int | None = None) -> Response:
        thumb = live.thumbnail(frame)
        if thumb is None:
            return Response("no such picture", status_code=404, media_type="text/plain")
        frame_id, jpeg = thumb
        return Response(jpeg, media_type="image/jpeg", headers={"x-frame-id": str(frame_id)})

    def live_terrain(frame: int) -> Response:
        overlay = live.overlay(frame)
        if overlay is None:
            return Response("no such picture", status_code=404, media_type="text/plain")
        return Response(overlay, media_type="image/png")

    def flag_context(
        marked: Look | None = None,
        message: str = "",
        *,
        failed: bool = False,
        expected: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """What `flag_panel.html` shows: a message, the form while a frame is held, the marks."""
        return {
            "marked": None
            if marked is None
            else {
                "frame_id": marked.frame_id,
                "clock": marked.clock,
                "path": path_text(marked.path),
            },
            "expected_select": select(
                "expected",
                [*flags.states, NO_TARGET],
                expected,
                empty="请选择",
                texts={NO_TARGET: f"{NO_TARGET}（状态树里没有的画面）"},
            ),
            "flag_note": note,
            "flag_message": message,
            "flag_failed": failed,
            "flags": flags.recent(FLAGS_SHOWN),
            "hold_minutes": HOLD_S // 60,
            "max_note": MAX_NOTE_CHARS,
            "no_target": NO_TARGET,
        }

    async def flag_form(request: Request) -> tuple[int, dict[str, str]] | Response:
        """The frame id and the fields of a marking request, or why it is refused."""
        if (refusal := refused_write(request)) is not None:
            return refusal
        body = await request.body()
        if len(body) > _MAX_FORM_BYTES:
            return answer(request, "拒绝：表单太大", 413)
        form = dict(parse_qsl(body.decode("utf-8", errors="replace")))
        wanted = form.get("frame", "")
        if not (wanted.isascii() and wanted.isdigit() and len(wanted) <= 12):
            return answer(request, "拒绝：帧编号不对", 422)
        return int(wanted), form

    def flag_panel(request: Request, status_code: int = 200, **shown: Any) -> Response:
        context = flag_context(**shown)
        return templates.TemplateResponse(
            request, "flag_panel.html", context, status_code=status_code
        )

    async def open_flag(request: Request) -> Response:
        """Hold the frame the user pointed at and show the form for it."""
        asked = await flag_form(request)
        if isinstance(asked, Response):
            return asked
        look = live.hold(asked[0])
        if look is None:
            message = (
                f"没有标记：第 {asked[0]} 帧已经不在内存里（只保留最近十几秒），没有改用别的帧"
            )
            return flag_panel(request, 409, message=message, failed=True)
        return flag_panel(request, marked=look)

    async def cancel_flag(request: Request) -> Response:
        asked = await flag_form(request)
        if isinstance(asked, Response):
            return asked
        live.release(asked[0])
        return flag_panel(request)

    async def save_flag(request: Request) -> Response:
        asked = await flag_form(request)
        if isinstance(asked, Response):
            return asked
        frame_id, form = asked
        look = live.held(frame_id)
        if look is None:
            message = (
                f"没有保存：第 {frame_id} 帧已经不在内存里（定住超过 {HOLD_S // 60} 分钟，"
                "或者又标记了更多的帧），没有改存别的帧"
            )
            return flag_panel(request, 409, message=message, failed=True)
        expected, note = form.get("expected", ""), form.get("note", "")

        def save() -> str:
            flag = flags.save(
                look.frame,
                judged=judged_path(look.path),
                tree_version=look.tree_version,
                captured=look.captured,
                flagged=wall(),
                expected=expected,
                note=note,
            )
            return str(flags.directory / flag.file)

        try:
            saved = await run_in_threadpool(save)
        except (FlagError, OSError) as error:
            # The form stays with what was typed, and the frame stays held.
            return flag_panel(
                request,
                422 if isinstance(error, FlagError) else 409,
                marked=look,
                message=f"没有保存：{error}",
                failed=True,
                expected=expected,
                note=note,
            )
        live.release(frame_id)
        return flag_panel(request, message=f"已保存第 {frame_id} 帧：{saved}")

    def filters_of(request: Request) -> tuple[Filters, list[str]]:
        return Filters.parse(dict(request.query_params), wall().date())

    def decisions_context(request: Request) -> dict[str, Any]:
        """What the decisions page and its polled list show (Issue #78)."""
        filters, errors = filters_of(request)
        try:
            ledger = ledger_reader.ledger(filters)
            error = None
        except (ValueError, OSError) as failure:
            ledger, error = None, str(failure)
        return {
            "filters": filters,
            "errors": errors,
            "ledger": ledger,
            "read_error": error,
            "live": filters.includes(wall().date()),
            "kind_select": select(
                "kind", [k.value for k in DecisionKind], filters.kind and filters.kind.value
            ),
            "decider_select": select(
                "decider", [i.value for i in Issuer], filters.decider and filters.decider.value
            ),
            "current_run": workbench.run_id,
            "clip_link": clip_link,
            "path_text": path_text,
        }

    def decisions_page(request: Request) -> Response:
        context = {**shell(request, workbench.status()), **decisions_context(request)}
        return templates.TemplateResponse(request, "decisions.html", context)

    def decisions_rows(request: Request) -> Response:
        return templates.TemplateResponse(request, "decision_rows.html", decisions_context(request))

    def frame_page(request: Request, run_id: str, frame_id: int) -> Response:
        try:
            check_id(run_id)
        except ValueError:
            return Response("not a run id", status_code=404, media_type="text/plain")
        try:
            mentions = ledger_reader.mentions(run_id, frame_id, wall().date())
            error = None
        except (ValueError, OSError) as failure:
            mentions, error = [], str(failure)
        view = frame_view(config.frames_dir, run_id, frame_id, mentions, config.flags_dir)
        context = {
            **shell(request, workbench.status()),
            "view": view,
            "read_error": error,
            "current_run": workbench.run_id,
            "today": wall().date().isoformat(),
        }
        return templates.TemplateResponse(request, "frame.html", context)

    def saved_frame(run_id: str, frame_id: int) -> SavedFrame | None:
        try:
            check_id(run_id)
        except ValueError:
            return None
        for root in (config.frames_dir, config.flags_dir):
            png = frame_path(root, run_id, frame_id)
            if png.is_file():  # most pictures asked for: no need to list the run's directory
                return SavedFrame(frame_id, png, "png")
        return scan_run(config.frames_dir, run_id).find(frame_id)

    def frame_image(run_id: str, frame_id: int) -> Response:
        saved = saved_frame(run_id, frame_id)
        if saved is None:
            return Response("frame not saved", status_code=404, media_type="text/plain")
        media = "image/png" if saved.image_format == "png" else "image/jpeg"
        return FileResponse(saved.path, media_type=media, headers=_SAVED_FOREVER)

    def frame_thumb(run_id: str, frame_id: int) -> Response:
        saved = saved_frame(run_id, frame_id)
        if saved is None:
            return Response("frame not saved", status_code=404, media_type="text/plain")
        try:
            jpeg = thumbnails.get(saved.path)
        except (ValueError, OSError) as failure:
            return Response(str(failure), status_code=500, media_type="text/plain")
        return Response(jpeg, media_type="image/jpeg", headers=_SAVED_FOREVER)

    def recordings_page(request: Request) -> Response:
        filters = RecordingFilters.parse(request.query_params)
        # The status first: a recording that ends after it is still treated as running, so its
        # `recording.json` is left alone while the recorder writes it. The page carries the mark
        # of this same status, so an end while the list is read is noticed by the next poll.
        status = workbench.status()
        active = status.recording.active
        try:
            found, error = list_recordings(config.recordings_dir, active), None
        except OSError as failure:
            found, error = [], str(failure)

        def choices(name: str, chosen: str | None, texts: dict[str, str] | None = None) -> Any:
            values = {getattr(r, name) for r in found} | {chosen}
            return select(name, sorted(v for v in values if v), chosen, texts=texts)

        query = request.url.query
        context = {
            **shell(request, status),
            **recording_context(status),
            **form_context(),
            "here": request.url.path + (f"?{query}" if query else ""),
            "recordings": [r for r in found if filters.accepts(r)],
            "total": len(found),
            "read_error": error,
            "root": config.recordings_dir,
            "source_select": choices("source", filters.source),
            "session_select": choices("session", filters.session),
            "target_select": choices("target", filters.target),
            "stop_select": choices("stop", filters.stop, dict(STOPS)),
        }
        return templates.TemplateResponse(request, "recordings.html", context)

    def recording_of(source: str, segment: str) -> Recording | None:
        active = workbench.recording_status().active
        return find_recording(config.recordings_dir, source, segment, active)

    def recording_page(request: Request, source: str, segment: str) -> Response:
        recording = recording_of(source, segment)
        if recording is None:
            return Response("no such recording", status_code=404, media_type="text/plain")
        wanted = request.query_params.get("page", "")
        number = int(wanted) if wanted.isascii() and wanted.isdigit() and len(wanted) < 10 else 1
        context = {
            **shell(request, workbench.status()),
            "recording": recording,
            "page": thumbnail_page(recording, number),
        }
        return templates.TemplateResponse(request, "recording.html", context)

    def recorded_frame_page(request: Request, source: str, segment: str, index: int) -> Response:
        recording = recording_of(source, segment)
        view = None if recording is None else recorded_frame_view(recording, index)
        if view is None:
            return Response("no such frame", status_code=404, media_type="text/plain")
        context = {**shell(request, workbench.status()), "view": view}
        return templates.TemplateResponse(request, "recorded_frame.html", context)

    def recorded_image(source: str, segment: str, name: str) -> Response:
        path = find_picture(config.recordings_dir, source, segment, name)
        if path is None:
            return Response("no such picture", status_code=404, media_type="text/plain")
        return FileResponse(path, media_type="image/png", headers=_ASK_AGAIN)

    def recorded_thumb(source: str, segment: str, name: str) -> Response:
        path = find_picture(config.recordings_dir, source, segment, name)
        if path is None:
            return Response("no such picture", status_code=404, media_type="text/plain")
        try:
            jpeg = thumbnails.get(path)
        except (ValueError, OSError) as failure:
            return Response(str(failure), status_code=500, media_type="text/plain")
        return Response(jpeg, media_type="image/jpeg", headers=_ASK_AGAIN)

    # No OpenAPI pages: they would load scripts from a CDN.
    app = FastAPI(title="agl workbench", lifespan=lifespan, openapi_url=None)
    app.add_api_route("/", page, methods=["GET"], response_model=None)
    app.add_api_route("/status", fragment, methods=["GET"], response_model=None)
    app.add_api_route("/status/strip", strip_fragment, methods=["GET"], response_model=None)
    app.add_api_route("/emergency-stop", stop, methods=["POST"], response_model=None)
    app.add_api_route("/recording/state", recording_fragment, methods=["GET"], response_model=None)
    app.add_api_route("/recording/start", start_recording, methods=["POST"], response_model=None)
    app.add_api_route(
        "/recording/start-current", start_recording_current, methods=["POST"], response_model=None
    )
    app.add_api_route("/recording/stop", stop_recording, methods=["POST"], response_model=None)
    app.add_api_route("/agent/start", start_agent, methods=["POST"], response_model=None)
    app.add_api_route(
        "/authorisation/give", give_authorisation, methods=["POST"], response_model=None
    )
    app.add_api_route(
        "/authorisation/withdraw", withdraw_authorisation, methods=["POST"], response_model=None
    )
    app.add_api_route("/agent/stop", stop_agent, methods=["POST"], response_model=None)
    app.add_api_route("/live", live_page, methods=["GET"], response_model=None)
    app.add_api_route("/live/state", live_fragment, methods=["GET"], response_model=None)
    app.add_api_route("/systems", systems_page, methods=["GET"], response_model=None)
    app.add_api_route("/systems/state", systems_fragment, methods=["GET"], response_model=None)
    app.add_api_route("/live/thumb.jpg", live_thumb, methods=["GET"], response_model=None)
    app.add_api_route("/live/terrain.png", live_terrain, methods=["GET"], response_model=None)
    app.add_api_route("/live/flag/open", open_flag, methods=["POST"], response_model=None)
    app.add_api_route("/live/flag/cancel", cancel_flag, methods=["POST"], response_model=None)
    app.add_api_route("/live/flag", save_flag, methods=["POST"], response_model=None)
    app.add_api_route("/decisions", decisions_page, methods=["GET"], response_model=None)
    app.add_api_route("/decisions/rows", decisions_rows, methods=["GET"], response_model=None)
    app.add_api_route(
        "/frames/{run_id}/{frame_id}", frame_page, methods=["GET"], response_model=None
    )
    app.add_api_route(
        "/frames/{run_id}/{frame_id}/image", frame_image, methods=["GET"], response_model=None
    )
    app.add_api_route(
        "/frames/{run_id}/{frame_id}/thumb.jpg", frame_thumb, methods=["GET"], response_model=None
    )
    for path, endpoint in (
        ("/recordings", recordings_page),
        ("/recordings/{source}/{segment}", recording_page),
        ("/recordings/{source}/{segment}/{index}", recorded_frame_page),
        ("/recordings/{source}/{segment}/files/{name}", recorded_image),
        ("/recordings/{source}/{segment}/files/{name}/thumb.jpg", recorded_thumb),
    ):
        app.add_api_route(path, endpoint, methods=["GET"], response_model=None)
    add_knowledge_routes(
        app, workbench, config, templates, lambda request: shell(request, workbench.status())
    )
    app.router.routes.append(Route(MCP_PATH, endpoint=BearerToken(mcp_app, config.token)))
    app.router.routes.append(
        Route(CLEAR_STOP_PATH, endpoint=BearerToken(clear_stop_app(workbench), config.token))
    )
    app.mount("/static", StaticFiles(directory=_HERE / "static"), name="static")
    return app


def clear_stop_app(workbench: Workbench) -> ASGIApp:
    """`POST /control/clear-stop` with `{"consent": ..., "reason": ...}` (Issue #101).

    Behind `BearerToken`. Answers JSON: 200 when cleared; 409 when refused (the stop unchanged),
    with the controller's reason; 403 for a browser (any `Origin`); 405, 413 or 422 for a request
    that is not a small JSON `POST` with both texts; 503 when the clearing could not be recorded
    (the stop stays on)."""

    async def endpoint(scope: Scope, receive: Receive, send: Send) -> None:
        request = Request(scope, receive)
        response = await _clear_stop(workbench, request)
        await response(scope, receive, send)

    return endpoint


async def _clear_stop(workbench: Workbench, request: Request) -> Response:
    if request.method != "POST":
        return JSONResponse({"error": "use POST"}, 405, headers={"allow": "POST"})
    if "origin" in request.headers:
        return JSONResponse({"error": "a browser page may not clear the emergency stop"}, 403)
    body = await request.body()
    if len(body) > _MAX_CLEAR_BYTES:
        return JSONResponse({"error": "request too large"}, 413)
    try:
        data: Any = json.loads(body)
        consent = data["consent"]
        reason = data["reason"]
    except ValueError, KeyError, TypeError:
        return JSONResponse({"error": 'send JSON {"consent": "...", "reason": "..."}'}, 422)
    if not isinstance(consent, str) or not isinstance(reason, str):
        return JSONResponse({"error": "consent and reason must be text"}, 422)
    try:
        result = await run_in_threadpool(workbench.clear_emergency_stop, consent, reason)
    except OSError as error:
        return JSONResponse(
            {"error": f"the clearing could not be recorded ({error}); the stop stays on"}, 503
        )
    return JSONResponse(
        {
            "outcome": result.outcome.value,
            "reason": result.reason.value,
            "detail": result.detail,
            "cause": None if result.cause is None else str(result.cause),
            "emergency_stopped": workbench.input_status().emergency_stopped,
        },
        200 if result.ok else 409,
    )
