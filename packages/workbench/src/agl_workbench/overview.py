"""What the overview says first (Issue #154): what needs the user, then how things stand.

A monitoring page is quiet while all is well: rows without a fault are folded away, and every row
marked `alert` or `hint` stands at the top of the page with what to do about it. `split` is the one
place that decides between the two, so a fault cannot be folded away and seen nowhere.

Everything here reads what already runs. The state tree is only asked when nobody has asked for
`PEEK_AGE_S`; the safety strip on every page asks once a second.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from agl_agent.ocr import OcrGroupMissingError
from agl_agent.state import CALIBRATED_SIZE
from agl_workbench.combat import CombatView
from agl_workbench.detector import NO_DETECT_GROUP
from agl_workbench.live import SITUATIONS, STALE_READING_S, gauge_text, path_text
from agl_workbench.service import Workbench
from agl_workbench.status import CaptureStatus, InputStatus, WorkbenchStatus
from agl_workbench.systems import PEEK_AGE_S, no_picture

START_WITH_ALL: Final = "uv run --group detect --group ocr python -m agl_workbench"
"""Both groups: advice for one of them must not cost the user the other."""

READINGS_DEAD_S: Final = 5.0
"""Frames come but nothing has been read off them for this long: a fault. Less is a hitch, e.g.
while a zone loads or right after the window was restored."""


@dataclass(frozen=True, slots=True)
class Row:
    """One line of the overview."""

    name: str
    text: str
    alert: bool = False
    """A fault: shown in red among the problems, never folded away."""
    hint: bool = False
    """Something is missing by choice: shown among the problems too, but not in red."""
    fix: str = ""
    """What the user can do about it; every alert and hint has one."""
    href: str | None = None
    """Where the row links to, e.g. the frame page of its frame (Issue #78)."""

    @property
    def problem(self) -> bool:
        return self.alert or self.hint


def split(
    status: WorkbenchStatus, now: Sequence[Row], diagnosis: Sequence[Row]
) -> tuple[list[Row], list[Row]]:
    """(what needs the user, the rest of the diagnosis). The rows of `now` are on the page in any
    case, so only their faults matter here."""
    found: Iterable[Row | None] = (
        size_row(status),
        monitor_row(status.input),
        capture_row(status),
        *now,
        *diagnosis,
    )
    problems = [row for row in found if row is not None and row.problem]
    problems.sort(key=lambda row: not row.alert)  # stable: hints go last
    return problems, [row for row in diagnosis if not row.problem]


# --- faults that are not rows of the diagnosis --------------------------------------------------


def size_row(status: WorkbenchStatus) -> Row | None:
    """The game's picture has a size nothing was calibrated on: everything looks normal, but the
    tree tells no state, so the guard sees no fight either and would let the lease go on."""
    game = status.game
    area = game.client_area
    if not game.window_found or game.minimized or area is None:
        return None
    if (area.width, area.height) == CALIBRATED_SIZE:
        return None
    wanted = "x".join(map(str, CALIBRATED_SIZE))
    return Row(
        "画面大小",
        f"画面是 {area.width}x{area.height}，只认得 {wanted}：状态、读数和守卫都看不到东西，"
        "被怪攻击时守卫也不会收回租约",
        alert=True,
        fix=f"在游戏设置里把分辨率改成 {wanted}",
    )


def monitor_row(control: InputStatus) -> Row | None:
    if control.monitor_alive:
        return None
    return Row(
        "按键监视",
        "没有运行，按 Pause 键不会急停",
        alert=True,
        fix="重启工作台。之前不要启动 agent",
    )


def capture_failed(capture: CaptureStatus, *, minimized: bool) -> bool:
    """Capture should deliver frames and does not."""
    if capture.running and minimized:
        return False
    if capture.fps is not None:
        return capture.fps <= 0
    return not capture.running and capture.last_error is not None


def capture_row(status: WorkbenchStatus) -> Row | None:
    capture = status.capture
    if not capture_failed(capture, minimized=status.game.minimized):
        return None
    why = "" if capture.last_error is None else f"：{capture.last_error}"
    what = "启动失败" if capture.fps is None else "没有新画面"
    return Row(
        "截屏",
        f"{what}{why}",
        alert=True,
        fix="点一下游戏窗口，看它是不是卡住了。还不行就重启工作台",
    )


# --- optional parts -----------------------------------------------------------------------------


def text_row(status: WorkbenchStatus) -> Row:
    """Whether names of creatures and zones can be read (the `ocr` dependency group)."""
    archive = status.archive
    why = None if archive is None else archive.names_problem
    why = why or status.zone.ocr_problem
    if why is None:
        return Row("文字识别", "没有发现问题")
    lost = "没见过的怪和地图不会自动确认"
    if OcrGroupMissingError.__name__ in why:
        return Row("文字识别", f"没有装文字识别，{lost}", alert=True, fix=_restart_with_all())
    return Row(
        "文字识别", f"用不了，{lost}：{why}", alert=True, fix="按写出的原因处理，再重启工作台"
    )


def detector_row(status: WorkbenchStatus) -> Row:
    """Whether the rule agent has its node detector (the `detect` dependency group). Running
    without the group is the usual way to start, so that is a hint and not a fault."""
    agent = status.agent
    if agent.available:
        return Row("检测模型", "已装，启动 agent 时再核对权重")
    if agent.unavailable_reason == NO_DETECT_GROUP:
        return Row("检测模型", "没有装检测模型，agent 不能启动", hint=True, fix=_restart_with_all())
    return Row(
        "检测模型",
        f"用不了，agent 不能启动：{agent.unavailable_reason}",
        alert=True,
        fix="按写出的原因处理，再重启工作台",
    )


def _restart_with_all() -> str:
    return f"需要时关掉工作台，用这条命令启动：{START_WITH_ALL}"


def agent_faults(status: WorkbenchStatus, decisions_problem: str | None) -> list[Row]:
    """What the agent's part of the page shows in red, as problems: the page must not say that
    nothing is wrong above it."""
    rows: list[Row] = []
    if status.agent.evidence_problem is not None:
        rows.append(
            Row(
                "agent 的证据",
                f"没存下：{status.agent.evidence_problem}",
                alert=True,
                fix="看数据目录能不能写、磁盘有没有满。决策记录还在，只是缺画面",
            )
        )
    if decisions_problem is not None:
        rows.append(
            Row(
                "决策记录",
                f"读不了：{decisions_problem}",
                alert=True,
                fix="看写出的那个文件和那一行，写坏的行删掉就能读",
            )
        )
    return rows


# --- how things stand ---------------------------------------------------------------------------


def state_row(workbench: Workbench, status: WorkbenchStatus) -> Row:
    """What the state tree concludes, and why it cannot when there is nothing to look at."""
    peek = workbench.last_peek
    if peek is None or workbench.now_ns() - peek.at_ns > PEEK_AGE_S * 1e9:
        try:
            peek = workbench.peek_state()
        except Exception as error:  # the rest of the page is still worth seeing
            return Row(
                "当前状态",
                f"状态树出错：{type(error).__name__}: {error}",
                alert=True,
                fix="重启工作台。还出错就把这一行发给 Claude",
            )
    blocked = no_picture(status)
    if blocked is not None:
        return Row("当前状态", f"{blocked.text}：{blocked.detail}")
    return Row("当前状态", path_text(peek.result.path))


def zone_now(row: Row, status: WorkbenchStatus) -> Row:
    """The zone's row, unless there is no picture to read it off: the reader only knows that it
    found no line under the minimap, not that the picture has the wrong size."""
    blocked = no_picture(status)
    if blocked is None or row.alert:
        return row
    return Row(row.name, f"{blocked.text}：{blocked.detail}")


def combat_row(view: CombatView, status: WorkbenchStatus, now_ns: int) -> Row:
    """The fast look at the health bars in one line; `/live` has all of it."""
    name = "战斗读数"
    if view.problem is not None:
        return Row(
            name,
            f"读取出错：{view.problem}",
            alert=True,
            fix="反复出现时重启工作台，并把这一行发给 Claude",
        )
    blocked = no_picture(status)
    if blocked is not None:
        return Row(name, f"{blocked.text}：{blocked.detail}")
    reading = view.reading
    if reading is None:
        return Row(name, "还没有读到画面")
    age_s = (now_ns - reading.ts.monotonic_ns) / 1e9
    if age_s > STALE_READING_S:
        return Row(
            name,
            f"读数停了，最后一次在 {age_s:.0f} 秒前",
            alert=age_s > READINGS_DEAD_S,
            fix="重启工作台",
        )
    if reading.situation is None:
        return Row(name, "左上角没有玩家名牌")
    text = SITUATIONS[reading.situation]
    if reading.hp is not None:
        text += f"，HP {gauge_text(reading.hp)}"
    if reading.target is not None:
        text += f"，目标 HP {gauge_text(reading.target.hp)}"
    return Row(name, text)
