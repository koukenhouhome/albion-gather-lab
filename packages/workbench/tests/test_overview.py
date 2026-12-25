"""The overview (Issue #154): what needs the user is on top, what is fine is folded away, and no
refresh folds a part again or takes away what was typed."""

import datetime
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agl_agent.ocr.testing import FakeTextRecognizer
from agl_contracts import FrameRef, Gauge, HudReading, Situation, Timestamp
from agl_io.testing import HWND
from agl_io.window import Rect
from agl_workbench import web
from agl_workbench.detector import NO_DETECT_GROUP
from agl_workbench.overview import START_WITH_ALL, Row, agent_faults, combat_row, split, state_row
from agl_workbench.recorder import DEFAULT_MIN_FREE_GB, RecordingParams, Via
from agl_workbench.status import (
    NO_BACKUP_ROOT,
    ArchiveStatus,
    ConsentClearStatus,
    DatabaseStatus,
    PendingReleaseStatus,
    WorkbenchStatus,
)
from agl_workbench.testing import BASE_URL, WorkbenchRig, ready_to_act
from agl_workbench.web import create_app, diagnosis

NOON = datetime.datetime(2026, 12, 25, 12, 0, 0)
NONE = "没有需要处理的问题"


def fine_status(rig: WorkbenchRig) -> WorkbenchStatus:
    """The game at the right size and every part of the workbench as it should be."""
    if rig.monitor.listener is None:
        rig.workbench.start()
    rig.see_game()
    rig.monitor.press_hotkey()
    status = rig.workbench.status()
    return status.model_copy(
        update={
            "zone": status.zone.model_copy(update={"ocr_problem": None}),
            "database": DatabaseStatus(
                state="ready",
                path="agl.db",
                schema_version=2,
                problem=None,
                waiting=0,
                dropped=0,
                failed=0,
                last_backup="agl-daily.db",
                backup_problem=None,
            ),
            "archive": ArchiveStatus(
                confirmed=1,
                candidates=0,
                encounters=0,
                names_problem=None,
                pictures_full=False,
                dropped=0,
                problem=None,
            ),
        }
    )


def change(status: WorkbenchStatus, part: str, **changes: Any) -> WorkbenchStatus:
    return status.model_copy(update={part: getattr(status, part).model_copy(update=changes)})


def sorted_rows(status: WorkbenchStatus, *now: Row) -> tuple[list[Row], list[Row]]:
    zone = web._zone_row(status.zone)  # pyright: ignore[reportPrivateUsage]
    return split(status, [zone, *now], diagnosis(status, NOON, DEFAULT_MIN_FREE_GB))


CONSENT = ConsentClearStatus(cause="system/startup", consent="可以", reason="test", ago_s=5)
STUCK = PendingReleaseStatus(keys=("w",), reason="requested", error="blocked", for_s=1, tries=4)
OCR_MISSING = "OcrGroupMissingError: onnxruntime is not installed; run through `uv run --group ocr`"

FAULTS: dict[str, tuple[str, str, dict[str, Any], str]] = {
    "stuck key": ("按住的键", "input", {"pending_release": STUCK}, "自己按一下 W"),
    "consent": ("急停解除", "input", {"last_consent_clear": CONSENT}, "紧急停止"),
    "frames unreadable": ("画面存档", "storage", {"frames_bytes": None}, "磁盘有没有接好"),
    "frames over limit": ("画面存档", "storage", {"frames_bytes": 21 * 10**9}, "KEEP"),
    "disk unreadable": ("剩余磁盘", "storage", {"disk_free_bytes": None}, "磁盘有没有接好"),
    "disk low": ("剩余磁盘", "storage", {"disk_free_bytes": 10**10}, "腾出空间"),
    "audit": ("审计日志", "input", {"audit_problem": "No space left"}, "修好后重启工作台"),
    "database": ("数据库", "database", {"state": "unavailable", "problem": "locked"}, "重启工作台"),
    "rows lost": ("数据库", "database", {"failed": 2, "problem": "disk full"}, "磁盘有没有满"),
    "no backup place": (
        "数据库",
        "database",
        {"backup_problem": NO_BACKUP_ROOT},
        "AGL_BACKUP_ROOT",
    ),
    "backup failed": ("数据库", "database", {"backup_problem": "no such drive"}, "备份盘"),
    "pictures full": ("怪物档案", "archive", {"pictures_full": True}, "调高上限"),
    "looks lost": ("怪物档案", "archive", {"dropped": 3}, "占用大的程序"),
    "archive error": ("怪物档案", "archive", {"problem": "ValueError: x"}, "发给 Claude"),
    "names": ("文字识别", "archive", {"names_problem": OCR_MISSING}, START_WITH_ALL),
    "zone names": ("文字识别", "zone", {"ocr_problem": OCR_MISSING}, START_WITH_ALL),
    "text model": ("文字识别", "archive", {"names_problem": "OcrModelError: x"}, "重启工作台"),
    "zone": ("当前地图", "zone", {"problem": "ValueError: x"}, "重启工作台"),
    "detector": (
        "检测模型",
        "agent",
        {"available": False, "unavailable_reason": "cannot read the manifest"},
        "重启工作台",
    ),
    "guard": ("守卫", "input", {"guard_looked_ago_s": 5.0}, "重启工作台"),
    "guard never": ("守卫", "service", {"uptime_s": 1.5}, "重启工作台"),
    "monitor": ("按键监视", "input", {"monitor_alive": False}, "重启工作台"),
    "no frames": ("截屏", "capture", {"fps": 0.0}, "重启工作台"),
    "capture": (
        "截屏",
        "capture",
        {"running": False, "fps": None, "last_error": "E_FAIL"},
        "重启工作台",
    ),
}


# --- criterion 2: every fault is on top, with what to do ----------------------------------------


def test_nothing_is_on_top_while_all_is_well(rig: WorkbenchRig) -> None:
    problems, folded = sorted_rows(fine_status(rig))
    assert problems == []
    assert [row.name for row in folded] == [
        "按住的键",
        "人类输入",
        "守卫",
        "上次收回租约",
        "急停解除",
        "画面存档",
        "剩余磁盘",
        "审计日志",
        "数据库",
        "怪物档案",
        "文字识别",
        "检测模型",
    ]


@pytest.mark.parametrize("fault", FAULTS)
def test_every_fault_is_on_top_and_says_what_to_do(rig: WorkbenchRig, fault: str) -> None:
    name, part, changes, fix = FAULTS[fault]
    problems, folded = sorted_rows(change(fine_status(rig), part, **changes))
    assert [(row.name, row.alert) for row in problems] == [(name, True)]
    assert fix in problems[0].fix
    assert name not in [row.name for row in folded]


def test_two_faults_of_one_part_name_both_remedies(rig: WorkbenchRig) -> None:
    status = change(fine_status(rig), "database", failed=1, backup_problem=NO_BACKUP_ROOT)
    problems, _ = sorted_rows(status)
    assert "磁盘有没有满" in problems[0].fix
    assert "AGL_BACKUP_ROOT" in problems[0].fix


def test_a_broken_tree_and_broken_readings_are_faults(
    rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    status = fine_status(rig)

    def fail() -> None:
        raise ValueError("bad tree")

    monkeypatch.setattr(rig.workbench, "peek_state", fail)
    state = state_row(rig.workbench, status)
    combat = combat_row(rig.workbench.combat.view(), status, rig.clock.now_ns())
    assert not combat.alert
    problems, _ = sorted_rows(status, state, combat)
    assert [row.name for row in problems] == ["当前状态"]
    assert "bad tree" in problems[0].text
    assert problems[0].fix


def test_only_readings_that_stay_away_are_a_fault(rig: WorkbenchRig) -> None:
    status = fine_status(rig)
    now = rig.clock.now_ns()
    reading = HudReading(
        ts=Timestamp(monotonic_ns=now, session_ns=0),
        frame=FrameRef(frame_id=0),
        detector="test",
        version="1",
        situation=Situation.NO_TARGET,
        hp=Gauge(current=10, maximum=10, text="10/10", confidence=1.0),
        mp=Gauge(current=10, maximum=10, text="10/10", confidence=1.0),
    )
    view = replace(rig.workbench.combat.view(), reading=reading)
    assert combat_row(view, status, now).text == "没有目标，HP 10/10"
    hitch = combat_row(view, status, now + 2 * 10**9)
    assert ("读数停了" in hitch.text, hitch.alert) == (True, False)
    dead = combat_row(view, status, now + 6 * 10**9)
    assert dead.alert
    assert dead.fix


def test_the_page_shows_a_fault_above_the_folds(rig: WorkbenchRig, client: TestClient) -> None:
    rig.audit.fail = True
    for path in ("/", "/status"):
        html = client.get(path).text
        top = problems_of(html)
        assert "审计日志：写不了" in top
        assert "怎么处理：磁盘满就腾出空间" in top
        assert "<dt>审计日志</dt>" not in html  # not a second time among the folded rows


# --- criterion 9: the size of the game's picture, and the optional parts -------------------------


def problems_of(html: str) -> str:
    start = html.index('<section id="problems"')
    return html[start : html.index("</section>", start)]


def test_a_picture_of_another_size_comes_first(rig: WorkbenchRig, client: TestClient) -> None:
    rig.audit.fail = True
    rig.see_game()
    assert "画面大小" not in problems_of(client.get("/status").text)
    rig.windows.windows[HWND].client = Rect(0, 0, 3840, 2160)
    html = client.get("/status").text
    top = problems_of(html)
    # None of the three readings blames anything else.
    assert html.count("读不了：窗口是 3840x2160，只校准过 1920x1080") == 3
    first = re.search(r"<li>(.*?)</li>", top, re.S)
    assert first is not None
    assert "画面是 3840x2160，只认得 1920x1080：状态、读数和守卫都看不到东西" in first.group(1)
    assert "在游戏设置里把分辨率改成 1920x1080" in first.group(1)
    assert "alert-text" in first.group(1)

    rig.windows.windows[HWND].minimized = True
    assert "画面大小" not in problems_of(client.get("/status").text)
    rig.close_game()
    assert "画面大小" not in problems_of(client.get("/status").text)


def test_a_workbench_without_the_detector_hints_how_to_start_it(rig: WorkbenchRig) -> None:
    status = change(fine_status(rig), "agent", available=False, unavailable_reason=NO_DETECT_GROUP)
    problems, folded = sorted_rows(change(status, "storage", disk_free_bytes=None))
    # The usual start is without it, so it is no fault: not red, and after what is.
    assert [(row.name, row.alert, row.hint) for row in problems] == [
        ("剩余磁盘", True, False),
        ("检测模型", False, True),
    ]
    assert "agent 不能启动" in problems[1].text
    assert START_WITH_ALL in problems[1].fix
    assert "检测模型" not in [row.name for row in folded]


def test_the_page_says_so_in_one_line_when_nothing_is_wrong(tmp_path: Path) -> None:
    rig = WorkbenchRig(tmp_path, recognizer=FakeTextRecognizer)
    with TestClient(create_app(rig.workbench, rig.config), base_url=BASE_URL) as client:
        rig.see_game()
        top = problems_of(client.get("/").text)
    assert NONE in top
    assert "<li>" not in top
    assert "<h2" not in top


# --- criteria 1, 3, 5 and 7: what is where, and what a refresh replaces --------------------------


def test_the_folds_and_the_note_are_outside_what_is_refreshed(client: TestClient) -> None:
    html = client.get("/").text
    fragment = client.get("/status").text
    folds = re.findall(r"<details([^>]*)>\s*<summary>([^<]+)</summary>", html)
    assert [name for _, name in folds] == ["诊断", "游戏和服务"]
    assert not any("open" in attributes for attributes, _ in folds)
    # Native details: the browser gives them the keyboard and tells screen readers their state.
    for name in ("<details", "<summary", "<form", "<button", "<input"):
        assert name not in fragment, name
    swapped = set(re.findall(r'id="([^"]+)"[^>]*hx-swap-oob="true"', fragment))
    assert swapped == {"problems", "agent-state", "recording-state", "diagnosis", "service"}
    for part in swapped:
        assert html.count(f'id="{part}"') == 1, part
    assert 'name="note"' in html


def test_nothing_of_the_old_overview_is_lost(rig: WorkbenchRig, client: TestClient) -> None:
    ready_to_act(rig)
    html = client.get("/").text
    for name in (
        *("游戏", "窗口", "截屏", "输入租约", "急停"),
        *("人类输入", "上次收回租约", "急停解除", "画面存档", "剩余磁盘", "审计日志"),
        *("数据库", "怪物档案", "当前地图", "当前状态", "战斗读数"),
        *("游戏画面", "显示缩放", "最新一帧", "代码版本", "已运行"),
    ):
        assert re.search(rf">\s*{name}\s*<|>{name}：", html), name
    assert "急停随时可以按键盘上的 Pause 键解除" in html
    assert "经你同意由 Claude 解除" in html  # Issue #101
    recordings = client.get("/recordings").text
    for name in ("target", "note", "session", "source", "fps", "max_minutes"):
        assert re.search(rf'<(input|select)[^>]*name="{name}"', recordings), name


def test_the_overview_says_how_things_stand(rig: WorkbenchRig, client: TestClient) -> None:
    assert "没有画面：没有游戏窗口" in client.get("/status").text
    rig.clock.advance(2)  # the page may show a look of the tree up to 1.5 s old
    rig.see_game()
    html = client.get("/status").text
    assert re.search(r"<dt>当前状态</dt>\s*<dd[^>]*>visible &gt; ", html)


# --- the agent's last decision -------------------------------------------------------------------


def test_a_decision_log_that_cannot_be_read_does_not_break_the_overview(
    rig: WorkbenchRig, client: TestClient
) -> None:
    assert "最近一条决策：今天还没有" in client.get("/status").text
    log = rig.config.decisions_dir / f"decisions-{datetime.date.today():%Y%m%d}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("not a record\n", "utf-8")
    html = client.get("/status").text
    assert "读不了决策记录" in html
    assert "决策记录：读不了" in problems_of(html)  # not only in the agent's part


def test_evidence_the_agent_could_not_save_is_a_problem(rig: WorkbenchRig) -> None:
    status = change(fine_status(rig), "agent", evidence_problem="disk full")
    (row,) = agent_faults(status, None)
    problems, _ = sorted_rows(status, row)
    assert problems == [row]
    assert "disk full" in row.text
    assert row.fix


# --- criterion 4: the form on the recordings page ------------------------------------------------


def poll(client: TestClient, shown: str) -> tuple[str, str | None]:
    answer = client.get("/recording/state", params={"shown": shown})
    mark = re.search(r'name="shown" value="([^"]*)"', answer.text)
    assert mark is not None
    return mark.group(1), answer.headers.get("hx-trigger")


def test_the_list_is_fetched_again_when_a_recording_begins_or_ends(
    rig: WorkbenchRig, client: TestClient
) -> None:
    rig.see_game()
    assert poll(client, "") == ("", None)
    params = RecordingParams(target="login", session="s1", source="i154")
    rig.workbench.start_recording(params, Via.WEB)
    running, trigger = poll(client, "")
    assert (running, trigger) == ("i154/s1-01 running", "recording-changed")
    assert poll(client, running) == (running, None)
    assert f'name="shown" value="{running}"' in client.get("/recordings").text
    rig.workbench.stop_recording(Via.WEB)
    ended, trigger = poll(client, running)
    assert (ended, trigger) == ("i154/s1-01", "recording-changed")
    assert poll(client, ended) == (ended, None)


def test_the_list_keeps_its_filters_when_it_is_fetched_again(client: TestClient) -> None:
    html = client.get("/recordings", params={"source": "i88", "stop": "running"}).text
    assert 'hx-get="/recordings?source=i88&amp;stop=running"' in html
    assert 'hx-trigger="recording-changed from:body"' in html
