"""The page of detections and rules (Issue #153)."""

import datetime
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agl_agent.nodes import RawDetection
from agl_agent.policy import GatherParams
from agl_agent.state.chat import CHANNEL_RECT, HINT_RECT, reference
from agl_agent.state.combat.testing import draw_hud
from agl_io.input import InputController, SafetyConfig
from agl_io.testing import CLIENT, GEOMETRY
from agl_workbench import __main__, self_defence, systems, web
from agl_workbench.catalog import RULES, CatalogError
from agl_workbench.knowledge import TABS
from agl_workbench.service import SNAPSHOTS_KEPT
from agl_workbench.systems import ItemView, SystemsMonitor, SystemsView, ago_text
from agl_workbench.testing import RUN_ID, WorkbenchRig, call_mcp, ready_to_act
from agl_workbench.triggers import RuleHistory

NOON = datetime.datetime(2026, 12, 25, 12, 0, 0)


def view(rig: WorkbenchRig) -> SystemsView:
    monitor = SystemsMonitor(
        rig.workbench, rig.config.decisions_dir, rig.config.fights_dir, wall=lambda: NOON
    )
    return monitor.view(rig.workbench.status(), "zone")


def items(shown: SystemsView) -> dict[str, ItemView]:
    return {item.key: item for system in shown.systems for item in system.items}


def decision(rule: str, frame_id: int | None, *, after_s: float, decider: str = "agent") -> str:
    """A decision of the run that started at 11:00 on 2026-12-25."""
    return json.dumps(
        {
            "record_type": "decision",
            "decider": decider,
            "reason": f"{rule}: because",
            "ts": {"monotonic_ns": 0, "session_ns": int(after_s * 1e9)},
            "snapshot": {
                "run_id": "20261225-110000-abcd",
                "frame": None if frame_id is None else {"frame_id": frame_id},
            },
        }
    )


def write(path: Path, *lines: str, end: str = "\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as file:
        file.write("\n".join(lines) + end)


# --- criteria 1 and 2 ---------------------------------------------------------------------------


def test_the_page_has_its_three_parts(rig: WorkbenchRig, client: TestClient) -> None:
    html = client.get("/systems").text
    assert 'hx-get="/systems/state" hx-trigger="every 1s"' in html
    for text in (
        "A 状态检测",
        "B 资源检测",
        "C 读数和文字",
        "安全限制",
        f"采矿：{len(RULES['gather'])} 条",
        f"反击：{len(RULES['fight'])} 条",
        f"采矿途中自卫：{len(RULES['defence'])} 条",
    ):
        assert text in html
    assert 'src="/static/systems.js"' in html
    assert client.get("/static/systems.js").status_code == 200


def test_every_item_says_how_reliable_it_is_and_links_the_evidence(rig: WorkbenchRig) -> None:
    shown = items(view(rig))
    for item in shown.values():
        assert item.tags
        proofs = [item.proof] if item.proof is not None else [s.proof for s in item.states]
        assert proofs
        for proof in proofs:
            assert proof is not None
            assert all(link.url.endswith(link.text) for link in proof.evidence)
    assert [t.text for t in shown["other_nodes"].tags] == ["不支持"]
    assert [t.text for t in shown["tin_after"].tags] == ["弱 8/14"]
    assert [t.text for t in shown["tin_available"].tags] == ["独立测试达标 57/60"]
    assert [t.text for t in shown["combat"].tags] == ["待实测 #142"]
    # Decision 1: measured with an older tree. And the untested state does not hide behind it.
    assert [t.text for t in shown["game"].tags] == ["独立测试达标（旧版本） 4/5", "待实测 1/5"]


def test_what_is_recognised_links_to_the_knowledge_base(
    rig: WorkbenchRig, client: TestClient
) -> None:
    linked = {k: i.knowledge for k, i in items(view(rig)).items() if i.knowledge is not None}
    assert {key: link.text for key, link in linked.items()} == {
        "monster_name": "怪物",
        "zone": "地图",
    }
    html = client.get("/systems/state").text
    for link in linked.values():
        assert link.url in {tab.path for tab in TABS}
        assert f'<a href="{link.url}">知识库：{link.text}</a>' in html
        assert client.get(link.url).status_code == 200


# --- criterion 4: the settings of this run -------------------------------------------------------


def test_the_settings_are_those_of_the_run(tmp_path: Path) -> None:
    rig = WorkbenchRig(tmp_path)
    rules = {r.name: r for f in view(rig).families for g in f.groups for r in g.rules}
    assert [s.value for s in rules["too_many_give_ups"].settings] == ["3 个"]
    assert [s.value for s in rules["fight_too_long"].settings] == ["120 秒"]
    changed = replace(GatherParams(), max_give_ups=5, min_node_confidence=0.75)
    rig.workbench._agent_params = changed  # pyright: ignore[reportPrivateUsage]
    shown = view(rig)
    rules = {r.name: r for f in shown.families for g in f.groups for r in g.rules}
    assert [s.value for s in rules["too_many_give_ups"].settings] == ["5 个"]
    assert items(shown)["tin_available"].settings[0].value == "0.75"


# --- criteria 5 and 6: now, or why not -----------------------------------------------------------


def test_without_a_game_everything_says_so(rig: WorkbenchRig, client: TestClient) -> None:
    shown = items(view(rig))
    assert shown["window"].now.text == "没有窗口"
    for key in ("client", "game", "combat", "figures", "hits", "monster_name", "zone"):
        assert (shown[key].now.text, shown[key].now.detail) == ("没有画面", "没有游戏窗口")
    assert client.get("/systems/state").status_code == 200


def test_a_window_of_another_size_is_named(rig: WorkbenchRig) -> None:
    rig.see_game()
    hwnd, window = next(iter(rig.windows.windows.items()))
    small = replace(CLIENT, right=CLIENT.left + 1280, bottom=CLIENT.top + 720)
    rig.windows.windows = {hwnd: replace(window, client=small)}
    shown = items(view(rig))
    assert shown["game"].now.text == "读不了"
    assert shown["figures"].now.detail == "窗口是 1280x720，只校准过 1920x1080"


def test_an_old_picture_is_not_now(rig: WorkbenchRig) -> None:
    rig.see_game()
    rig.push(pixels=draw_hud())
    rig.workbench.combat.look_once()
    assert items(view(rig))["figures"].now.text.startswith("HP ")
    rig.clock.advance(10)
    old = view(rig)
    assert old.systems[0].summary == "没有新画面：最后一帧在 10 秒前"
    shown = items(old)
    assert shown["figures"].now.text == "没有新画面"
    assert shown["game"].now.detail == "最后一帧在 10 秒前"


def test_the_layers_say_what_the_tree_said(rig: WorkbenchRig) -> None:
    rig.see_game()
    rig.push(pixels=draw_hud())
    shown = items(view(rig))
    assert (shown["window"].now.text, shown["client"].now.text) == ("可见", "游戏内")
    assert [s.key for s in shown["client"].states if s.held] == ["in_game"]
    rig.push()  # a gradient: no screen the tree knows
    rig.clock.advance(2)
    rig.push()
    shown = items(view(rig))
    assert shown["client"].now.text == "判不出来"
    assert shown["game"].now.detail == "上一层是“判不出来”"


def test_nodes_are_shown_only_while_the_agent_runs(rig: WorkbenchRig) -> None:
    rig.detector.detections = [
        RawDetection(0, 0.9, 950, 760, 970, 780),
        RawDetection(0, 0.3, 100, 100, 120, 120),  # below what the rules pick
        RawDetection(1, 0.8, 300, 300, 320, 320),
    ]
    ready_to_act(rig)
    rig.workbench.release_input()
    idle = items(view(rig))
    for key in ("tin_available", "tin_after", "node_done"):
        assert idle[key].now.text == "没有在检测"
        assert "只在 agent 运行时检测" in idle[key].now.detail
    watch = rig.workbench.node_watch
    detector = watch.wrap(lambda: rig.detector)()
    status = rig.workbench.status()
    running = status.model_copy(
        update={"agent": status.agent.model_copy(update={"running": True, "mode": "gather"})}
    )
    monitor = SystemsMonitor(rig.workbench, rig.config.decisions_dir, rig.config.fights_dir)
    assert items(monitor.view(running, ""))["tin_available"].now.text == "还没有结果"
    frame = rig.eyes.latest()
    assert frame is not None
    assert len(detector.detect(frame.pixels[..., :3])) == 3  # passed on unchanged
    both = monitor.view(running, "")
    assert both.systems[1].summary == "锡矿 1 个，最近的 300 像素"
    shown = items(both)
    assert (shown["tin_available"].now.text, shown["tin_available"].now.detail) == (
        "1 个",
        "最近的 300 像素",
    )
    assert shown["tin_after"].now.text == "1 个"
    assert shown["node_done"].now.text == "正在采，还没采完"
    # The agent has ended: the count is gone although the watch still holds it.
    assert items(view(rig))["tin_available"].now.text == "没有在检测"
    again = watch.wrap(lambda: rig.detector)
    assert watch.last() is not None  # the host may still refuse the new run
    again()
    assert watch.last() is None


def test_the_agent_gets_the_watched_detector(rig: WorkbenchRig) -> None:
    rig.detector.detections = [RawDetection(0, 0.9, 950, 760, 970, 780)]
    ready_to_act(rig)
    rig.workbench.release_input()
    rig.workbench.start_agent()
    for _ in range(500):
        if rig.workbench.node_watch.last() is not None:
            break
        time.sleep(0.01)
    rig.workbench.close()
    seen = rig.workbench.node_watch.last()
    assert seen is not None
    assert seen.nodes[0].label == "ore_t3_tin_available"


# --- criterion 7: when a rule last had its say ----------------------------------------------------


def test_the_last_trigger_links_to_its_frame(rig: WorkbenchRig, client: TestClient) -> None:
    log = rig.config.decisions_dir / "decisions-20261225.jsonl"
    write(log, decision("engaged", 5, after_s=60), decision("engaged", 9, after_s=3590))
    write(log, decision("occluded", 11, after_s=60, decider="claude"))
    rules = {r.name: r for f in view(rig).families for g in f.groups for r in g.rules}
    fired = rules["engaged"].fired
    assert fired.text == "10 秒前"
    assert fired.trigger is not None
    assert fired.trigger.frame_id == 9
    assert rules["occluded"].fired.text == "还没有触发过"  # Claude's reasons are no rules
    html = client.get("/systems/state").text
    assert 'href="/frames/20261225-110000-abcd/9"' in html
    assert client.get("/frames/20261225-110000-abcd/9").status_code == 200


def test_only_new_lines_are_read(tmp_path: Path) -> None:
    old = tmp_path / "decisions" / "decisions-20261219.jsonl"
    log = tmp_path / "decisions" / "decisions-20261225.jsonl"
    write(old, decision("occluded", 1, after_s=1))
    write(log, decision("engaged", 5, after_s=1), "not json")
    history = RuleHistory(tmp_path / "decisions", tmp_path / "fights")
    last, problem = history.update()
    assert {key: t.frame_id for key, t in last.items()} == {
        ("gather", "occluded"): 1,
        ("gather", "engaged"): 5,
    }
    assert problem is not None
    assert "1 行" in problem
    write(log, decision("engaged", 6, after_s=2), end="")  # still being written
    assert history.update()[0]["gather", "engaged"].frame_id == 5
    write(log, "", decision("step_aside", None, after_s=3))
    last, problem = history.update()
    assert last["gather", "engaged"].frame_id == 6
    assert last["gather", "step_aside"].frame_id is None
    assert problem is not None
    assert "1 行" in problem  # not counted twice: the old lines were not read again


def test_a_fight_rule_is_found_in_the_shadow_records(tmp_path: Path) -> None:
    at = datetime.datetime(2026, 12, 25, 11, 30).astimezone()
    record: dict[str, Any] = {
        "record_type": "fight_decision",
        "run_id": RUN_ID,
        "rule": "fight_too_long",
        "captured_at": at.isoformat(),
        "reading": {"frame": {"frame_id": 42}},
    }
    act = {**record, "record_type": "fight_act"}
    write(tmp_path / "f" / "fights-20261225.jsonl", json.dumps(record), json.dumps(act))
    last, problem = RuleHistory(tmp_path / "d", tmp_path / "f").update()
    assert problem is None
    assert last["fight", "fight_too_long"].at == datetime.datetime(2026, 12, 25, 11, 30)
    assert last["fight", "fight_too_long"].frame_id == 42


def test_a_rule_of_self_defence_is_found_in_the_decision_log(tmp_path: Path) -> None:
    log = tmp_path / "d" / "decisions-20261225.jsonl"
    write(log, decision("fight_blocked", 7, after_s=1), decision("occluded", 8, after_s=2))
    last, problem = RuleHistory(tmp_path / "d", tmp_path / "f").update()
    assert problem is None
    assert {key: t.frame_id for key, t in last.items()} == {
        ("defence", "fight_blocked"): 7,
        ("gather", "occluded"): 8,
    }


@pytest.mark.parametrize(
    ("ago", "text"),
    [
        (datetime.timedelta(seconds=3), "3 秒前"),
        (datetime.timedelta(minutes=2, seconds=50), "2 分钟前"),
        (datetime.timedelta(hours=3), "今天 09:00"),
        (datetime.timedelta(days=1), "12-24 12:00"),
        (datetime.timedelta(days=400), "2025-11-20"),
    ],
)
def test_the_time_since(ago: datetime.timedelta, text: str) -> None:
    assert ago_text(NOON - ago, NOON) == text


def test_the_chat_line_is_shown_as_the_rules_see_it(rig: WorkbenchRig, client: TestClient) -> None:
    def now() -> str:
        return client.get("/systems/state").text

    rig.see_game()
    pixels = np.zeros((GEOMETRY.height, GEOMETRY.width, 4), np.uint8)
    rig.push(pixels=pixels)
    assert "当作可能开着，不按键" in now()
    for rect, name, text in (
        (CHANNEL_RECT, "chat_channel.png", "开着，或留着没发的字"),
        (HINT_RECT, "chat_hint.png", "关着"),
    ):
        area = np.s_[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width, :3]
        pixels[area] = reference(name)[..., None]
        rig.push(pixels=pixels)
        assert text in now()


# --- criteria 8 and 9 ---------------------------------------------------------------------------


def test_a_lock_on_self_defence_shows(
    client: TestClient, rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(self_defence, "RELEASED", False)
    assert "采矿途中自卫：27 条，锁着，现在打不开" in client.get("/systems/state").text
    limits = {limit.key: limit for limit in view(rig).limits}
    assert "在代码里锁着，要求打开也会被拒绝" in limits["self_defence"].now.detail


def test_the_fight_rules_are_marked_as_shadow_mode(rig: WorkbenchRig, client: TestClient) -> None:
    html = client.get("/systems/state").text
    assert "反击：14 条，影子模式，只记录，不按键" in html
    limits = {limit.key: limit for limit in view(rig).limits}
    assert limits["self_defence"].now.text == "关闭，影子模式"
    assert "每次启动 agent 时单独打开" in limits["self_defence"].now.detail
    assert "采矿途中自卫：27 条，打开自卫的 agent 运行时使用" in html
    assert limits["fight_guard"].now.text == "用不到"
    assert [s.value for s in limits["fight_guard"].settings] == [
        "125 秒",
        "2 秒",
        "2 秒",
        "0.5 秒前",
        "0.3 秒",
    ]
    assert "没有启用数据库，认不出目标" in limits["self_defence"].now.detail
    assert "没有你的打怪授权" in limits["self_defence"].now.detail


def test_the_limits_follow_the_input_layer(rig: WorkbenchRig) -> None:
    ready_to_act(rig)
    limits = {limit.key: limit.now for limit in view(rig).limits}
    assert limits["guard"].text == "没有在工作"  # its thread has not looked for 3 s
    rig.workbench.guard_round()
    limits = {limit.key: limit.now for limit in view(rig).limits}
    assert limits["stop"].text == "没有急停"
    assert limits["lease"].text.startswith("claude，还剩 ")
    assert limits["guard"].text == "正在看"
    rig.workbench.release_input()
    rig.monitor.human()
    limits = {limit.key: limit.now for limit in view(rig).limits}
    assert (limits["human"].text, limits["lease"].text) == ("你刚动过", "没有人持有")


def test_the_page_only_reads(rig: WorkbenchRig, client: TestClient) -> None:
    html = client.get("/systems").text
    assert "<button" not in client.get("/systems/state").text
    assert html.count("hx-post=") == 1  # the stop button on the strip
    snapshot_id = ready_to_act(rig)
    for _ in range(SNAPSHOTS_KEPT + 2):
        rig.clock.advance(0.1)
        rig.push()
        client.get("/systems/state")
    click = {"action_type": "mouse_click", "at": {"x": 960, "y": 540}}
    arguments = {
        "action": click,
        "snapshot_id": snapshot_id,
        "decision": "click",
        "reason": "The page must not have pushed the snapshot out.",
        "observe_after_ms": 0,
    }
    result = call_mcp(client, "tools/call", {"name": "act", "arguments": arguments})
    assert not result.get("isError"), result
    assert len(rig.decisions.records) == 1


def test_a_look_the_strip_took_is_used_again(rig: WorkbenchRig) -> None:
    rig.see_game()
    peek = rig.workbench.peek_state()
    rig.push()
    rig.clock.advance(1)
    view(rig)
    assert rig.workbench.last_peek is peek
    rig.clock.advance(1)
    view(rig)
    assert rig.workbench.last_peek is not peek


def test_a_failing_tree_shows_and_the_rest_stays(
    rig: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail() -> None:
        raise RuntimeError("no reference picture")

    monkeypatch.setattr(rig.workbench, "peek_state", fail)
    answer = client.get("/systems/state")
    assert answer.status_code == 200
    assert "状态树出错：RuntimeError: no reference picture" in answer.text
    assert "安全限制" in answer.text


def test_the_page_shows_the_controllers_own_limits(
    rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: list[SafetyConfig] = []

    def controller(*_: object, config: SafetyConfig, **__: object) -> InputController:
        given.append(config)
        return rig.controller

    monkeypatch.setattr(__main__, "open_input_controller", controller)
    workbench = __main__.open_workbench(rig.config)
    assert workbench.settings.input is given[0]


def test_a_broken_catalog_shows_on_the_page_only(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> None:
        raise CatalogError("gather rule x has no text")

    monkeypatch.setattr(systems, "load_catalog", broken)
    assert "gather rule x has no text" in client.get("/systems").text
    assert client.get("/").status_code == 200
    assert web.NAV[2].path == "/systems"
