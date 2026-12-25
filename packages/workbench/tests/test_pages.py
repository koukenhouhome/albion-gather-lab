"""Every page: one base template, the navigation and the safety strip; the overview's diagnosis
(Issue #77)."""

import datetime
import re
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agl_workbench import service, web
from agl_workbench.overview import Row
from agl_workbench.recorder import DEFAULT_MIN_FREE_GB
from agl_workbench.service import STORAGE_MEASURE_S
from agl_workbench.testing import RUN_ID, WorkbenchRig, call_mcp, ready_to_act
from agl_workbench.web import NAV, diagnosis

PAGES = [item.path for item in NAV]
STATIC = Path(web.__file__).parent / "static"
NOON = datetime.datetime(2026, 12, 23, 12, 0, 0)


def rows(rig: WorkbenchRig) -> dict[str, Row]:
    status = rig.workbench.status()
    return {row.name: row for row in diagnosis(status, NOON, DEFAULT_MIN_FREE_GB)}


# --- criteria 1 and 2: one template, the navigation and the strip on every page -----------------


@pytest.mark.parametrize("path", PAGES)
def test_every_page_has_one_head_the_navigation_and_the_strip(
    client: TestClient, path: str
) -> None:
    html = client.get(path).text
    assert html.count("<head>") == 1
    assert html.count("<header") == 1
    for item in NAV:
        assert f'href="{item.path}"' in html
    current = re.findall(r'href="([^"]+)"\s+aria-current="page"', html)
    assert current == [path]
    assert 'hx-get="/status/strip"' in html
    assert 'hx-post="/emergency-stop" hx-target="#strip"' in html
    assert html.count("紧急停止") == 1
    assert '"X-AGL-CSRF": "' in html  # every page can make the writes of later issues
    assert 'id="offline"' in html


def test_the_stop_button_works_from_the_live_page(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    rig.monitor.press_hotkey()
    page = client.get("/live").text
    assert "strip-items stopped" not in page
    answer = client.post("/emergency-stop", headers={"hx-request": "true"})
    assert answer.status_code == 200
    assert "<html" not in answer.text
    assert "strip-items stopped" in answer.text
    assert "已急停（网页“紧急停止”），按 Pause 解除" in answer.text
    assert rig.workbench.status().input.emergency_stopped


def test_the_strip_is_red_while_stopped_or_blind_to_the_key(
    rig: WorkbenchRig, client: TestClient
) -> None:
    assert "strip-items stopped" in client.get("/status/strip").text  # starts stopped
    rig.monitor.press_hotkey()
    assert "strip-items stopped" not in client.get("/status/strip").text
    rig.monitor.alive_flag = False
    strip = client.get("/status/strip").text
    assert "strip-items stopped" in strip
    assert "Pause 键无效" in strip


def test_the_strip_shows_lease_capture_path_and_recording(
    rig: WorkbenchRig, client: TestClient
) -> None:
    ready_to_act(rig)
    strip = client.get("/status/strip").text
    assert "claude，还剩 30 秒" in strip
    assert "visible &gt; " in strip  # the state path, as the live page reads it
    assert "没有在录" in strip


def test_the_strip_keeps_no_snapshot(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    for _ in range(3):
        client.get("/status/strip")
    assert rig.workbench.get_state().snapshot.snapshot_id == f"{RUN_ID}/0"


def test_a_stale_area_dims_and_shows_the_banner() -> None:
    script = (STATIC / "workbench.js").read_text("utf-8")
    assert "closest('.poll')" in script
    # A failed request outside the polled areas (the stop button) shows the banner as well.
    assert "if (failed) {\n      offline.hidden = false;" in script
    css = (STATIC / "workbench.css").read_text("utf-8")
    assert ".strip:has(.stale)" in css
    assert ".strip:has(.stopped)" in css


@pytest.mark.parametrize("path", PAGES)
def test_every_polled_area_has_its_own_id(client: TestClient, path: str) -> None:
    html = client.get(path).text
    areas = re.findall(r'<div\s+id="([^"]+)"\s+class="poll"', html)
    assert "strip" in areas
    assert len(areas) == len(set(areas))
    # Creatures (#155) change seldom, so only the strip is polled there.
    assert len(areas) >= (1 if path == "/knowledge/monsters" else 2)


# --- criterion 4: two columns on wide screens ---------------------------------------------------


def test_the_overview_has_two_columns_on_wide_screens(client: TestClient) -> None:
    html = client.get("/").text
    assert '<main class="overview">' in html
    left, *right = re.findall(r'<section class="column([^"]*)"', html)
    assert left == " situation"  # it spans the rows of the other two, on the right
    assert right == ["", " recording"]
    css = (STATIC / "workbench.css").read_text("utf-8")
    assert "@media (min-width: 1100px)" in css


# --- criterion 5: the diagnosis, on the page and in get_status ----------------------------------


def test_human_input_is_shown_with_the_lease_it_took(rig: WorkbenchRig, client: TestClient) -> None:
    assert rows(rig)["上次收回租约"].text == "这次运行还没有"
    ready_to_act(rig)
    frame = rig.eyes.latest()
    assert frame is not None
    rig.monitor.human()
    rig.clock.advance(5)

    shown = rows(rig)
    assert shown["人类输入"].text == "5 秒前"
    assert shown["上次收回租约"].text == (
        "claude 的租约：你动了键盘或鼠标（human_input），11:59:55（5 秒前），"
        f"帧 #{frame.meta.frame_id}"
    )
    result = call_mcp(client, "tools/call", {"name": "get_status", "arguments": {}})
    end = result["structuredContent"]["input"]["last_lease_end"]
    assert end == {
        "holder": "claude",
        "outcome": "paused",
        "reason": "human_input",
        "actor": "user",
        "detail": "",
        "ago_s": 5.0,
        "frame_id": frame.meta.frame_id,
    }


def test_the_page_shows_the_diagnosis(rig: WorkbenchRig, client: TestClient) -> None:
    html = client.get("/status").text
    for name in ("人类输入", "上次收回租约", "画面存档", "剩余磁盘", "审计日志"):
        assert f"<dt>{name}</dt>" in html


def test_an_audit_log_that_cannot_be_written_is_shown(
    rig: WorkbenchRig, client: TestClient
) -> None:
    assert (rows(rig)["审计日志"].text, rows(rig)["审计日志"].alert) == ("能写", False)
    rig.audit.fail = True
    row = rows(rig)["审计日志"]
    assert row.alert
    assert "No space left" in row.text
    assert 'class="alert-text"' in client.get("/status").text
    result = call_mcp(client, "tools/call", {"name": "get_status", "arguments": {}})
    assert "No space left" in result["structuredContent"]["input"]["audit_problem"]


def test_storage_is_measured_once_a_minute(rig: WorkbenchRig, client: TestClient) -> None:
    run = rig.config.frames_dir / "20261201-000000-abcd"
    run.mkdir(parents=True)
    (run / "f1.png").write_bytes(b"x" * 1000)
    rig.free_bytes = 30 * 10**9
    storage = rig.workbench.status().storage
    assert (storage.frames_bytes, storage.disk_free_bytes) == (1000, 30 * 10**9)
    assert storage.frames_dir == str(rig.config.frames_dir)
    assert storage.frames_measured_ago_s == 0.0

    (run / "f2.png").write_bytes(b"x" * 500)
    assert rig.workbench.status().storage.frames_bytes == 1000
    rig.clock.advance(STORAGE_MEASURE_S)
    assert rig.workbench.status().storage.frames_bytes == 1500

    assert not rows(rig)["剩余磁盘"].alert
    rig.free_bytes = 10 * 10**9  # below what a recording needs to start
    low = rows(rig)["剩余磁盘"]
    assert (low.text, low.alert) == ("10.0 GB", True)
    result = call_mcp(client, "tools/call", {"name": "get_status", "arguments": {}})
    assert result["structuredContent"]["storage"]["disk_free_bytes"] == 10 * 10**9


def test_storage_without_a_frames_root_yet(rig: WorkbenchRig) -> None:
    storage = rig.workbench.status().storage
    assert not rig.config.frames_dir.exists()
    assert (storage.frames_bytes, storage.disk_free_bytes) == (0, rig.free_bytes)


def test_a_slow_measurement_never_holds_up_the_status(
    rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of #77: the strip polls the status every second; walking a big frames root must
    not make it wait (htmx gives up after 3 s and the page would read as disconnected)."""
    release = threading.Event()

    def slow(root: Path) -> int:
        release.wait(5)
        return 42

    monkeypatch.setattr(service, "tree_size", slow)
    monkeypatch.setattr(rig.workbench, "_background", True)
    started = time.monotonic()
    first = rig.workbench.status().storage
    second = rig.workbench.status().storage  # does not start a second walk either
    assert time.monotonic() - started < 1
    assert (first.frames_measured_ago_s, first.frames_bytes) == (None, None)
    assert second.frames_bytes is None
    assert rows(rig)["画面存档"].text.startswith("正在测量")
    release.set()
    measuring = rig.workbench._measuring  # pyright: ignore[reportPrivateUsage]
    assert measuring is not None
    measuring.join(5)
    assert rig.workbench.status().storage.frames_bytes == 42


# --- a key that cannot be released (Issue #165) --------------------------------------------------


def hold_w_and_fail_to_release(rig: WorkbenchRig, client: TestClient) -> None:
    lease = ready_to_act(rig)
    call_mcp(
        client,
        "tools/call",
        {
            "name": "act",
            "arguments": {
                "action": {"action_type": "key_down", "key": "w"},
                "snapshot_id": lease,
                "decision": "walk",
                "reason": "test",
            },
        },
    )
    rig.input.fail = True
    rig.workbench.release_input()


def test_a_stuck_key_is_red_and_named_until_it_is_released(
    rig: WorkbenchRig, client: TestClient
) -> None:
    assert rows(rig)["按住的键"] == Row("按住的键", "没有松不开的")
    hold_w_and_fail_to_release(rig, client)

    row = rows(rig)["按住的键"]
    assert row.alert
    assert row.text.startswith("W 还按着，松不开。松开的原因：交还或收回租约，")
    assert "自己按一下 W" in row.fix
    strip = client.get("/status/strip").text
    assert "strip-items stopped" in strip
    assert "请自己按一下 W。没有急停" in strip
    assert "请自己按一下 W" in client.get("/status").text
    assert "有键松不开" in client.get("/systems").text
    result = call_mcp(client, "tools/call", {"name": "get_status", "arguments": {}})
    pending = result["structuredContent"]["input"]["pending_release"]
    assert (pending["keys"], pending["reason"]) == (["w"], "requested")
    refused = call_mcp(client, "tools/call", {"name": "acquire_input", "arguments": {}})
    assert refused["isError"]
    assert "release_pending" in refused["content"][0]["text"]
    assert "pressing it once themselves" in refused["content"][0]["text"]

    rig.clock.advance(10)
    strip = client.get("/status/strip").text
    assert "请自己按一下 W。已急停（有键一直松不开），按 Pause 解除" in strip

    rig.input.fail = False
    rig.clock.advance(0.3)
    assert rows(rig)["按住的键"].text == "没有松不开的"
    assert rig.workbench.status().input.pending_release is None
