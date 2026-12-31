"""The HTTP service: who gets in, what the page shows, what the tools return."""

import base64
import hashlib
import json
import re
import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agl_contracts import Actor, Issuer
from agl_io.testing import HWND
from agl_workbench import web
from agl_workbench.__main__ import bind, main
from agl_workbench.config import (
    RECORDINGS_ROOT_ENV,
    TOKEN_ENV,
    ConfigError,
    WorkbenchConfig,
    config_from_env,
)
from agl_workbench.testing import BASE_URL, TOKEN, WorkbenchRig, call_mcp
from agl_workbench.web import lamps

REPO = Path(__file__).resolve().parents[3]
STATIC = Path(web.__file__).parent / "static"


# --- who gets in (criterion 1) ------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/", "/status", "/mcp", "/static/workbench.css"])
def test_a_foreign_host_is_refused_everywhere(client: TestClient, path: str) -> None:
    for host in ("evil.example", "evil.example:18765", "127.0.0.1", "127.0.0.1:80"):
        assert client.get(path, headers={"host": host}).status_code == 421


@pytest.mark.parametrize("origin", ["http://evil.example", "null", "http://127.0.0.1:3000", ""])
def test_a_foreign_origin_is_refused_everywhere(
    rig: WorkbenchRig, client: TestClient, origin: str
) -> None:
    rig.monitor.press_hotkey()
    headers = {"origin": origin, "authorization": f"Bearer {TOKEN}"}
    assert client.get("/", headers=headers).status_code == 403
    assert client.post("/mcp", json={}, headers=headers).status_code == 403
    assert client.post("/emergency-stop", headers=headers).status_code == 403
    assert not rig.workbench.status().input.emergency_stopped


def test_our_own_addresses_are_accepted(client: TestClient) -> None:
    assert client.get("/", headers={"origin": BASE_URL}).status_code == 200
    local = {"host": "localhost:18765", "origin": "http://localhost:18765"}
    assert client.get("/", headers=local).status_code == 200


@pytest.mark.parametrize("value", [None, "", TOKEN, "Bearer ", "Bearer wrong", f"bearer {TOKEN}x"])
def test_mcp_needs_the_token(client: TestClient, value: str | None) -> None:
    headers = {} if value is None else {"authorization": value}
    response = client.post("/mcp", json={}, headers=headers)
    assert response.status_code == 401
    assert TOKEN not in response.text


def test_the_page_needs_no_token_and_loads_nothing_from_outside(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "default-src 'none'" in response.headers["content-security-policy"]
    assert "http://" not in response.text
    assert "https://" not in response.text


def test_the_server_listens_on_loopback_only_and_alone() -> None:
    with bind(0) as listener:
        address, port = listener.getsockname()
        assert address == "127.0.0.1"
        with pytest.raises(ConfigError, match="already running"):
            bind(port)
        with socket.socket() as other:
            other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with pytest.raises(OSError, match=r"10013|10048"):
                other.bind(("127.0.0.1", port))


def test_the_token_is_required_and_never_printed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AGL_DATA_ROOT", "unused")
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    assert main([]) == 1
    assert TOKEN_ENV in capsys.readouterr().err
    for bad in ("short", "x" * 40 + " ", "é" * 40):
        monkeypatch.setenv(TOKEN_ENV, bad)
        with pytest.raises(ConfigError) as error:
            config_from_env()
        assert bad not in str(error.value)
    assert TOKEN not in repr(WorkbenchConfig(token=TOKEN, data_root=Path()))


def test_recordings_can_go_to_another_disk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setenv("AGL_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.delenv(RECORDINGS_ROOT_ENV, raising=False)
    assert config_from_env().recordings_dir == tmp_path / "data" / "recordings"
    monkeypatch.setenv(RECORDINGS_ROOT_ENV, str(tmp_path / "fast"))
    config = config_from_env()
    assert config.recordings_dir == tmp_path / "fast"
    assert config.decisions_dir == tmp_path / "data" / "decisions"
    monkeypatch.setenv(RECORDINGS_ROOT_ENV, "fast")
    with pytest.raises(ConfigError, match="absolute"):
        config_from_env()


def test_there_is_no_option_for_a_second_workbench(capsys: pytest.CaptureFixture[str]) -> None:
    """Two workbenches would have two stops, and one Pause press would clear one of them."""
    with pytest.raises(SystemExit):
        main(["--port", "18766"])
    assert "unrecognized arguments" in capsys.readouterr().err


# --- the page (criterion 4) ---------------------------------------------------------------------


def texts(rig: WorkbenchRig) -> dict[str, tuple[str, str]]:
    return {lamp.name: (lamp.level, lamp.text) for lamp in lamps(rig.workbench.status())}


def test_the_lamps_follow_the_game(rig: WorkbenchRig, client: TestClient) -> None:
    assert texts(rig)["游戏"] == ("off", "没有运行")
    assert texts(rig)["截屏"] == ("off", "没有在截屏")
    rig.see_game()
    assert texts(rig)["截屏"] == ("on", "刚开始截屏")
    rig.clock.advance(0.5)
    rig.push(30)
    rig.eyes.tick()
    assert texts(rig)["游戏"] == ("on", "正在运行")
    assert texts(rig)["窗口"] == ("on", "在前台")
    assert texts(rig)["截屏"] == ("on", "62.0 FPS")
    for _ in range(5):
        rig.clock.advance(0.5)
        rig.eyes.tick()
    assert texts(rig)["截屏"] == ("alert", "0.0 FPS")
    rig.windows.foreground = None
    assert texts(rig)["窗口"] == ("off", "不在前台")
    rig.windows.windows[HWND].minimized = True
    assert texts(rig)["窗口"] == ("off", "已最小化")
    assert texts(rig)["截屏"] == ("off", "窗口已最小化，没有新画面")
    rig.windows.windows = {}
    assert texts(rig)["游戏"] == ("off", "已启动，还没有窗口")


def test_the_lamps_follow_the_input_layer(rig: WorkbenchRig, client: TestClient) -> None:
    assert texts(rig)["急停"][0] == "alert"
    assert texts(rig)["输入租约"] == ("off", "没有人持有")
    rig.monitor.press_hotkey()
    rig.controller.poll()
    rig.clock.advance(5)
    rig.controller.acquire_lease(Issuer.CLAUDE)
    assert texts(rig)["急停"][0] == "on"
    assert texts(rig)["输入租约"] == ("on", "claude 持有，还剩 30 秒")
    rig.monitor.alive_flag = False
    assert texts(rig)["急停"][0] == "alert"
    assert "Pause 键无效" in texts(rig)["急停"][1]


def test_the_page_shows_the_lamps_and_offers_no_way_to_clear(
    rig: WorkbenchRig, client: TestClient
) -> None:
    page = client.get("/").text
    for name, (_, text) in texts(rig).items():
        assert name in page
        assert text in page
    # The stop button, the two quick recording buttons (Issue #154) and the agent's two
    # (Issue #89); none of them clears the stop.
    assert page.count("<button") == 7
    assert page.count("<form") == 3
    assert "紧急停止" in page
    posts = set(re.findall(r'(?:hx-post|action)="([^"]+)"', page))
    assert posts == {
        "/emergency-stop",
        "/recording/start-current",
        "/recording/stop",
        "/agent/start",
        "/agent/stop",
        "/authorisation/give",
        "/authorisation/withdraw",
    }


def test_the_stop_button_answers_htmx_and_plain_forms(
    rig: WorkbenchRig, client: TestClient
) -> None:
    fragment = client.post("/emergency-stop", headers={"hx-request": "true"})
    assert fragment.status_code == 200
    assert "<html" not in fragment.text
    assert "已急停" in fragment.text
    plain = client.post("/emergency-stop", follow_redirects=False)
    assert (plain.status_code, plain.headers["location"]) == (303, "/")


def test_details_are_escaped(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    rig.sources[0]._record_error(ValueError("<script>x</script>"))  # pyright: ignore[reportPrivateUsage]
    assert "&lt;script&gt;x" in client.get("/status").text


# --- the tools (criterion 2) --------------------------------------------------------------------


def test_get_status_returns_every_group(rig: WorkbenchRig, client: TestClient) -> None:
    rig.see_game()
    rig.clock.advance(0.25)
    result = call_mcp(client, "tools/call", {"name": "get_status", "arguments": {}})
    status = result["structuredContent"]
    assert set(status) == {
        "game",
        "capture",
        "input",
        "agent",
        "recording",
        "storage",
        "database",
        "archive",
        "zone",
        "authorisation",
        "service",
    }
    assert status["recording"] == {"active": None, "last": None}
    assert status["game"]["client_area"]["origin"] == {"x": -1920, "y": 696, "space": "screen_px"}
    assert status["game"]["scale"] == 1.0
    assert status["capture"]["latest_frame_id"] == 0
    assert status["capture"]["latest_frame_age_ms"] == 250
    assert status["input"]["emergency_stopped"] is True
    assert status["service"]["commit"] == "abc1234"


def test_screenshot_returns_the_picture_and_its_details(
    rig: WorkbenchRig, client: TestClient
) -> None:
    rig.see_game()
    region = {"x": 10, "y": 20, "width": 30, "height": 40}
    result = call_mcp(client, "tools/call", {"name": "screenshot", "arguments": {"region": region}})
    image, details = result["content"]
    assert (image["type"], image["mimeType"]) == ("image", "image/png")
    assert base64.b64decode(image["data"]).startswith(b"\x89PNG")
    assert json.loads(details["text"])["region"] == region


def test_a_refused_screenshot_tells_claude_why(rig: WorkbenchRig, client: TestClient) -> None:
    result = call_mcp(client, "tools/call", {"name": "screenshot", "arguments": {}})
    assert result["isError"] is True
    assert "not running" in result["content"][0]["text"]


def test_a_long_stop_reason_is_cut(rig: WorkbenchRig, client: TestClient) -> None:
    rig.monitor.press_hotkey()
    rig.workbench.emergency_stop(Actor.CLAUDE, "x" * 5000)
    assert len(rig.audit.records[-1].detail) == 200


# --- project configuration (criteria 3 and 5) ---------------------------------------------------


def test_the_project_registers_the_workbench_without_a_secret() -> None:
    server = json.loads((REPO / ".mcp.json").read_text("utf-8"))["mcpServers"]["workbench"]
    # Issue #101: a stdio proxy Claude Code starts with every session, so the tools connect
    # even when the workbench starts later; it forwards to the workbench with the token.
    assert server == {
        "type": "stdio",
        "command": "uv",
        "args": ["run", "--quiet", "python", "-m", "agl_workbench.mcp_proxy"],
        "env": {TOKEN_ENV: f"${{{TOKEN_ENV}}}"},
    }


def test_each_workbench_tool_is_allowed_by_name() -> None:
    """ADR 0004 decision 6: the input tools too, one by one (Issue #27, criterion 5)."""
    settings = json.loads((REPO / ".claude/settings.json").read_text("utf-8"))
    allowed = {rule for rule in settings["permissions"]["allow"] if "workbench" in rule}
    assert allowed == {
        "mcp__workbench__get_status",
        "mcp__workbench__get_state",
        "mcp__workbench__record_decision",
        "mcp__workbench__screenshot",
        "mcp__workbench__emergency_stop",
        "mcp__workbench__acquire_input",
        "mcp__workbench__release_input",
        "mcp__workbench__act",
        "mcp__workbench__act_sequence",
    }


def test_the_browser_pane_knows_the_status_page() -> None:
    launch = json.loads((REPO / ".claude/launch.json").read_text("utf-8"))
    start, attach = launch["configurations"]
    assert start["port"] == 18765
    assert start["autoPort"] is False
    assert start["url"] == attach["url"] == BASE_URL
    assert "runtimeExecutable" not in attach


def test_the_bundled_htmx_is_the_published_file() -> None:
    digest = hashlib.sha256((STATIC / "htmx-2.0.11.min.js").read_bytes()).hexdigest()
    assert digest == "d6fdc75f204e6bdefa99b69bf1e6d4ac69b8a364f77929f45c13476b4000f717"
    assert "Zero-Clause BSD" in (STATIC / "htmx-2.0.11.LICENSE.txt").read_text("utf-8")
