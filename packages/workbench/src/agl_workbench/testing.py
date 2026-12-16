"""Fakes for tests: a whole workbench without a window, capture, hooks or input (ADR 0004)."""

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from agl_contracts import SessionClock
from agl_io.input import InputController, MemoryAudit
from agl_io.testing import (
    CLIENT,
    GAME_PID,
    GEOMETRY,
    HWND,
    FakeClock,
    FakeFrameSource,
    FakeInput,
    FakeMonitor,
    FakeSystem,
    FakeWindow,
    gradient,
)
from agl_io.window import ALBION_EXE
from agl_workbench.config import WorkbenchConfig
from agl_workbench.eyes import Eyes
from agl_workbench.service import Workbench

TOKEN = "test-token-" + "0" * 32
BASE_URL = "http://127.0.0.1:18765"


class FakeWindowSource(FakeFrameSource):
    """A fake capture that Windows can end on its own, like `WgcFrameSource`."""

    closed = False


class WorkbenchRig:
    """Everything a test may want to poke, plus the workbench itself."""

    def __init__(self, directory: Path) -> None:
        self.clock = FakeClock()
        self.monitor = FakeMonitor()
        self.input = FakeInput(monitor=self.monitor, clock=self.clock)
        self.windows = FakeSystem()
        self.audit = MemoryAudit()
        self.sources: list[FakeWindowSource] = []
        self.eyes = Eyes(self.windows, open_source=self._open, now=self._seconds)
        self.controller = InputController(
            system=self.input,
            windows=self.windows,
            frames=self.eyes,
            monitor=self.monitor,
            audit=self.audit,
            clock=self.clock,
        )
        self.config = WorkbenchConfig(token=TOKEN, data_root=directory)
        self.workbench = Workbench(
            self.eyes,
            self.controller,
            self.config.screenshot_dir,
            commit="abc1234",
            now_ns=self.clock.now_ns,
            background=False,
        )

    def _seconds(self) -> float:
        return self.clock.now_ns() / 1e9

    def _open(self, hwnd: int) -> FakeWindowSource:
        source = FakeWindowSource(SessionClock(self.clock.now_ns))
        self.sources.append(source)
        return source

    def open_game(self, hwnd: int = HWND) -> None:
        self.windows.processes = {GAME_PID: ALBION_EXE}
        self.windows.windows = {hwnd: FakeWindow(pid=GAME_PID, client=CLIENT, dpi=96)}
        self.windows.foreground = hwnd

    def close_game(self) -> None:
        self.windows.processes = {}
        self.windows.windows = {}
        self.windows.foreground = None

    def push(self, count: int = 1) -> None:
        """Deliver frames to the current capture."""
        for _ in range(count):
            self.sources[-1].push(gradient(GEOMETRY.height, GEOMETRY.width), GEOMETRY)

    def see_game(self) -> None:
        """Open the game and capture one frame of it."""
        self.open_game()
        self.eyes.tick()
        self.push()


def call_mcp(client: TestClient, method: str, params: dict[str, Any] | None = None) -> Any:
    """Send one JSON-RPC request to the MCP endpoint and return its result."""
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
        headers={
            "authorization": f"Bearer {TOKEN}",
            "accept": "application/json, text/event-stream",
            "mcp-protocol-version": "2025-06-18",
        },
    )
    assert response.status_code == 200, response.text
    return response.json()["result"]
