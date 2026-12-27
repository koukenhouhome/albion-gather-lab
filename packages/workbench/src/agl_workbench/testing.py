"""Fakes for tests: a whole workbench without a window, capture, hooks or input (ADR 0004)."""

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from agl_agent.nodes.testing import FakeNodeDetector
from agl_agent.ocr import RecognizerFactory
from agl_agent.policy import Under
from agl_agent.policy.pointer import pointer_over
from agl_contracts import SessionClock
from agl_io.capture import Pixels
from agl_io.input import InputController, MemoryAudit
from agl_io.pointer import PointerPicture
from agl_io.testing import (
    CLIENT,
    GAME_PID,
    GEOMETRY,
    HWND,
    FakeClock,
    FakeFocus,
    FakeFrameSource,
    FakeInput,
    FakeMonitor,
    FakeSystem,
    FakeWindow,
    gradient,
)
from agl_io.window import ALBION_EXE
from agl_workbench.authorisation import AuthorisationLog
from agl_workbench.config import WorkbenchConfig
from agl_workbench.db.database import Database
from agl_workbench.decisions import MemoryDecisions
from agl_workbench.eyes import Eyes
from agl_workbench.service import Workbench

TOKEN = "test-token-" + "0" * 32
BASE_URL = "http://127.0.0.1:18765"
RUN_ID = "20261218-120000-test"


class FakeWindowSource(FakeFrameSource):
    """A fake capture that Windows can end on its own, like `WgcFrameSource`."""

    closed = False


class WorkbenchRig:
    """Everything a test may want to poke, plus the workbench itself."""

    def __init__(
        self,
        directory: Path,
        database: Database | None = None,
        recognizer: RecognizerFactory | None = None,
    ) -> None:
        self.clock = FakeClock()
        self.monitor = FakeMonitor()
        self.input = FakeInput(monitor=self.monitor, clock=self.clock)
        self.windows = FakeSystem()
        self.audit = MemoryAudit()
        self.decisions = MemoryDecisions()
        self.sources: list[FakeWindowSource] = []
        self.live = False
        """Whether a frame arrives whenever the workbench sleeps, as in a running game."""
        self.eyes = Eyes(self.windows, open_source=self._open, now=self._seconds)
        self.focus = FakeFocus(self.windows)
        self.beeps = 0
        """How often the workbench beeped because the game could not be focused (Issue #39)."""
        self.controller = InputController(
            system=self.input,
            windows=self.windows,
            frames=self.eyes,
            monitor=self.monitor,
            audit=self.audit,
            clock=self.clock,
            focus=self.focus,
        )
        self.detector = FakeNodeDetector()
        """The rule agent's node detector (Issue #89): it finds what `detections` says."""
        self.pointer: PointerPicture | None = pointer_over(Under.GROUND)
        """What the mouse pointer looks like, wherever it is (Issue #201)."""
        self.free_bytes = 10**12
        """What the recorder sees as free disk space (Issue #68)."""
        self.config = WorkbenchConfig(token=TOKEN, data_root=directory)
        self.workbench = Workbench(
            self.eyes,
            self.controller,
            self.config.screenshot_dir,
            self.decisions,
            frames_dir=self.config.frames_dir,
            recordings_dir=self.config.recordings_dir,
            avatars_dir=self.config.avatars_dir,
            fights_dir=self.config.fights_dir,
            zones_dir=self.config.zones_dir,
            authorisations=AuthorisationLog(self.config.authorisations_dir),
            run_id=RUN_ID,
            commit="abc1234",
            now_ns=self.clock.now_ns,
            sleep=self._sleep,
            background=False,
            disk_free=lambda _: self.free_bytes,
            alert=self._beep,
            detector=lambda: self.detector,
            agent_tick_s=0.01,
            pointer=lambda: self.pointer,
            database=database,
            recognizer=recognizer,
        )

    def _beep(self) -> None:
        self.beeps += 1

    def _sleep(self, seconds: float) -> None:
        """The workbench's sleep: time passes, and with `live` set the game shows a new frame."""
        self.clock.advance(seconds)
        if self.live and self.sources:
            self.push()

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

    def push(self, count: int = 1, pixels: Pixels | None = None) -> None:
        """Deliver frames to the current capture (a gradient unless `pixels` are given)."""
        for _ in range(count):
            image = gradient(GEOMETRY.height, GEOMETRY.width) if pixels is None else pixels
            self.sources[-1].push(image, GEOMETRY)

    def see_game(self) -> None:
        """Open the game and capture one frame of it."""
        self.open_game()
        self.eyes.tick()
        self.push()


def ready_to_act(rig: WorkbenchRig) -> str:
    """Game in front, stop cleared by the user's key, quiet for a while, the state read and the
    lease held: the state in which Claude's input runs. Returns the snapshot id."""
    if rig.monitor.listener is None:
        rig.workbench.start()
    rig.see_game()
    rig.monitor.press_hotkey()
    rig.clock.advance(3)  # the stop key counts as human input; a lease needs 2 s of quiet
    rig.push()
    snapshot_id = rig.workbench.get_state().snapshot.snapshot_id
    rig.workbench.acquire_input()
    return snapshot_id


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
