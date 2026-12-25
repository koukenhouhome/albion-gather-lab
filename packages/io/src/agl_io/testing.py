"""Fakes for tests here and in other packages (#6, #7).

A window system, a frame source, and for the input layer: an input system that records what it
would send, an input monitor driven by hand, a clock driven by hand and a frame store.
No Win32, no GPU, no real input: everything comes from plain data the test sets up.
"""

import heapq
import itertools
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from agl_contracts import (
    Action,
    ActionIntent,
    AuditKind,
    AuditOutcome,
    ClientGeometry,
    FrameMeta,
    FrameRef,
    InputAudit,
    Issuer,
    ScreenPoint,
    SessionClock,
    Timestamp,
)
from agl_io.capture import Frame, FrameSourceBase, Pixels
from agl_io.input.audit import MemoryAudit
from agl_io.input.config import SafetyConfig
from agl_io.input.controller import ExecutionResult, InputController, Lease
from agl_io.input.system import (
    FocusMethod,
    InputListener,
    InputOwnedError,
    InputOwner,
    InputSendError,
    RawButton,
    RawInput,
    RawKey,
    RawMove,
)
from agl_io.window import ALBION_EXE, Monitor, Rect


@dataclass
class FakeWindow:
    pid: int
    client: Rect | None
    title: str = "Albion Online Client"
    visible: bool = True
    minimized: bool = False
    owned: bool = False
    dpi: int | None = 192
    frame: Rect | None = None
    outer: Rect | None = None


@dataclass
class FakeSystem:
    """Implements `WindowSystem` from plain data."""

    processes: dict[int, str] = field(default_factory=dict[int, str])
    windows: dict[int, FakeWindow] = field(default_factory=dict[int, FakeWindow])
    foreground: int | None = None
    display: Monitor = field(
        default_factory=lambda: Monitor(Rect(0, 0, 3840, 2160), True, "\\\\.\\DISPLAY1")
    )

    def process_ids(self, exe_name: str) -> list[int]:
        return [pid for pid, name in self.processes.items() if name.lower() == exe_name.lower()]

    def top_level_windows(self) -> list[int]:
        return list(self.windows)

    def window_pid(self, hwnd: int) -> int:
        return self.windows[hwnd].pid

    def exists(self, hwnd: int) -> bool:
        return hwnd in self.windows

    def is_visible(self, hwnd: int) -> bool:
        return self.windows[hwnd].visible

    def is_minimized(self, hwnd: int) -> bool:
        return self.windows[hwnd].minimized

    def has_owner(self, hwnd: int) -> bool:
        return self.windows[hwnd].owned

    def title(self, hwnd: int) -> str:
        return self.windows[hwnd].title

    def foreground_window(self) -> int | None:
        return self.foreground

    def client_rect_on_screen(self, hwnd: int) -> Rect | None:
        window = self.windows.get(hwnd)
        return None if window is None else window.client

    def frame_bounds(self, hwnd: int) -> Rect | None:
        return self.windows[hwnd].frame

    def window_rect(self, hwnd: int) -> Rect | None:
        return self.windows[hwnd].outer

    def dpi(self, hwnd: int) -> int | None:
        return self.windows[hwnd].dpi

    def monitor(self, hwnd: int) -> Monitor | None:
        return self.display


def gradient(height: int, width: int) -> Pixels:
    """A BGRA image whose pixel (x, y) has blue = x % 256 and green = y % 256."""
    image = np.zeros((height, width, 4), dtype=np.uint8)
    image[..., 0] = np.arange(width, dtype=np.uint16)[None, :] % 256
    image[..., 1] = np.arange(height, dtype=np.uint16)[:, None] % 256
    image[..., 3] = 255
    return image


class FakeFrameSource(FrameSourceBase):
    """Publishes whatever the test hands to `push`; no thread of its own."""

    source = "fake"

    def __init__(self, clock: SessionClock | None = None) -> None:
        super().__init__(hwnd=1, system=FakeSystem(), clock=clock or SessionClock())
        self.started = False
        self.stopped = False

    def _start(self) -> None:
        self.started = True

    def _stop(self) -> None:
        self.stopped = True

    def push(self, pixels: Pixels, geometry: ClientGeometry, present_ns: int | None = None) -> None:
        self._publish(pixels, geometry, present_ns)


# --- input layer (#6) ------------------------------------------------------------------------

_S = 1_000_000_000


@dataclass
class FakeFocus:
    """A `WindowFocus` over a `FakeSystem`: each way either moves the foreground or does not.

    `says` is what the call returns, independently of whether it worked (Windows can claim
    success and still keep another window in front). `before` runs first, e.g. to simulate
    the user's input arriving while the game is being focused.
    """

    windows: FakeSystem
    set_foreground_works: bool = True
    attach_works: bool = True
    says: bool | None = None
    raises: Exception | None = None
    before: Callable[[], object] | None = None
    calls: list[tuple[FocusMethod, int]] = field(default_factory=list[tuple[FocusMethod, int]])

    def set_foreground(self, hwnd: int) -> bool:
        return self._call(FocusMethod.SET_FOREGROUND_WINDOW, hwnd, self.set_foreground_works)

    def attach_and_set_foreground(self, hwnd: int) -> bool:
        return self._call(FocusMethod.ATTACH_THREAD_INPUT, hwnd, self.attach_works)

    def _call(self, method: FocusMethod, hwnd: int, works: bool) -> bool:
        self.calls.append((method, hwnd))
        if self.before is not None:
            self.before()
        if self.raises is not None:
            raise self.raises
        if works:
            self.windows.foreground = hwnd
        return works if self.says is None else self.says


class FakeClock:
    """Time moves only when a test advances it or the code under test sleeps.

    `call_at` schedules a callback (e.g. a simulated key press) at a moment; it runs when time
    passes that moment, also in the middle of a sleep, which then returns early if it set the
    wake flag.
    """

    def __init__(self, start_s: float = 1000.0) -> None:
        self._now = round(start_s * _S)
        self._pending: list[tuple[int, int, Callable[[], object]]] = []
        self._order = itertools.count()

    def now_ns(self) -> int:
        return self._now

    def advance(self, seconds: float) -> None:
        self._run_until(self._now + round(seconds * _S), None)

    def call_at(self, seconds_from_now: float, callback: Callable[[], object]) -> None:
        at = self._now + round(seconds_from_now * _S)
        heapq.heappush(self._pending, (at, next(self._order), callback))

    def sleep_until(self, deadline_ns: int, wake: threading.Event) -> None:
        self._run_until(deadline_ns, wake)

    def _run_until(self, deadline_ns: int, wake: threading.Event | None) -> None:
        while wake is None or not wake.is_set():
            if self._pending and self._pending[0][0] <= deadline_ns:
                at, _, callback = heapq.heappop(self._pending)
                self._now = max(self._now, at)
                callback()
                continue
            self._now = max(self._now, deadline_ns)
            return


@dataclass
class FakeMonitor:
    """An input monitor the test drives: human input, the stop key, own-input echoes."""

    echo: bool = True
    """Report every batch the linked `FakeInput` sends as our own input coming back."""
    alive_flag: bool = False
    listener: InputListener | None = None

    def start(self, listener: InputListener) -> None:
        self.listener = listener
        self.alive_flag = True

    def stop(self) -> None:
        self.alive_flag = False

    @property
    def alive(self) -> bool:
        return self.alive_flag

    def human(
        self,
        *,
        keyboard: bool = False,
        injected: bool = False,
        event: RawKey | RawButton | None = None,
    ) -> None:
        assert self.listener is not None
        self.listener.human_input(keyboard, injected, event)

    def press_hotkey(self, *, injected: bool = False) -> None:
        assert self.listener is not None
        self.listener.hotkey(injected)


@dataclass
class FakeInput:
    """Records every batch instead of sending it. Nothing reaches the operating system."""

    monitor: FakeMonitor | None = None
    cursor: ScreenPoint = field(default_factory=lambda: ScreenPoint(x=0, y=0))
    batches: list[tuple[RawInput, ...]] = field(default_factory=list[tuple[RawInput, ...]])
    cursor_drift: tuple[int, int] = (0, 0)
    """Where the cursor lands relative to the target of a move (simulates a scaling bug)."""
    cursor_lag_reads: int = 0
    """How many cursor reads after a move still see the old position (the move is queued)."""
    _stale_reads: int = 0
    _old_cursor: ScreenPoint | None = None
    fail: bool = False
    """Every send raises, after letting the first `accepts` events of the batch through."""
    accepts: int = 0
    clock: FakeClock | None = None
    sent_ns: list[int] = field(default_factory=list[int])
    """When each batch was sent, if a clock is linked."""
    down: list[RawKey | RawButton] = field(default_factory=list[RawKey | RawButton])
    """What `pressed` reports as down (keys left down by a process that died, Issue #29)."""

    @property
    def events(self) -> list[RawInput]:
        return [event for batch in self.batches for event in batch]

    def send(self, events: tuple[RawInput, ...]) -> None:
        if self.fail:
            taken = events[: self.accepts]
            if taken:
                self.batches.append(taken)
            raise InputSendError(len(taken), len(events), "(fake failure)")
        self.batches.append(events)
        if self.clock is not None:
            self.sent_ns.append(self.clock.now_ns())
        for event in events:
            if isinstance(event, RawMove):
                self._old_cursor = self.cursor
                self._stale_reads = self.cursor_lag_reads
                self.cursor = event.to.offset(*self.cursor_drift)
        if self.monitor is not None and self.monitor.echo and self.monitor.listener is not None:
            self.monitor.listener.own_input()

    def pressed(self) -> tuple[RawKey | RawButton, ...]:
        return tuple(self.down)

    def cursor_position(self) -> ScreenPoint:
        if self._stale_reads > 0 and self._old_cursor is not None:
            self._stale_reads -= 1
            return self._old_cursor
        return self.cursor


def make_frame(
    frame_id: int, ts_ns: int, geometry: ClientGeometry, pixels: Pixels | None = None
) -> Frame:
    """A frame of the client area; grey 0 unless `pixels` are given."""
    if pixels is None:
        pixels = np.zeros((geometry.height, geometry.width, 4), dtype=np.uint8)
    pixels = np.array(pixels, dtype=np.uint8, copy=True)
    pixels.flags.writeable = False
    meta = FrameMeta.model_validate(
        {
            "frame_id": frame_id,
            "ts": {"monotonic_ns": ts_ns, "session_ns": 0},
            "source": "fake",
            "geometry": geometry,
        }
    )
    return Frame(meta=meta, pixels=pixels)


@dataclass
class FakeFrames:
    """A `FrameLookup` over frames the test adds; the last one added is the newest."""

    frames: dict[int, Frame] = field(default_factory=dict[int, Frame])
    newest: Frame | None = None

    def add(self, frame: Frame) -> FrameRef:
        self.frames[frame.meta.frame_id] = frame
        self.newest = frame
        return frame.meta.ref

    def frame(self, ref: FrameRef) -> Frame | None:
        return self.frames.get(ref.frame_id)

    def latest(self) -> Frame | None:
        return self.newest

    def wait_newer(self, after: int | None, timeout: float) -> Frame | None:
        newest = self.newest
        if newest is None or (after is not None and newest.meta.frame_id <= after):
            return None
        return newest


# --- a whole rig for input controller tests -------------------------------------------------
# The game window sits where it does on kou-01: on the monitor left of the primary one, client
# area origin (-1920, 696), 1920x1080 physical pixels.

HWND = 0x100
GAME_PID = 42
GEOMETRY = ClientGeometry(origin=ScreenPoint(x=-1920, y=696), width=1920, height=1080, dpi=96)
CLIENT = Rect(-1920, 696, 0, 1776)


@dataclass
class FakeMachine:
    """The machine-wide input ownership several `FakeOwnership`s share, as processes would."""

    owner: InputOwner | None = None
    """Who holds the named mutex; None when it is free."""
    marker: InputOwner | None = None
    """What the marker file names; left behind when its owner dies."""


@dataclass
class FakeOwnership:
    """One process's `InputOwnership` on a `FakeMachine` (Issue #29)."""

    machine: FakeMachine
    me: InputOwner

    def acquire(self) -> InputOwner | None:
        if self.machine.owner is not None:
            raise InputOwnedError(self.machine.marker)
        crashed = self.machine.marker
        self.machine.owner = self.machine.marker = self.me
        return crashed

    def release(self, *, clean: bool = True) -> None:
        if self.machine.owner == self.me:
            self.machine.owner = None
            if clean:
                self.machine.marker = None

    def die(self) -> None:
        """The process is killed: Windows frees the mutex, the marker stays."""
        if self.machine.owner == self.me:
            self.machine.owner = None


class InputRig:
    """An `InputController` wired to fakes, with builders for frames, intents and leases."""

    def __init__(
        self, config: SafetyConfig | None = None, ownership: FakeOwnership | None = None
    ) -> None:
        self.clock = FakeClock()
        self.monitor = FakeMonitor()
        self.input = FakeInput(monitor=self.monitor, clock=self.clock)
        self.windows = FakeSystem(
            processes={GAME_PID: ALBION_EXE},
            windows={HWND: FakeWindow(pid=GAME_PID, client=CLIENT, dpi=96)},
            foreground=HWND,
        )
        self.focus = FakeFocus(self.windows)
        self.frames = FakeFrames()
        self.audit = MemoryAudit()
        self.controller = InputController(
            system=self.input,
            windows=self.windows,
            frames=self.frames,
            monitor=self.monitor,
            audit=self.audit,
            clock=self.clock,
            config=config,
            focus=self.focus,
            ownership=ownership,
        )
        self._frame_ids = itertools.count(1)
        self._intent_ids = itertools.count(1)
        self.based_on = self.frame()

    # --- builders ------------------------------------------------------------------------------

    def frame(self, pixels: Pixels | None = None, age_s: float = 0.0) -> FrameRef:
        """Add a frame captured `age_s` ago; it becomes the newest."""
        ts = self.clock.now_ns() - round(age_s * 1e9)
        return self.frames.add(make_frame(next(self._frame_ids), ts, GEOMETRY, pixels))

    def intent(
        self, action: Action, issuer: Issuer = Issuer.CLAUDE, based_on: FrameRef | None = None
    ) -> ActionIntent:
        now = self.clock.now_ns()
        return ActionIntent(
            intent_id=f"i{next(self._intent_ids)}",
            ts=Timestamp(monotonic_ns=now, session_ns=0),
            issuer=issuer,
            based_on=based_on or self.based_on,
            action=action,
        )

    def lease(self, issuer: Issuer = Issuer.CLAUDE) -> Lease:
        return self.controller.acquire_lease(issuer)

    def run(
        self,
        action: Action,
        lease: Lease | None = None,
        issuer: Issuer = Issuer.CLAUDE,
        based_on: FrameRef | None = None,
    ) -> ExecutionResult:
        lease = lease or self.lease(issuer)
        return self.controller.execute(self.intent(action, issuer, based_on), lease)

    # --- views ---------------------------------------------------------------------------------

    def audits(self, kind: AuditKind | None = None) -> list[InputAudit]:
        return [r for r in self.audit.records if kind is None or r.kind is kind]

    def outcomes(self, kind: AuditKind) -> list[tuple[AuditOutcome, str | None]]:
        return [(r.outcome, r.reason) for r in self.audits(kind)]

    def move_window(self, dx: int, dy: int) -> None:
        window = self.windows.windows[HWND]
        assert window.client is not None
        c = window.client
        window.client = Rect(c.left + dx, c.top + dy, c.right + dx, c.bottom + dy)


def noise(seed: int) -> Pixels:
    """A random-looking BGRA picture of the client area."""
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(GEOMETRY.height, GEOMETRY.width, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    return pixels
