"""The input controller: the one place where game input is checked, sent and audited (ADR 0004).

Life of an action (ADR 0004 decision 7): intent -> preflight -> execute -> record. The caller does
the verification step (waiting for the expected change); the result names the frames before and
after so it can.

Preflight, all before anything is sent:
- the audit log can take records: its file can be opened for appending, its last line is complete,
  and no record has failed to be written since the controller was built. Otherwise no lease is
  granted and nothing is sent until the log is repaired and the process restarted (Issue #50).
  Such a refusal is returned or raised but cannot itself be recorded;
- the controller is open, the emergency stop is not tripped, the input monitor is running;
- the intent's issuer holds the lease it presents;
- no key the action presses is the emergency stop key;
- every release is of something held (or pressed earlier in the same action);
- the game window exists, is in the foreground, and every point lies in its client area;
- the frame the intent is based on is known and recent, the newest frame is fresh, and around
  every point where a mouse button goes down the picture has not changed since (decision 7);
- the hard cap of 30 actions per second and the token bucket both admit the whole action.

Execution: each op waits for its time, then the safety state is checked again (stop, lease, human
input, foreground, client area with freshly read geometry, hard cap) right before it is sent.
Whenever execution stops early, everything held is released.

Threads: the monitor's hook thread only queues signals (`_Listener`); they are applied under the
controller's lock by the executing thread or by the watchdog thread, never on the hook thread, so
a hook callback never waits for input to be sent.

Releases that fail (Issue #165): what has to come up stays on a list (`_Pending`) until its up
event was accepted. The watchdog sends it again every `release_retry_s`; neither the rate limits,
the foreground check nor the emergency stop hold that back, since it only ever lets go of what
this controller pressed. Meanwhile the status keeps counting it as held, and no lease is granted
and no action runs (`release_pending`). After `release_timeout_s` the stop trips; retrying goes on.
A key the user presses or lets go themselves meanwhile is theirs: it leaves the list, so a late up
never cuts into what they do. Whether the key is up is not asked of Windows: with the secure
desktop in front `GetAsyncKeyState` reports every key as up. `close` keeps trying for
`_CLOSE_RETRY_S`; if that fails it gives input back uncleanly, so the next controller to start
releases what is still down.

Audit failures: a grant or an action whose record cannot be written raises `OSError` to its caller
(the action was already sent: its record holds the result). Records of safety changes (releases,
lease ends, the emergency stop) never raise: the change happens anyway, and the failure is only
remembered, so the watchdog keeps running and the refusals above begin.

Revoking with a reason (Issue #56): a caller's monitor may take the lease away and say why
(`revoke_lease(reason=...)`). The controller remembers the last such revocation, so the running
action it cuts short, and every later call presenting that lease, reports that reason instead of
a bare `no_lease`.

Lease ends for diagnosis (Issue #77): the controller also remembers how the last lease ended when
its holder did not give it back (revoked, paused by human input, expired), with the frame newest
at that moment or the one the revoking caller names, so a status page can say why input stopped.
`audit_problem` says whether the audit log can take records now, for the same page.

Focusing the game (Issue #39): `focus_game` brings the game window to the foreground for the lease
holder. It sends no input events, but it changes where the user's keys go, so it takes the same
checks as an action (audit, stop, monitor, lease) and writes a `focus` record naming the method.
It tries `SetForegroundWindow`, then once `AttachThreadInput` (see `WindowFocus`), and judges each
by the foreground window afterwards; every action still checks the foreground itself.

One controller per machine (Issue #29, ADR 0013): `start` takes the machine's input ownership
first, so a second process (another workbench, `input-trial`) cannot start a controller and keep
an emergency stop or a lease of its own; it gets `InputOwnedError` naming the owner. When the
previous owner died without giving ownership back, it may have died holding keys or buttons
down: `start` sends an up for everything the system reports down and writes a `release` record
(`previous_owner_crashed`). Every audit record names this process (`pid`). The agent runs inside
the workbench as a hosted task (`agl_workbench.agent_host`) and shares this one controller.

Clearing the emergency stop: a key-down of the stop key that the monitor saw without the injected
flag clears any stop (decision 2). An injected one never does. The one other way is
`clear_with_consent` (Issue #101): it clears only a stop whose cause is on `CONSENT_CLEARABLE` (the
workbench starting stopped, or Claude's own `emergency_stop`), only with the user's consent text,
only while nobody touched the keyboard or mouse for `consent_quiet_s` (like the key, wherever the
game window is: clearing sends nothing, and every action checks the foreground itself), and only if
its audit record can be written first. A stop from the user (the key, the web button), an injected
key or a silent monitor is never cleared that way, and a second such stop while stopped makes the
stop not clearable either. Python cannot hide attributes; the boundary that holds is that Claude
reaches this library only through the workbench (#7), whose MCP tools expose no clearing call; the
workbench's one clearing route is a separate, token-only request its `clear_stop` command sends (ADR
0011 decision 5).
"""

import atexit
import contextlib
import itertools
import os
import queue
import threading
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from types import TracebackType
from typing import Final, Literal, Self

from agl_contracts import (
    ActionIntent,
    Actor,
    AuditKind,
    AuditOutcome,
    ClientGeometry,
    ClientPoint,
    FrameRef,
    InputAudit,
    Issuer,
    Key,
    MouseButton,
    SessionClock,
    client_to_screen,
)
from agl_io.input.config import MAX_LEASE_S, SafetyConfig
from agl_io.input.frames import region_change
from agl_io.input.plan import (
    Chord,
    Click,
    KeyChange,
    KeyStroke,
    Move,
    Op,
    OpKind,
    Press,
    Release,
    Wheel,
    keys,
    plan,
    points,
    press_points,
    step_count,
)
from agl_io.input.rate import HardRateCap, TokenBucket
from agl_io.input.system import (
    AuditSink,
    Clock,
    FocusMethod,
    FrameLookup,
    InputMonitor,
    InputOwner,
    InputOwnership,
    InputSendError,
    InputSystem,
    MonotonicClock,
    RawButton,
    RawInput,
    RawKey,
    RawMove,
    RawWheel,
    WindowFocus,
)
from agl_io.window import ALBION_EXE, GameWindow, WindowSystem, describe_window, probe_game

_S: Final = 1_000_000_000
_WATCHDOG_INTERVAL_S: Final = 0.05
_AFTER_FRAME_TIMEOUT_S: Final = 0.2
_POLL_NS: Final = 1_000_000
_FOCUS_POLL_NS: Final = 10_000_000
_CLOSE_RETRY_S: Final = 1.0
"""How long `close` keeps trying to release what could not be released (Issue #165)."""


class Reason(StrEnum):
    """Why something was rejected, aborted, denied or released."""

    CLOSED = "closed"
    BUSY = "busy"
    EMERGENCY_STOP = "emergency_stop"
    MONITOR_DOWN = "monitor_down"
    MONITOR_UNRESPONSIVE = "monitor_unresponsive"
    NO_LEASE = "no_lease"
    LEASE_EXPIRED = "lease_expired"
    LEASE_HELD = "lease_held_by_other"
    LEASE_TOO_LONG = "lease_too_long"
    ISSUER_MISMATCH = "issuer_mismatch"
    HUMAN_INPUT = "human_input"
    PREVIOUS_OWNER_CRASHED = "previous_owner_crashed"
    HOTKEY_RESERVED = "hotkey_reserved"
    NOT_HELD = "not_held"
    GAME_NOT_FOUND = "game_not_found"
    GAME_NOT_FOREGROUND = "game_not_foreground"
    GAME_MINIMIZED = "game_minimized"
    OUTSIDE_CLIENT_AREA = "outside_client_area"
    FRAME_UNKNOWN = "frame_unknown"
    FRAME_STALE = "frame_stale"
    NO_FRESH_FRAME = "no_fresh_frame"
    FRAME_SIZE_CHANGED = "frame_size_changed"
    TARGET_CHANGED = "target_changed"
    SITUATION_CHANGED = "situation_changed"
    """The caller's own last look before sending (`execute(last_look=...)`) said no."""
    RATE_LIMITED = "rate_limited"
    HARD_RATE_LIMIT = "hard_rate_limit"
    CURSOR_MISMATCH = "cursor_mismatch"
    SEND_FAILED = "send_failed"
    HOLD_TIMEOUT = "hold_timeout"
    HOLD_TOO_LONG = "hold_too_long"
    REQUESTED = "requested"
    HOTKEY = "hotkey"
    INJECTED_HOTKEY = "injected_hotkey"
    INTERRUPTED = "interrupted"
    AUDIT_UNAVAILABLE = "audit_unavailable"
    FOCUS_FAILED = "focus_failed"
    FOCUS_UNAVAILABLE = "focus_unavailable"
    # Given by a caller's own monitor when it revokes the lease (the workbench guard, Issue #56).
    ENGAGED = "engaged"
    GUARD_ERROR = "guard_error"
    GUARD_BLIND = "guard_blind"
    # The emergency stop's causes and clearing it with consent (Issue #101).
    STARTUP = "startup"
    CONSENT = "consent"
    NO_CONSENT = "no_consent"
    NOT_STOPPED = "not_stopped"
    NOT_CLEARABLE = "not_clearable"
    # Releases that could not be sent (Issue #165).
    RELEASE_PENDING = "release_pending"
    RELEASE_RETRIED = "release_retried"
    RELEASE_FAILED = "release_failed"
    USER_TOOK_OVER = "user_took_over"


@dataclass(frozen=True, slots=True)
class StopCause:
    """What tripped the emergency stop (Issue #101)."""

    actor: Actor
    reason: Reason
    detail: str

    def __str__(self) -> str:
        return f"{self.actor}/{self.reason}"


CONSENT_CLEARABLE: Final = frozenset(
    {(Actor.SYSTEM, Reason.STARTUP), (Actor.CLAUDE, Reason.REQUESTED)}
)
"""The stop causes `clear_with_consent` may clear: the workbench starting stopped and Claude's own
`emergency_stop`. Every other cause, one added later included, needs the physical key."""
MAX_CONSENT_CHARS: Final = 500


@dataclass(frozen=True, slots=True)
class ConsentClear:
    """The last time the stop was cleared with the user's consent (Issue #101)."""

    actor: Actor
    cause: StopCause
    consent: str
    reason: str
    at_ns: int
    """On the controller's clock."""


@dataclass(frozen=True, slots=True)
class ClearResult:
    """What `clear_with_consent` did; on refusal the stop is unchanged."""

    outcome: AuditOutcome
    """CLEARED or DENIED; DENIED without a record when the audit log cannot take one."""
    reason: Reason
    detail: str
    cause: StopCause | None
    """The cause of the stop that was cleared or refused; None if there was no stop."""

    @property
    def ok(self) -> bool:
        return self.outcome is AuditOutcome.CLEARED


@dataclass(frozen=True, slots=True)
class Lease:
    """Proof of holding the input lease; present it with every action."""

    lease_id: str
    holder: Issuer


class LeaseDeniedError(RuntimeError):
    def __init__(self, reason: Reason, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    intent_id: str
    outcome: AuditOutcome
    """EXECUTED, REJECTED (nothing sent) or ABORTED (stopped part-way, everything released)."""
    reason: Reason | None
    detail: str
    before: FrameRef | None
    after: FrameRef | None
    steps_done: int

    @property
    def ok(self) -> bool:
        return self.outcome is AuditOutcome.EXECUTED


@dataclass(frozen=True, slots=True)
class FocusResult:
    """What `focus_game` did (Issue #39)."""

    outcome: AuditOutcome
    """EXECUTED (the game is in the foreground), REJECTED (nothing tried), FAILED (tried, Windows
    kept another window in front) or ABORTED (the lease or the stop ended it part-way)."""
    reason: Reason | None
    detail: str
    method: FocusMethod | None
    """The way that brought the game to the foreground; None if it already was, or on failure."""
    tried: tuple[FocusMethod, ...]
    """The ways tried, in order."""

    @property
    def ok(self) -> bool:
        return self.outcome is AuditOutcome.EXECUTED


@dataclass(frozen=True, slots=True)
class LeaseEnd:
    """How the last lease ended without its holder giving it back (Issue #77)."""

    holder: Issuer
    outcome: AuditOutcome
    """REVOKED, PAUSED (human input) or EXPIRED."""
    reason: Reason
    actor: Actor
    detail: str
    at_ns: int
    """On the controller's clock."""
    frame_id: int | None
    """The frame the revoking caller named, else the newest frame then; None without one."""


@dataclass(frozen=True, slots=True)
class PendingRelease:
    """Keys and buttons still down because their release could not be sent (Issue #165)."""

    keys: tuple[Key, ...]
    buttons: tuple[MouseButton, ...]
    reason: Reason
    """Why they had to be released."""
    error: str
    """What the last try failed with."""
    for_s: float
    """How long ago the first try was."""
    tries: int


@dataclass(frozen=True, slots=True)
class ControllerStatus:
    emergency_stopped: bool
    lease_holder: Issuer | None
    lease_left_s: float | None
    monitor_alive: bool
    held_keys: int
    """Keys down, those whose release could not be sent yet included; buttons likewise."""
    held_buttons: int
    since_human_input_s: float | None
    last_lease_end: LeaseEnd | None = None
    since_lease_end_s: float | None = None
    stop_cause: StopCause | None = None
    """What tripped the stop while it is on (the first cause, or the user's if one came later)."""
    stop_consent_clearable: bool = False
    """Whether `clear_with_consent` may clear the stop that is on now."""
    last_consent_clear: ConsentClear | None = None
    """How the stop was last cleared, if with consent; None after the physical key cleared it."""
    since_consent_clear_s: float | None = None
    pending_release: PendingRelease | None = None
    """What could not be released yet; no lease and no input while there is something."""


@dataclass(slots=True)
class _Pending:
    """Up events to send until the system accepts them (Issue #165)."""

    ups: dict[RawKey | RawButton, int]
    """Each up event and when its key or button was pressed."""
    reason: Reason
    actor: Actor
    since_ns: int
    note: str = ""
    """Starts the detail of its audit records."""
    tries: int = 0
    next_ns: int = 0
    error: str = ""
    tripped: bool = False
    """The stop was tripped for it: once, so the user's key can clear that stop."""


@dataclass(frozen=True, slots=True)
class _Signal:
    kind: Literal["human", "hotkey", "echo"]
    at_ns: int
    injected: bool = False
    event: RawKey | RawButton | None = None


@dataclass(slots=True)
class _LeaseState:
    lease: Lease
    term_ns: int
    expires_ns: int


class _Refusal(Exception):  # noqa: N818 - control flow, not an error
    def __init__(self, reason: Reason, detail: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


class _Listener:
    """Receives monitor callbacks on the hook thread: queue and wake, nothing else."""

    def __init__(
        self, signals: queue.SimpleQueue[_Signal], wakes: tuple[threading.Event, ...], clock: Clock
    ) -> None:
        self._signals = signals
        self._wakes = wakes
        self._clock = clock

    def human_input(
        self, keyboard: bool, injected: bool, event: RawKey | RawButton | None = None
    ) -> None:
        self._put(_Signal("human", self._clock.now_ns(), injected, event))

    def hotkey(self, injected: bool) -> None:
        self._put(_Signal("hotkey", self._clock.now_ns(), injected))

    def own_input(self) -> None:
        # No wake: our own echoes are frequent and change nothing that waits.
        self._signals.put(_Signal("echo", self._clock.now_ns()))

    def _put(self, signal: _Signal) -> None:
        self._signals.put(signal)
        for wake in self._wakes:
            wake.set()


class InputController:
    """Checks, sends and audits all game input; one per machine (ADR 0013), shared by the
    agent and Claude inside the workbench."""

    def __init__(
        self,
        *,
        system: InputSystem,
        windows: WindowSystem,
        frames: FrameLookup,
        monitor: InputMonitor,
        audit: AuditSink,
        clock: Clock | None = None,
        config: SafetyConfig | None = None,
        exe_name: str = ALBION_EXE,
        focus: WindowFocus | None = None,
        ownership: InputOwnership | None = None,
    ) -> None:
        """`ownership` makes this the machine's only controller (the real factory always passes
        one); without it (fakes in tests) nothing stops a second controller."""
        self._system = system
        self._ownership = ownership
        self._owned = False
        self._pid = os.getpid()
        self._focus = focus
        self._windows = windows
        self._frames = frames
        self._monitor = monitor
        self._audit_sink = audit
        self._clock: Clock = clock or MonotonicClock()
        self._config = config or SafetyConfig()
        self._exe_name = exe_name
        self._session = SessionClock(self._clock.now_ns)

        self._lock = threading.RLock()
        self._exec_lock = threading.Lock()
        self._signals: queue.SimpleQueue[_Signal] = queue.SimpleQueue()
        self._wake = threading.Event()
        self._watchdog_wake = threading.Event()
        self._never = threading.Event()  # for waits nothing may cut short
        self._listener = _Listener(self._signals, (self._wake, self._watchdog_wake), self._clock)

        now = self._clock.now_ns()
        self._bucket = TokenBucket(self._config.rate_per_s, self._config.burst, now)
        self._cap = HardRateCap()
        self._stopped = False
        self._stop_cause: StopCause | None = None
        self._consent_clearable = False
        self._consent_clear: ConsentClear | None = None
        self._closed = False
        self._lease: _LeaseState | None = None
        self._last_human_ns: int | None = None
        self._held_keys: dict[Key, int] = {}
        self._held_buttons: dict[MouseButton, int] = {}
        self._held_before: frozenset[Key | MouseButton] = frozenset()
        """What was held when the running op began (see `_forget_unsent`)."""
        self._pending: _Pending | None = None
        self._echo_since_ns: int | None = None
        self._hwnd: int | None = None
        self._watchdog: threading.Thread | None = None
        self._audit_prefix = uuid.uuid4().hex[:8]
        self._audit_ids = itertools.count(1)
        self._audit_failure: str | None = None
        """Why a record could not be written; once set, no lease and no input until a restart."""
        self._revoked: tuple[Lease, Reason, str] | None = None
        """The last lease revoked with a reason, and why; refusals for that lease report it."""
        self._lease_end: LeaseEnd | None = None
        self._end_frame: FrameRef | None = None
        """The frame `revoke_lease` was given, for the lease end it is about to note."""

    # --- lifecycle ---------------------------------------------------------------------------

    def start(self, *, watchdog: bool = True) -> None:
        """Take the machine's input, then start the monitor and, unless told not to (tests),
        the watchdog thread. Raises `InputOwnedError` when another process owns input."""
        if self._ownership is not None and not self._owned:
            crashed = self._ownership.acquire()
            self._owned = True
            if crashed is not None:
                with self._lock:
                    self._release_stuck(crashed)
        self._monitor.start(self._listener)
        atexit.register(self.close)
        if watchdog:
            self._watchdog = threading.Thread(
                target=self._watch, name="agl-input-watchdog", daemon=True
            )
            self._watchdog.start()

    def close(self) -> None:
        """Release everything held, drop the lease, stop the watchdog and the monitor.

        What cannot be released within `_CLOSE_RETRY_S` is left to the next controller."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._wake.set()
            self._watchdog_wake.set()
            self._release_all(Reason.CLOSED, Actor.SYSTEM)
            self._lease = None
        if self._watchdog is not None and self._watchdog is not threading.current_thread():
            self._watchdog.join(timeout=2)
        released = self._finish_releases()  # before the monitor stops: it sees the user's keys
        self._monitor.stop()
        atexit.unregister(self.close)
        if self._ownership is not None and self._owned:
            self._owned = False
            self._ownership.release(clean=released)

    def _finish_releases(self) -> bool:
        """Keep trying to release what is still down for `_CLOSE_RETRY_S`; whether it worked."""
        deadline = self._clock.now_ns() + round(_CLOSE_RETRY_S * _S)
        while True:
            with self._lock:
                self._drain()
                pending = self._pending
                if pending is None:
                    return True
                now = self._clock.now_ns()
                if now >= pending.next_ns:
                    self._try_release(pending, now)
                    if self._pending is None:
                        return True
                if now >= deadline:
                    self._note(
                        AuditKind.RELEASE,
                        AuditOutcome.FAILED,
                        Actor.SYSTEM,
                        reason=Reason.CLOSED,
                        detail=f"closed with {_names(pending.ups)} still down after "
                        f"{pending.tries} tries: {pending.error}; the next start releases it",
                    )
                    return False
                wait_until = min(deadline, pending.next_ns)
            self._clock.sleep_until(wait_until, self._never)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def poll(self) -> None:
        """Apply pending monitor signals and run the watchdog checks once."""
        with self._lock:
            self._drain()
            self._tick(self._clock.now_ns())

    def status(self) -> ControllerStatus:
        with self._lock:
            self._drain()
            now = self._clock.now_ns()
            self._tick(now)
            lease = self._lease
            pending = None if self._pending is None else _pending_status(self._pending, now)
            return ControllerStatus(
                emergency_stopped=self._stopped,
                lease_holder=None if lease is None else lease.lease.holder,
                lease_left_s=None if lease is None else (lease.expires_ns - now) / _S,
                monitor_alive=self._monitor.alive,
                held_keys=len(self._held_keys) + (0 if pending is None else len(pending.keys)),
                held_buttons=len(self._held_buttons)
                + (0 if pending is None else len(pending.buttons)),
                since_human_input_s=(
                    None if self._last_human_ns is None else (now - self._last_human_ns) / _S
                ),
                last_lease_end=self._lease_end,
                since_lease_end_s=(
                    None if self._lease_end is None else (now - self._lease_end.at_ns) / _S
                ),
                stop_cause=self._stop_cause if self._stopped else None,
                stop_consent_clearable=self._stopped and self._consent_clearable,
                last_consent_clear=self._consent_clear,
                since_consent_clear_s=(
                    None if self._consent_clear is None else (now - self._consent_clear.at_ns) / _S
                ),
                pending_release=pending,
            )

    def audit_problem(self) -> str | None:
        """Why the audit log cannot take records now, or None when it can (Issue #77).

        Not under the controller's lock: the check opens the log file."""
        try:
            self._check_audit()
        except OSError as error:
            return str(error)
        return None

    # --- emergency stop ----------------------------------------------------------------------

    def emergency_stop(self, actor: Actor, detail: str = "", *, startup: bool = False) -> None:
        """Trip the emergency stop. Anyone may; the user's physical key clears it, and
        `clear_with_consent` clears it only for the causes on `CONSENT_CLEARABLE`.

        `startup` marks the stop a service trips on itself as it starts (the workbench)."""
        with self._lock:
            self._drain()
            if startup and actor is not Actor.SYSTEM:
                raise ValueError("only the system starts stopped")
            self._trip(actor, Reason.STARTUP if startup else Reason.REQUESTED, detail)

    def clear_with_consent(self, consent: str, reason: str) -> ClearResult:
        """Clear the stop for Claude, with the user's consent given in the session (Issue #101).

        `consent` is the user's own words, recorded as they are; `reason` is why Claude asks.
        Refused (outcome DENIED, the stop unchanged) unless the stop is on and its cause is on
        `CONSENT_CLEARABLE`, the consent is given, the input monitor runs, and nobody touched
        the keyboard or mouse for `consent_quiet_s` (the game window may be behind, as for the
        physical key: the user decided so in Issue #101). Every
        refusal and the clearing are recorded; a refusal because the audit log cannot take records
        is returned without one. The clearing is recorded before it happens: if that record cannot
        be written, the stop stays on and `OSError` is raised.
        """
        actor = Actor.CLAUDE
        consent = consent.strip()
        reason = reason.strip()
        with self._lock:
            self._drain()
            now = self._clock.now_ns()
            self._tick(now)
            cause = self._stop_cause if self._stopped else None
            try:
                self._check_audit()
            except OSError as error:  # cannot be recorded: the record would not be readable
                return ClearResult(AuditOutcome.DENIED, Reason.AUDIT_UNAVAILABLE, str(error), cause)
            try:
                self._check_consent_clear(consent, now)
            except _Refusal as refusal:
                detail = _clear_detail(refusal.detail, cause, consent, reason)
                self._note(
                    AuditKind.EMERGENCY_STOP,
                    AuditOutcome.DENIED,
                    actor,
                    reason=refusal.reason,
                    detail=detail,
                )
                return ClearResult(AuditOutcome.DENIED, refusal.reason, refusal.detail, cause)
            assert cause is not None  # checked above
            consent = consent[:MAX_CONSENT_CHARS]
            reason = reason[:MAX_CONSENT_CHARS]
            # Record first: a clearing that cannot be read back must not happen (Issue #50).
            self._audit(
                AuditKind.EMERGENCY_STOP,
                AuditOutcome.CLEARED,
                actor,
                reason=Reason.CONSENT,
                detail=_clear_detail("cleared with the user's consent", cause, consent, reason),
            )
            self._stopped = False
            self._stop_cause = None
            self._consent_clearable = False
            self._consent_clear = ConsentClear(actor, cause, consent, reason, now)
            return ClearResult(AuditOutcome.CLEARED, Reason.CONSENT, "cleared", cause)

    def _check_consent_clear(self, consent: str, now: int) -> None:
        if self._closed:
            raise _Refusal(Reason.CLOSED)
        if not self._stopped or self._stop_cause is None:
            raise _Refusal(Reason.NOT_STOPPED, "the emergency stop is not on")
        if not self._consent_clearable:
            raise _Refusal(
                Reason.NOT_CLEARABLE,
                f"the stop came from {self._stop_cause}; only the physical Pause key clears it",
            )
        if not consent:
            raise _Refusal(Reason.NO_CONSENT, "the user's consent is required, in their words")
        if not self._monitor.alive:
            raise _Refusal(Reason.MONITOR_DOWN, "no input monitor: human input would go unseen")
        quiet_ns = round(self._config.consent_quiet_s * _S)
        if self._last_human_ns is not None and now - self._last_human_ns < quiet_ns:
            ago = (now - self._last_human_ns) / _S
            raise _Refusal(
                Reason.HUMAN_INPUT,
                f"human input {ago:.2f} s ago; need {self._config.consent_quiet_s:g} s of quiet",
            )

    # --- lease -------------------------------------------------------------------------------

    def acquire_lease(self, issuer: Issuer, duration_s: float | None = None) -> Lease:
        """Take the input lease; raise `LeaseDeniedError` saying why if it cannot be granted."""
        term_s = self._config.lease_s if duration_s is None else duration_s
        actor = Actor(issuer.value)
        with self._lock:
            self._drain()
            now = self._clock.now_ns()
            self._tick(now)
            try:
                self._check_audit()
            except OSError as error:  # cannot be recorded: the record would not be readable
                raise LeaseDeniedError(Reason.AUDIT_UNAVAILABLE, str(error)) from error
            try:
                self._check_grant(issuer, term_s, now)
            except _Refusal as refusal:
                self._note(
                    AuditKind.LEASE,
                    AuditOutcome.DENIED,
                    actor,
                    reason=refusal.reason,
                    detail=refusal.detail,
                )
                raise LeaseDeniedError(refusal.reason, refusal.detail) from None
            if self._lease is not None:  # the same issuer asks again: the old lease ends
                self._end_lease(AuditOutcome.RELEASED, actor, Reason.REQUESTED, "replaced")
            lease = Lease(lease_id=uuid.uuid4().hex, holder=issuer)
            term_ns = round(term_s * _S)
            # Record first: if the record cannot be written the caller gets the error and no
            # lease, so the controller must not hold one either (Issue #50).
            self._audit(
                AuditKind.LEASE, AuditOutcome.GRANTED, actor, detail=f"{term_s:g} s to {issuer}"
            )
            self._lease = _LeaseState(lease, term_ns, now + term_ns)
            return lease

    def renew_lease(self, lease: Lease) -> None:
        """Extend the lease by its term (the agent's heartbeat, decision 4)."""
        with self._lock:
            self._drain()
            now = self._clock.now_ns()
            self._tick(now)
            state = self._current(lease)
            if state is None:
                raise LeaseDeniedError(Reason.NO_LEASE, "the lease is not held any more")
            state.expires_ns = now + state.term_ns

    def release_lease(self, lease: Lease) -> None:
        """Give the lease back; releases anything still held."""
        with self._lock:
            self._drain()
            if self._current(lease) is not None:
                self._end_lease(
                    AuditOutcome.RELEASED, Actor(lease.holder.value), Reason.REQUESTED, ""
                )

    def revoke_lease(
        self,
        actor: Actor = Actor.USER,
        detail: str = "",
        *,
        reason: Reason | None = None,
        lease: Lease | None = None,
        frame: FrameRef | None = None,
    ) -> bool:
        """Take the lease away from whoever holds it (the user may at any time, decision 4).

        With `lease`, only if that lease is still the one held, so a check made against an old
        lease cannot end a newer one. With `reason`, refusals for this lease report it from now
        on (a running action included) instead of `no_lease`. With `frame`, the lease end the
        status reports names that frame (the one the caller judged) instead of the newest.
        Returns whether a lease was revoked.

        It runs none of the watchdog checks: one that fails (a window probe, say) must not keep
        the lease from being revoked and held input from being released (Issue #56 review).
        """
        with self._lock:
            self._drain()
            if self._lease is None or (lease is not None and self._current(lease) is None):
                return False
            revoked = self._lease.lease
            if reason is not None:
                self._revoked = (revoked, reason, detail)
            self._end_frame = frame
            try:
                self._end_lease(AuditOutcome.REVOKED, actor, reason or Reason.REQUESTED, detail)
            finally:
                self._end_frame = None
            return True

    def holds_lease(self, lease: Lease) -> bool:
        """Whether `lease` is the lease held now (not released, revoked or expired).

        Like `revoke_lease`, it runs no watchdog checks, so it cannot fail with them."""
        with self._lock:
            self._drain()
            return self._current(lease) is not None

    # --- actions -----------------------------------------------------------------------------

    def execute(
        self,
        intent: ActionIntent,
        lease: Lease,
        *,
        max_frame_age_s: float | None = None,
        last_look: Callable[[], str | None] | None = None,
    ) -> ExecutionResult:
        """Check and run one intent. Never raises for a refusal: the result says why.

        For a key press, which has no place in the picture to compare (Issue #140): with
        `max_frame_age_s` the frame the intent is based on and the newest one may be no older than
        that, on top of the configured limits, and `last_look` is asked right before the preflight
        whether the reason for the action still stands. It says why not, or None; when it fails,
        nothing is sent either. Neither can loosen a check, and without them nothing changes.

        It raises `OSError` only if the audit log fails part-way (e.g. the disk fills up after the
        check), and re-raises whatever interrupted a running action after releasing everything.
        """
        actor = Actor(intent.issuer.value)
        try:
            with self._lock:
                self._check_audit()
        except OSError as error:  # refuse without a record: it could not be read back
            return ExecutionResult(
                intent.intent_id,
                AuditOutcome.REJECTED,
                Reason.AUDIT_UNAVAILABLE,
                str(error),
                None,
                None,
                0,
            )
        if not self._exec_lock.acquire(blocking=False):
            return self._finish(
                intent, AuditOutcome.REJECTED, Reason.BUSY, "another action is running"
            )
        try:
            ops = plan(intent.action)
            why = None if last_look is None else _asked(last_look)
            with self._lock:
                self._drain()
                now = self._clock.now_ns()
                self._tick(now)
                try:
                    self._check_running(intent, lease)  # a lost lease is the better reason
                    if why is not None:
                        raise _Refusal(Reason.SITUATION_CHANGED, why)
                    self._preflight(intent, lease, ops, now, max_frame_age_s)
                except _Refusal as refusal:
                    return self._finish(
                        intent, AuditOutcome.REJECTED, refusal.reason, refusal.detail
                    )
                latest = self._frames.latest()
                before = None if latest is None else latest.meta.ref
            return self._run(intent, lease, ops, before, actor)
        finally:
            self._exec_lock.release()

    def focus_game(self, lease: Lease) -> FocusResult:
        """Bring the game window to the foreground for the lease holder (Issue #39).

        Never raises for a refusal or a failure: the result says why. Like `execute`, it raises
        `OSError` only if its audit record cannot be written after the check passed.
        """
        actor = Actor(lease.holder.value)
        try:
            with self._lock:
                self._check_audit()
        except OSError as error:  # refuse without a record: it could not be read back
            return FocusResult(
                AuditOutcome.REJECTED, Reason.AUDIT_UNAVAILABLE, str(error), None, ()
            )
        if not self._exec_lock.acquire(blocking=False):
            return self._focus_done(actor, AuditOutcome.REJECTED, Reason.BUSY, "an action runs")
        tried: list[FocusMethod] = []
        notes: list[str] = []
        try:
            with self._lock:
                self._drain()
                self._tick(self._clock.now_ns())
                self._check_lease(lease)
                window = self._game_window()
                if window is None:
                    raise _Refusal(Reason.GAME_NOT_FOUND, f"no {self._exe_name} window")
                if window.minimized or window.geometry is None:
                    raise _Refusal(Reason.GAME_MINIMIZED, "the game window is minimized")
                if window.foreground:
                    return self._focus_done(
                        actor, AuditOutcome.EXECUTED, None, "already in the foreground"
                    )
                if self._focus is None:
                    raise _Refusal(Reason.FOCUS_UNAVAILABLE, "no way to focus windows was given")
                focus = self._focus
            for method in FocusMethod:
                tried.append(method)
                said = self._call_focus(focus, method, window.hwnd)
                arrived = self._wait_foreground(window.hwnd, lease)
                settle = self._config.focus_settle_s
                notes.append(
                    f"{method}: Windows said {said}, "
                    + (
                        "in the foreground"
                        if arrived
                        else f"not in the foreground after {settle:g} s"
                    )
                )
                if arrived:
                    return self._focus_done(
                        actor,
                        AuditOutcome.EXECUTED,
                        None,
                        f"method={method}; " + "; ".join(notes),
                        method,
                        tuple(tried),
                    )
            return self._focus_done(
                actor,
                AuditOutcome.FAILED,
                Reason.FOCUS_FAILED,
                "; ".join(notes),
                None,
                tuple(tried),
            )
        except _Refusal as refusal:
            outcome = AuditOutcome.ABORTED if tried else AuditOutcome.REJECTED
            detail = "; ".join([*notes, refusal.detail]) if refusal.detail else "; ".join(notes)
            return self._focus_done(actor, outcome, refusal.reason, detail, None, tuple(tried))
        finally:
            self._exec_lock.release()

    @staticmethod
    def _call_focus(focus: WindowFocus, method: FocusMethod, hwnd: int) -> bool | str:
        """Call one way of focusing; an exception is reported, not raised (the check decides)."""
        try:
            match method:
                case FocusMethod.SET_FOREGROUND_WINDOW:
                    return focus.set_foreground(hwnd)
                case FocusMethod.ATTACH_THREAD_INPUT:
                    return focus.attach_and_set_foreground(hwnd)
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"

    def _wait_foreground(self, hwnd: int, lease: Lease) -> bool:
        """Wait up to `focus_settle_s` for `hwnd` to be the foreground window, checking the lease
        and the stop meanwhile (`_Refusal` if they end)."""
        deadline = self._clock.now_ns() + round(self._config.focus_settle_s * _S)
        while True:
            with self._lock:
                self._drain()
                now = self._clock.now_ns()
                self._tick(now)
                self._check_lease(lease)
                if self._windows.foreground_window() == hwnd:
                    return True
            if now >= deadline:
                return False
            self._clock.sleep_until(min(deadline, now + _FOCUS_POLL_NS), self._wake)

    def _focus_done(
        self,
        actor: Actor,
        outcome: AuditOutcome,
        reason: Reason | None,
        detail: str,
        method: FocusMethod | None = None,
        tried: tuple[FocusMethod, ...] = (),
    ) -> FocusResult:
        self._audit(AuditKind.FOCUS, outcome, actor, reason=reason, detail=detail)
        return FocusResult(outcome, reason, detail, method, tried)

    def _run(
        self,
        intent: ActionIntent,
        lease: Lease,
        ops: list[Op],
        before: FrameRef | None,
        actor: Actor,
    ) -> ExecutionResult:
        start_ns = self._clock.now_ns()
        steps = 0
        try:
            for op in ops:
                deadline = start_ns + op.offset_ns
                while True:
                    # Wake at least once a second: a running sequence keeps its lease alive
                    # through long gaps between steps (it is input in progress).
                    self._clock.sleep_until(min(deadline, self._clock.now_ns() + _S), self._wake)
                    with self._lock:
                        self._drain()
                        now = self._clock.now_ns()
                        self._tick(now)
                        self._check_running(intent, lease)
                        if now < deadline:
                            self._renew(now)
                            continue
                        self._run_op(op, now)
                        self._renew(now)
                    break
                if op.first:
                    steps += 1
        except _Refusal as refusal:
            with self._lock:
                self._release_all(refusal.reason, actor)
            return self._finish(
                intent, AuditOutcome.ABORTED, refusal.reason, refusal.detail, before, None, steps
            )
        except BaseException as exc:  # Ctrl+C or a bug: release, record, re-raise
            with self._lock:
                self._release_all(Reason.INTERRUPTED, actor)
            self._finish(
                intent,
                AuditOutcome.ABORTED,
                Reason.INTERRUPTED,
                f"{type(exc).__name__}: {exc}",
                before,
                None,
                steps,
            )
            raise
        after_frame = self._frames.wait_newer(
            None if before is None else before.frame_id, _AFTER_FRAME_TIMEOUT_S
        )
        after = None if after_frame is None else after_frame.meta.ref
        lateness = (self._clock.now_ns() - start_ns - ops[-1].offset_ns) / 1e6
        return self._finish(
            intent,
            AuditOutcome.EXECUTED,
            None,
            f"{len(ops)} ops; finished {lateness:.1f} ms after the last planned time",
            before,
            after,
            steps,
        )

    # --- checks ------------------------------------------------------------------------------

    def _check_grant(self, issuer: Issuer, term_s: float, now: int) -> None:
        if self._closed:
            raise _Refusal(Reason.CLOSED)
        if self._stopped:
            raise _Refusal(Reason.EMERGENCY_STOP, "the emergency stop is on")
        if not self._monitor.alive:
            raise _Refusal(Reason.MONITOR_DOWN, "no input monitor: human input would go unseen")
        if not 0 < term_s <= MAX_LEASE_S:
            raise _Refusal(Reason.LEASE_TOO_LONG, f"{term_s:g} s; at most {MAX_LEASE_S:g} s")
        quiet_ns = round(self._config.human_quiet_s * _S)
        if self._last_human_ns is not None and now - self._last_human_ns < quiet_ns:
            ago = (now - self._last_human_ns) / _S
            raise _Refusal(
                Reason.HUMAN_INPUT,
                f"human input {ago:.2f} s ago; need {self._config.human_quiet_s:g} s of quiet",
            )
        if self._lease is not None and self._lease.lease.holder is not issuer:
            raise _Refusal(Reason.LEASE_HELD, f"held by {self._lease.lease.holder}")
        self._check_nothing_pending()

    def _check_running(self, intent: ActionIntent, lease: Lease) -> None:
        """The checks that can change while an action runs."""
        self._check_lease(lease)
        if lease.holder is not intent.issuer:
            raise _Refusal(Reason.ISSUER_MISMATCH, f"lease of {lease.holder}")

    def _check_lease(self, lease: Lease) -> None:
        """Open, not stopped, monitor running, `lease` is the lease held now, and nothing is left
        down by a failed release."""
        if self._closed:
            raise _Refusal(Reason.CLOSED)
        if self._stopped:
            raise _Refusal(Reason.EMERGENCY_STOP)
        if not self._monitor.alive:
            raise _Refusal(Reason.MONITOR_DOWN)
        if self._current(lease) is None:
            revoked = self._revoked
            if revoked is not None and revoked[0] == lease:
                raise _Refusal(revoked[1], f"the lease was revoked: {revoked[2]}")
            raise _Refusal(Reason.NO_LEASE, "the lease was revoked, released or expired")
        self._check_nothing_pending()

    def _check_nothing_pending(self) -> None:
        pending = self._pending
        if pending is not None:
            raise _Refusal(
                Reason.RELEASE_PENDING,
                f"{_names(pending.ups)} still down: the release could not be sent "
                f"({pending.error}); it is sent again until it works",
            )

    def _preflight(
        self,
        intent: ActionIntent,
        lease: Lease,
        ops: list[Op],
        now: int,
        max_frame_age_s: float | None,
    ) -> None:
        self._check_running(intent, lease)
        reserved = self._config.hotkey.scan_code
        if any(key.scan_code == reserved for op in ops for key in keys(op.kind)):
            raise _Refusal(Reason.HOTKEY_RESERVED, f"{self._config.hotkey.name} is the stop key")
        self._check_releases(ops)
        self._check_hold_spans(ops)
        geometry = self._game_geometry()
        for op in ops:
            self._check_points(points(op.kind), geometry)
        self._check_frames(intent, ops, now, geometry, max_frame_age_s)
        self._check_rate(ops, now, step_count(intent.action))

    def _check_releases(self, ops: list[Op]) -> None:
        keys_down = set(self._held_keys)
        buttons_down = set(self._held_buttons)
        for op in ops:
            match op.kind:
                case Press(button=button):
                    buttons_down.add(button)
                case Release(button=button):
                    if button not in buttons_down:
                        raise _Refusal(Reason.NOT_HELD, f"{button} button is not held")
                    buttons_down.discard(button)
                case KeyChange(key=key, down=True):
                    keys_down.add(key)
                case KeyChange(key=key):
                    if key not in keys_down:
                        raise _Refusal(Reason.NOT_HELD, f"key {key.scan_code:#x} is not held")
                    keys_down.discard(key)
                case _:
                    pass

    def _game_window(self) -> GameWindow | None:
        if self._hwnd is not None:
            window = describe_window(self._windows, self._hwnd)
            if window is not None:
                return window
        probe = probe_game(self._windows, self._exe_name)
        self._hwnd = None if probe.window is None else probe.window.hwnd
        return probe.window

    def _game_geometry(self) -> ClientGeometry:
        """Fresh client geometry of the game, which must be in the foreground."""
        window = self._game_window()
        if window is None:
            raise _Refusal(Reason.GAME_NOT_FOUND, f"no {self._exe_name} window")
        if not window.foreground:
            raise _Refusal(Reason.GAME_NOT_FOREGROUND, "the game window is not in the foreground")
        if window.geometry is None:
            raise _Refusal(Reason.GAME_MINIMIZED, "the game window has no client area")
        return window.geometry

    @staticmethod
    def _check_points(targets: Iterable[ClientPoint], geometry: ClientGeometry) -> None:
        for point in targets:
            if not geometry.contains(point):
                raise _Refusal(
                    Reason.OUTSIDE_CLIENT_AREA,
                    f"({point.x}, {point.y}) is outside {geometry.width}x{geometry.height}",
                )

    def _check_hold_spans(self, ops: list[Op]) -> None:
        """Refuse plans that keep a key or button down longer than the watchdog allows."""
        limit_ns = round(self._config.max_hold_s * _S)
        since: dict[Key | MouseButton, int] = {}
        for op in ops:
            match op.kind:
                case Press(button=button) | KeyChange(key=button, down=True):
                    since.setdefault(button, op.offset_ns)
                case Release(button=button) | KeyChange(key=button):
                    start = since.pop(button, None)
                    if start is not None and op.offset_ns - start > limit_ns:
                        raise _Refusal(
                            Reason.HOLD_TOO_LONG,
                            f"held {(op.offset_ns - start) / _S:g} s; "
                            f"at most {self._config.max_hold_s:g} s",
                        )
                case _:
                    pass

    def _check_frames(
        self,
        intent: ActionIntent,
        ops: list[Op],
        now: int,
        geometry: ClientGeometry,
        max_age_s: float | None,
    ) -> None:
        config = self._config
        oldest_s, latest_s = config.frame_max_age_s, config.latest_frame_max_age_s
        if max_age_s is not None:
            oldest_s, latest_s = min(oldest_s, max_age_s), min(latest_s, max_age_s)
        based = self._frames.frame(intent.based_on)
        if based is None:
            raise _Refusal(Reason.FRAME_UNKNOWN, f"frame {intent.based_on.frame_id} is not kept")
        age_s = (now - based.meta.ts.monotonic_ns) / _S
        if age_s > oldest_s:
            raise _Refusal(
                Reason.FRAME_STALE,
                f"based on a frame {age_s:.1f} s old (max {oldest_s:g})",
            )
        latest = self._frames.latest()
        if latest is None or (now - latest.meta.ts.monotonic_ns) / _S > latest_s:
            raise _Refusal(Reason.NO_FRESH_FRAME, f"no frame in the last {latest_s:g} s")
        targets = [point for op in ops for point in press_points(op.kind)]
        if not targets:
            return
        size = (geometry.height, geometry.width)
        if based.pixels.shape[:2] != size or latest.pixels.shape[:2] != size:
            raise _Refusal(Reason.FRAME_SIZE_CHANGED, "the client area changed size")
        for point in targets:
            change = region_change(based, latest, point, config.target_region_px)
            if change > config.target_change_threshold:
                raise _Refusal(
                    Reason.TARGET_CHANGED,
                    f"around ({point.x}, {point.y}) the picture changed by {change:.1f} "
                    f"(max {config.target_change_threshold:g}) since frame "
                    f"{based.meta.frame_id}",
                )

    def _check_rate(self, ops: list[Op], now: int, tokens: int) -> None:
        planned = [now + op.offset_ns for op in ops if op.first]
        if not self._cap.admits(planned, now):
            raise _Refusal(Reason.HARD_RATE_LIMIT, "more than 30 actions in one second")
        available = self._bucket.available(now)
        if not self._bucket.take(tokens, now):
            raise _Refusal(Reason.RATE_LIMITED, f"needs {tokens} tokens, {available:.1f} left")

    # --- sending -----------------------------------------------------------------------------

    def _run_op(self, op: Op, now: int) -> None:
        geometry = self._game_geometry()
        self._check_points(points(op.kind), geometry)
        if op.first:
            if not self._cap.admits([now], now):
                raise _Refusal(Reason.HARD_RATE_LIMIT, "more than 30 actions in one second")
            self._cap.record(now)
        self._held_before = frozenset((*self._held_keys, *self._held_buttons))
        self._perform(op.kind, geometry, now)

    def _perform(self, kind: OpKind, geometry: ClientGeometry, now: int) -> None:
        match kind:
            case Move(to=to):
                self._move(to, geometry)
            case Click(at=at, button=button):
                self._move(at, geometry)
                self._held_buttons[button] = now
                self._send((RawButton(button, True), RawButton(button, False)))
                del self._held_buttons[button]
            case Press(at=at, button=button):
                self._move(at, geometry)
                self._held_buttons[button] = now
                self._send((RawButton(button, True),))
            case Release(at=at, button=button):
                if button not in self._held_buttons:
                    return  # already released (watchdog or stop)
                if at is not None:
                    self._move(at, geometry)
                self._send((RawButton(button, False),))
                del self._held_buttons[button]
            case Wheel(at=at, clicks=clicks, horizontal=horizontal):
                self._move(at, geometry)
                self._send((RawWheel(clicks, horizontal),))
            case KeyStroke(key=key):
                self._held_keys[key] = now
                self._send((_raw(key, True), _raw(key, False)))
                del self._held_keys[key]
            case KeyChange(key=key, down=True):
                self._held_keys[key] = now
                self._send((_raw(key, True),))
            case KeyChange(key=key):
                if key not in self._held_keys:
                    return
                self._send((_raw(key, False),))
                del self._held_keys[key]
            case Chord(keys=chord):
                for key in chord:
                    self._held_keys[key] = now
                downs = tuple(_raw(key, True) for key in chord)
                ups = tuple(_raw(key, False) for key in reversed(chord))
                self._send(downs + ups)
                for key in chord:
                    del self._held_keys[key]

    def _move(self, to: ClientPoint, geometry: ClientGeometry) -> None:
        """Move and wait until the cursor is on the target pixel; refuse to go on otherwise.

        `SendInput` only queues the move: the cursor changes once the system has processed it,
        after every low-level hook (ours included) has seen it. So poll for a short while instead
        of reading the position once (Issue #6 criterion 7, first trial).
        """
        target = client_to_screen(to, geometry)
        start = self._system.cursor_position()
        if start == target:
            return  # nothing to send; a zero-distance move might not reach the hook at all
        sent_ns = self._clock.now_ns()
        self._send((RawMove(target),))
        deadline = sent_ns + round(self._config.cursor_settle_s * _S)
        while True:
            actual = self._system.cursor_position()
            now = self._clock.now_ns()
            if actual == target:
                return
            if now >= deadline:
                raise _Refusal(
                    Reason.CURSOR_MISMATCH,
                    f"cursor at ({actual.x}, {actual.y}), expected ({target.x}, {target.y}); "
                    f"it was at ({start.x}, {start.y}) before the move; "
                    f"waited {(now - sent_ns) / 1e6:.0f} ms",
                )
            self._clock.sleep_until(min(deadline, now + _POLL_NS), self._never)

    def _send(self, events: tuple[RawInput, ...]) -> None:
        if self._echo_since_ns is None:
            self._echo_since_ns = self._clock.now_ns()
        try:
            self._system.send(events)
        except Exception as exc:
            if isinstance(exc, InputSendError):
                self._forget_unsent(events, exc.sent)
            raise _Refusal(Reason.SEND_FAILED, str(exc)) from exc

    def _forget_unsent(self, events: tuple[RawInput, ...], sent: int) -> None:
        """After only the first `sent` events went through: a press that did not is not held (its
        release could let go of a key the user holds), and a release that did is done."""
        for index, event in enumerate(events):
            if not isinstance(event, RawKey | RawButton) or event.down != (index >= sent):
                continue
            if isinstance(event, RawKey):
                key = Key(scan_code=event.scan_code, extended=event.extended)
                if not (event.down and key in self._held_before):
                    self._held_keys.pop(key, None)
            elif not (event.down and event.button in self._held_before):
                self._held_buttons.pop(event.button, None)

    def _release_all(self, reason: Reason, actor: Actor) -> None:
        """Send key-up and button-up for everything held. Never raises.

        What cannot be sent stays pending and the watchdog sends it again (Issue #165)."""
        if not self._held_keys and not self._held_buttons:
            return
        held_keys = sorted(self._held_keys, key=self._held_keys.__getitem__, reverse=True)
        ups: dict[RawKey | RawButton, int] = {
            _raw(key, False): self._held_keys[key] for key in held_keys
        }
        ups |= {RawButton(button, False): at for button, at in self._held_buttons.items()}
        now = self._clock.now_ns()
        if self._pending is None:
            self._pending = _Pending(ups, reason, actor, now)
        else:
            self._pending.ups |= ups
        self._held_keys.clear()
        self._held_buttons.clear()
        self._try_release(self._pending, now)

    def _try_release(self, pending: _Pending, now: int) -> None:
        """Send the pending up events; keep those that did not go through. Never raises.

        Recorded: the first failure, whatever went through, and nothing for further failures (a
        locked screen would fill the log)."""
        ups = tuple(pending.ups)
        first = pending.tries == 0
        pending.tries += 1
        pending.next_ns = now + round(self._config.release_retry_s * _S)
        sent = len(ups)
        try:
            self._system.send(ups)
        except Exception as exc:
            sent = exc.sent if isinstance(exc, InputSendError) else 0
            pending.error = str(exc)
        for up in ups[:sent]:
            del pending.ups[up]
        if not pending.ups:
            self._pending = None
        if sent:
            after = f" after {(now - pending.since_ns) / _S:.2f} s, try {pending.tries}"
            self._note(
                AuditKind.RELEASE,
                AuditOutcome.RELEASED,
                pending.actor,
                reason=pending.reason if first else Reason.RELEASE_RETRIED,
                detail=f"{pending.note}released {_names(ups[:sent])}" + ("" if first else after),
            )
        if first and pending.ups:
            self._note(
                AuditKind.RELEASE,
                AuditOutcome.FAILED,
                pending.actor,
                reason=pending.reason,
                detail=f"{pending.note}failed to release {_names(pending.ups)}: {pending.error}; "
                "trying again until it works",
            )

    def _retry_release(self, now: int) -> None:
        """The watchdog's part: try again when it is time, and trip the stop after too long."""
        pending = self._pending
        if pending is None or self._closed:  # once closed, `close` itself does the last tries
            return
        if now >= pending.next_ns:
            self._try_release(pending, now)
        timeout_s = self._config.release_timeout_s
        if self._pending is None or pending.tripped or now - pending.since_ns < timeout_s * _S:
            return
        pending.tripped = True
        self._trip(
            Actor.SYSTEM,
            Reason.RELEASE_FAILED,
            f"could not release {_names(pending.ups)} for {timeout_s:g} s ({pending.error}); "
            "the user can press and let go of it",
        )

    def _yield_to_user(self, event: RawKey | RawButton, at_ns: int) -> None:
        """The user pressed or let go of `event`'s key: if its release is pending, drop it. Their
        own key-up lets it go, and ours would cut into what they do now."""
        pending = self._pending
        up = (
            RawKey(event.scan_code, event.extended, False)
            if isinstance(event, RawKey)
            else RawButton(event.button, False)
        )
        if pending is None or at_ns < pending.ups.get(up, at_ns + 1):
            return  # not pending, or an event from before we pressed it
        del pending.ups[up]
        if not pending.ups:
            self._pending = None
        self._note(
            AuditKind.RELEASE,
            AuditOutcome.RELEASED,
            Actor.USER,
            reason=Reason.USER_TOOK_OVER,
            detail=f"the user {'pressed' if event.down else 'let go of'} {_names((up,))} "
            "themselves; not releasing it any more",
        )

    def _release_stuck(self, crashed: InputOwner) -> None:
        """Send an up for every key and button the system reports down, again and again if it
        cannot be sent (Issue #165). Never raises.

        The previous owner died without releasing; whatever it held stays down in Windows until
        someone sends the up. Keys the user holds at this moment get an up too: harmless next
        to a key stuck down while the game is in the foreground."""
        note = f"{crashed} did not exit cleanly; "
        actor, reason = Actor.SYSTEM, Reason.PREVIOUS_OWNER_CRASHED
        now = self._clock.now_ns()
        try:
            pressed = self._system.pressed()
        except Exception as exc:
            self._note(
                AuditKind.RELEASE,
                AuditOutcome.FAILED,
                actor,
                reason=reason,
                detail=f"{note}could not read what was down: {exc}",
            )
            return
        ups: dict[RawKey | RawButton, int] = {
            RawKey(e.scan_code, e.extended, False)
            if isinstance(e, RawKey)
            else RawButton(e.button, False): now
            for e in pressed
        }
        if ups:
            self._pending = _Pending(ups, reason, actor, now, note)
            self._try_release(self._pending, now)
        else:
            self._note(
                AuditKind.RELEASE,
                AuditOutcome.RELEASED,
                actor,
                reason=reason,
                detail=f"{note}nothing was down",
            )

    # --- state changes -----------------------------------------------------------------------

    def _current(self, lease: Lease) -> _LeaseState | None:
        state = self._lease
        if state is None or state.lease != lease:
            return None
        if self._clock.now_ns() >= state.expires_ns:
            return None
        return state

    def _renew(self, now: int) -> None:
        if self._lease is not None:
            self._lease.expires_ns = now + self._lease.term_ns

    def _end_lease(
        self,
        outcome: AuditOutcome,
        actor: Actor,
        reason: Reason,
        detail: str,
        *,
        at_ns: int | None = None,
    ) -> None:
        """End the lease; `at_ns` is when its cause happened (a queued signal's time), else now."""
        self._release_all(reason, actor)
        if self._lease is None:
            return
        holder = self._lease.lease.holder
        self._lease = None
        self._wake.set()
        if outcome is not AuditOutcome.RELEASED:
            self._lease_end = LeaseEnd(
                holder=holder,
                outcome=outcome,
                reason=reason,
                actor=actor,
                detail=detail,
                at_ns=self._clock.now_ns() if at_ns is None else at_ns,
                frame_id=self._frame_now(),
            )
        self._note(
            AuditKind.LEASE,
            outcome,
            actor,
            reason=reason,
            detail=f"lease of {holder}" + (f": {detail}" if detail else ""),
        )

    def _frame_now(self) -> int | None:
        """The frame a lease end is noted with. Never raises: the lease ends regardless."""
        if self._end_frame is not None:
            return self._end_frame.frame_id
        try:
            frame = self._frames.latest()
        except Exception:
            return None
        return None if frame is None else frame.meta.frame_id

    def _trip(self, actor: Actor, reason: Reason, detail: str) -> None:
        clearable = (actor, reason) in CONSENT_CLEARABLE
        if self._stopped:
            # A stop the consent route may not clear wins over one it may (Issue #101): after
            # Claude's stop, the user's button keeps the stop until the user's key.
            if self._consent_clearable and not clearable:
                self._stop_cause = StopCause(actor, reason, detail)
                self._consent_clearable = False
                self._note(
                    AuditKind.EMERGENCY_STOP,
                    AuditOutcome.TRIPPED,
                    actor,
                    reason=reason,
                    detail=(detail + "; " if detail else "")
                    + "already stopped: now only the physical key clears it",
                )
            return
        self._stopped = True
        self._stop_cause = StopCause(actor, reason, detail)
        self._consent_clearable = clearable
        self._wake.set()
        self._release_all(Reason.EMERGENCY_STOP, actor)
        if self._lease is not None:
            self._end_lease(AuditOutcome.REVOKED, actor, Reason.EMERGENCY_STOP, "")
        self._note(
            AuditKind.EMERGENCY_STOP, AuditOutcome.TRIPPED, actor, reason=reason, detail=detail
        )

    def _drain(self) -> None:
        """Apply queued monitor signals. Clear the wake flag first so no signal is missed."""
        self._wake.clear()
        while True:
            try:
                signal = self._signals.get_nowait()
            except queue.Empty:
                return
            match signal.kind:
                case "echo":
                    self._echo_since_ns = None
                case "hotkey":
                    self._last_human_ns = signal.at_ns
                    self._on_hotkey(signal.injected)
                case "human":
                    self._last_human_ns = signal.at_ns
                    if self._lease is not None or self._held_keys or self._held_buttons:
                        self._release_all(Reason.HUMAN_INPUT, Actor.USER)
                        if self._lease is not None:
                            self._end_lease(
                                AuditOutcome.PAUSED,
                                Actor.USER,
                                Reason.HUMAN_INPUT,
                                "injected by another program" if signal.injected else "",
                                at_ns=signal.at_ns,
                            )
                    if signal.event is not None and not signal.injected:
                        self._yield_to_user(signal.event, signal.at_ns)

    def _on_hotkey(self, injected: bool) -> None:
        if not self._stopped:
            self._trip(
                Actor.SYSTEM if injected else Actor.USER,
                Reason.INJECTED_HOTKEY if injected else Reason.HOTKEY,
                "stop key injected by a program" if injected else "stop key pressed",
            )
        elif injected:
            self._note(
                AuditKind.EMERGENCY_STOP,
                AuditOutcome.DENIED,
                Actor.SYSTEM,
                reason=Reason.INJECTED_HOTKEY,
                detail="an injected stop key cannot clear the emergency stop",
            )
        else:
            self._stopped = False
            self._stop_cause = None
            self._consent_clearable = False
            self._consent_clear = None
            self._note(
                AuditKind.EMERGENCY_STOP,
                AuditOutcome.CLEARED,
                Actor.USER,
                reason=Reason.HOTKEY,
                detail="cleared with the physical stop key",
            )

    def _tick(self, now: int) -> None:
        """Watchdog checks: failed releases, lease expiry, held too long, monitor alive and
        echoing."""
        self._retry_release(now)
        if self._lease is not None and now >= self._lease.expires_ns:
            self._end_lease(AuditOutcome.EXPIRED, Actor.SYSTEM, Reason.LEASE_EXPIRED, "")
        if self._lease is not None and not self._monitor.alive:
            self._end_lease(AuditOutcome.REVOKED, Actor.SYSTEM, Reason.MONITOR_DOWN, "")
        if self._held_keys or self._held_buttons:
            window = self._game_window()
            if window is None or not window.foreground:
                self._release_all(Reason.GAME_NOT_FOREGROUND, Actor.SYSTEM)
        hold_ns = round(self._config.max_hold_s * _S)
        if any(
            now - t > hold_ns for t in (*self._held_keys.values(), *self._held_buttons.values())
        ):
            self._release_all(Reason.HOLD_TIMEOUT, Actor.SYSTEM)
        echo_ns = round(self._config.echo_timeout_s * _S)
        if self._echo_since_ns is not None and now - self._echo_since_ns > echo_ns:
            self._echo_since_ns = None
            self._trip(
                Actor.SYSTEM,
                Reason.MONITOR_UNRESPONSIVE,
                f"our own input did not reach the hook within {self._config.echo_timeout_s:g} s",
            )

    def _watch(self) -> None:
        while not self._closed:
            self._watchdog_wake.wait(_WATCHDOG_INTERVAL_S)
            self._watchdog_wake.clear()
            self.poll()

    # --- audit -------------------------------------------------------------------------------

    def _finish(
        self,
        intent: ActionIntent,
        outcome: AuditOutcome,
        reason: Reason | None,
        detail: str,
        before: FrameRef | None = None,
        after: FrameRef | None = None,
        steps: int = 0,
    ) -> ExecutionResult:
        self._audit(
            AuditKind.ACTION,
            outcome,
            Actor(intent.issuer.value),
            intent=intent,
            before=before,
            after=after,
            steps_done=None if outcome is AuditOutcome.REJECTED else steps,
            reason=reason,
            detail=detail,
        )
        return ExecutionResult(intent.intent_id, outcome, reason, detail, before, after, steps)

    def _audit(
        self,
        kind: AuditKind,
        outcome: AuditOutcome,
        actor: Actor,
        *,
        intent: ActionIntent | None = None,
        before: FrameRef | None = None,
        after: FrameRef | None = None,
        steps_done: int | None = None,
        reason: Reason | None = None,
        detail: str = "",
    ) -> None:
        record = InputAudit(
            audit_id=f"{self._audit_prefix}-{next(self._audit_ids)}",
            ts=self._session.stamp(),
            kind=kind,
            outcome=outcome,
            actor=actor,
            intent=intent,
            before=before,
            after=after,
            steps_done=steps_done,
            reason=None if reason is None else reason.value,
            detail=detail,
            pid=self._pid,
        )
        try:
            self._audit_sink.append(record)
        except OSError as error:
            self._audit_failure = f"{type(error).__name__}: {error}"
            raise

    def _note(
        self,
        kind: AuditKind,
        outcome: AuditOutcome,
        actor: Actor,
        *,
        reason: Reason | None = None,
        detail: str = "",
    ) -> None:
        """Record a safety change that has already happened. Never raises (see the module doc)."""
        # The failure is remembered in `_audit_failure`; the change itself must not be undone.
        with contextlib.suppress(OSError):
            self._audit(kind, outcome, actor, reason=reason, detail=detail)

    def _check_audit(self) -> None:
        """Raise `OSError` if a record cannot be written now or could not be written before."""
        if self._audit_failure is not None:
            raise OSError(
                f"an audit record could not be written ({self._audit_failure}); no input until "
                "the audit log is repaired and this process restarted"
            )
        self._audit_sink.check()


def _clear_detail(what: str, cause: StopCause | None, consent: str, reason: str) -> str:
    """The audit detail of a consent clearing or its refusal: cause, consent and reason."""
    return (
        f"{what}; cause={cause or 'none'}; consent={consent[:MAX_CONSENT_CHARS]!r}; "
        f"reason={reason[:MAX_CONSENT_CHARS]!r}"
    )


def _asked(last_look: Callable[[], str | None]) -> str | None:
    """Its answer; a failure is a no."""
    try:
        return last_look()
    except Exception as exc:
        return f"the last look failed: {type(exc).__name__}: {exc}"


def _raw(key: Key, down: bool) -> RawKey:
    return RawKey(key.scan_code, key.extended, down)


def _names(events: Iterable[RawKey | RawButton]) -> str:
    return ", ".join(
        f"key {e.scan_code:#x}" + (" (extended)" if e.extended else "")
        if isinstance(e, RawKey)
        else f"{e.button} button"
        for e in events
    )


def _pending_status(pending: _Pending, now: int) -> PendingRelease:
    return PendingRelease(
        keys=tuple(
            Key(scan_code=e.scan_code, extended=e.extended)
            for e in pending.ups
            if isinstance(e, RawKey)
        ),
        buttons=tuple(e.button for e in pending.ups if isinstance(e, RawButton)),
        reason=pending.reason,
        error=pending.error,
        for_s=(now - pending.since_ns) / _S,
        tries=pending.tries,
    )
