"""The single, safety-enforcing input layer shared by the agent and the workbench (ADR 0004, #6).

All game input goes through `InputController`. It checks every action against the safety limits
(emergency stop, human input, input lease, foreground window, client area, rate limits, the frame
the decision was based on), sends it as Win32 `SendInput` events tagged as ours, releases
everything held when it stops, and writes an append-only audit log.

- `agl_io.input.config`: defaults and the limits no setting can raise.
- `agl_io.input.controller`: the controller.
- `agl_io.input.system`: the interfaces it runs against (fakes in `agl_io.testing`).
- `agl_io.input.win32`: the real input system and hook monitor (Windows only).
"""

from agl_io.input.audit import AuditLog, MemoryAudit, default_audit_dir
from agl_io.input.config import (
    CTRL_ALT_END,
    HARD_RATE_LIMIT_PER_S,
    MAX_LEASE_S,
    PAUSE,
    HotKey,
    SafetyConfig,
)
from agl_io.input.controller import (
    CONSENT_CLEARABLE,
    MAX_CONSENT_CHARS,
    ClearResult,
    ConsentClear,
    ControllerStatus,
    ExecutionResult,
    FocusResult,
    InputController,
    Lease,
    LeaseDeniedError,
    LeaseEnd,
    PendingRelease,
    Reason,
    StopCause,
)
from agl_io.input.frames import PinnedFrames, region_change
from agl_io.input.system import (
    AuditSink,
    Clock,
    FocusMethod,
    FrameLookup,
    InputListener,
    InputMonitor,
    InputOwnedError,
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

__all__ = [
    "CONSENT_CLEARABLE",
    "CTRL_ALT_END",
    "HARD_RATE_LIMIT_PER_S",
    "MAX_CONSENT_CHARS",
    "MAX_LEASE_S",
    "PAUSE",
    "AuditLog",
    "AuditSink",
    "ClearResult",
    "Clock",
    "ConsentClear",
    "ControllerStatus",
    "ExecutionResult",
    "FocusMethod",
    "FocusResult",
    "FrameLookup",
    "HotKey",
    "InputController",
    "InputListener",
    "InputMonitor",
    "InputOwnedError",
    "InputOwner",
    "InputOwnership",
    "InputSendError",
    "InputSystem",
    "Lease",
    "LeaseDeniedError",
    "LeaseEnd",
    "MemoryAudit",
    "MonotonicClock",
    "PendingRelease",
    "PinnedFrames",
    "RawButton",
    "RawInput",
    "RawKey",
    "RawMove",
    "RawWheel",
    "Reason",
    "SafetyConfig",
    "StopCause",
    "WindowFocus",
    "default_audit_dir",
    "region_change",
]
