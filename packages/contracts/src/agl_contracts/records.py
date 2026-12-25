"""Records exchanged between capture (#5), input (#6), the workbench (#7) and the agent.

Every record carries `record_type` (which model it is) and `schema_version`, so a JSONL file
can mix record types and still be read back into the right models (`agl_contracts.jsonl`).
"""

from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import Field, JsonValue, model_validator

from agl_contracts._model import ContractModel, Identifier, NonNegativeInt
from agl_contracts.clock import Timestamp
from agl_contracts.coords import ClientGeometry, ClientPoint, CoordinateSpace

SCHEMA_VERSION: Final = 7
"""Bump when a record changes incompatibly; readers reject versions they do not know.

Writers always write the newest version. A record type whose shape did not change in a bump still
reads the earlier versions it is identical to (`CompatibleVersion`), so older files stay readable.

History: 1 (Issue #4) first version; 2 (Issue #5) `FrameMeta` declares its coordinate space and
carries the client-area geometry instead of a bare width and height; 3 (Issue #6) the full set of
input actions, timed sequences and the input audit record; 4 (Issue #44) the state snapshot and
the decision record (`agl_contracts.state`); frames, events, intents and audit records are
unchanged and still read version 3; 5 (Issue #87) the node observations record
(`agl_contracts.nodes`); 6 (Issue #39) the audit kind `focus` and the outcome `failed` (bringing
the game window to the foreground); 7 (Issue #29) the input audit record names the process that
wrote it (`pid`, optional so older audit logs still read). No record type changed shape
incompatibly in 5 to 7, so each still reads every version since it was added.

The HUD reading, the hit event and the avatar baseline (`agl_contracts.combat`, Issues #134 and
#135) and the fight decision and the fight act (`agl_contracts.fight`, Issue #139) came later
without a new version: they are new record types, and no older one changed."""

type CompatibleVersion = Literal[3, 4, 5, 6, 7]
"""The versions a record type unchanged since version 3 reads."""

type CompatibleVersionSince4 = Literal[4, 5, 6, 7]
"""The versions a record type unchanged since version 4 reads."""

type CompatibleVersionSince5 = Literal[5, 6, 7]
"""The versions a record type unchanged since version 5 reads."""

type CompatibleVersionSince7 = Literal[7]
"""The versions a record type unchanged since version 7 reads."""


class FrameRef(ContractModel):
    """Names one captured frame, e.g. the frame a decision was based on."""

    frame_id: NonNegativeInt


class FrameMeta(ContractModel):
    """Metadata of one captured frame. The pixels stay in agl_io; they are not a JSON contract.

    A frame always covers exactly the game window's client area, so pixel (x, y) of the frame is
    `ClientPoint(x=x, y=y)` and `client_to_screen(point, meta.geometry)` finds it on screen.
    Backends that capture more (a whole monitor, or a window with its title bar) crop first
    (Issue #5).
    """

    record_type: Literal["frame"] = "frame"
    schema_version: CompatibleVersion = SCHEMA_VERSION
    frame_id: NonNegativeInt
    """Increases by at least one per captured frame within a session; gaps mean dropped frames."""
    ts: Timestamp
    """When the frame was captured."""
    source: Identifier
    """Which capture backend produced it, e.g. "wgc", "dxcam" or "fake"."""
    space: Literal[CoordinateSpace.CLIENT_PX] = CoordinateSpace.CLIENT_PX
    """The coordinate space of the frame's pixels; always the client area."""
    geometry: ClientGeometry
    """Where the client area was on screen when the frame was captured; its size is the frame's."""

    @property
    def width(self) -> int:
        """Frame width in pixels, equal to the client area's."""
        return self.geometry.width

    @property
    def height(self) -> int:
        """Frame height in pixels, equal to the client area's."""
        return self.geometry.height

    @property
    def ref(self) -> FrameRef:
        """A reference to this frame."""
        return FrameRef(frame_id=self.frame_id)


class Event(ContractModel):
    """Something that happened, for the event stream and the recordings (ADR 0005)."""

    record_type: Literal["event"] = "event"
    schema_version: CompatibleVersion = SCHEMA_VERSION
    event_id: Identifier
    ts: Timestamp
    kind: Identifier
    """What happened, e.g. "region_changed"; kinds get their own models once they settle."""
    frame: FrameRef | None = None
    """The frame the event was seen in, if any."""
    payload: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    """Finite JSON values only. Treat it as read-only: the model is frozen but the dict is not,
    and because of it an `Event` is not hashable."""


class Issuer(StrEnum):
    """Who asked for an action (ADR 0004: the agent or Claude, one input lease at a time)."""

    AGENT = "agent"
    CLAUDE = "claude"


class MouseButton(StrEnum):
    LEFT = "left"
    RIGHT = "right"
    MIDDLE = "middle"


MAX_HOLD_MS: Final = 10_000
"""Longest a single action may hold a key or button down (Issue #6, decision 8)."""
MAX_DRAG_MS: Final = 5_000
"""Longest a drag may take."""
MAX_SEQUENCE_STEPS: Final = 100
"""Most steps one timed sequence may have."""
MAX_SEQUENCE_MS: Final = 30_000
"""Latest start time of a step in a timed sequence, counted from the sequence start."""
MAX_WHEEL_CLICKS: Final = 20
"""Most wheel notches one scroll action may turn, in either direction."""

type ScanCode = Annotated[int, Field(ge=1, le=0xFF)]
"""A keyboard scan code (set 1, without the E0 prefix; see `extended`)."""
type HoldMs = Annotated[int, Field(ge=1, le=MAX_HOLD_MS)]


class Key(ContractModel):
    """One key, identified by its scan code (ADR 0004)."""

    scan_code: ScanCode
    extended: bool = False
    """Set for keys sent with the E0 prefix (e.g. arrow keys, right Ctrl)."""


class MouseMove(ContractModel):
    """Move the cursor to a point in the game window's client area."""

    action_type: Literal["mouse_move"] = "mouse_move"
    to: ClientPoint


class MouseClick(ContractModel):
    """Move to a point in the client area and click one button there."""

    action_type: Literal["mouse_click"] = "mouse_click"
    at: ClientPoint
    button: MouseButton = MouseButton.LEFT


class MouseDown(ContractModel):
    """Move to a point and press a button, leaving it held until a `MouseUp`."""

    action_type: Literal["mouse_down"] = "mouse_down"
    at: ClientPoint
    button: MouseButton = MouseButton.LEFT


class MouseUp(ContractModel):
    """Release a held button, after moving to `at` if given (otherwise where the cursor is)."""

    action_type: Literal["mouse_up"] = "mouse_up"
    at: ClientPoint | None = None
    button: MouseButton = MouseButton.LEFT


class MouseHold(ContractModel):
    """Move to a point, press a button there and release it after `duration_ms`."""

    action_type: Literal["mouse_hold"] = "mouse_hold"
    at: ClientPoint
    button: MouseButton = MouseButton.LEFT
    duration_ms: HoldMs


class MouseDrag(ContractModel):
    """Press at `start`, move in a straight line to `end` over `duration_ms`, release there.

    The path is evenly timed and deterministic: no random jitter (ADR 0001)."""

    action_type: Literal["mouse_drag"] = "mouse_drag"
    start: ClientPoint
    end: ClientPoint
    button: MouseButton = MouseButton.LEFT
    duration_ms: Annotated[int, Field(ge=0, le=MAX_DRAG_MS)] = 200


class MouseWheel(ContractModel):
    """Move to a point and turn the wheel; positive `clicks` scroll up (or right if horizontal)."""

    action_type: Literal["mouse_wheel"] = "mouse_wheel"
    at: ClientPoint
    clicks: Annotated[int, Field(ge=-MAX_WHEEL_CLICKS, le=MAX_WHEEL_CLICKS)]
    horizontal: bool = False

    @model_validator(mode="after")
    def _turns(self) -> Self:
        if self.clicks == 0:
            raise ValueError("a wheel action must turn at least one notch")
        return self


class KeyTap(Key):
    """Press and release one key."""

    action_type: Literal["key_tap"] = "key_tap"


class KeyDown(Key):
    """Press one key, leaving it held until a `KeyUp`."""

    action_type: Literal["key_down"] = "key_down"


class KeyUp(Key):
    """Release one held key."""

    action_type: Literal["key_up"] = "key_up"


class KeyHold(Key):
    """Press one key and release it after `duration_ms`."""

    action_type: Literal["key_hold"] = "key_hold"
    duration_ms: HoldMs


class KeyChord(ContractModel):
    """Press `keys` in order, then release them in reverse order (e.g. Ctrl, Shift, S)."""

    action_type: Literal["key_chord"] = "key_chord"
    keys: Annotated[tuple[Key, ...], Field(min_length=2, max_length=4)]

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("a chord cannot press the same key twice")
        return self


type StepAction = Annotated[
    MouseMove
    | MouseClick
    | MouseDown
    | MouseUp
    | MouseHold
    | MouseDrag
    | MouseWheel
    | KeyTap
    | KeyDown
    | KeyUp
    | KeyHold
    | KeyChord,
    Field(discriminator="action_type"),
]
"""One basic action; also one step of a timed sequence."""


class TimedStep(ContractModel):
    """One step of a timed sequence: an action that starts `at_ms` after the sequence starts."""

    at_ms: Annotated[int, Field(ge=0, le=MAX_SEQUENCE_MS)]
    action: StepAction


class ActionSequence(ContractModel):
    """Several steps submitted at once and executed locally at millisecond times (ADR 0004)."""

    action_type: Literal["sequence"] = "sequence"
    steps: Annotated[tuple[TimedStep, ...], Field(min_length=1, max_length=MAX_SEQUENCE_STEPS)]

    @model_validator(mode="after")
    def _in_order(self) -> Self:
        times = [step.at_ms for step in self.steps]
        if times != sorted(times):
            raise ValueError("sequence steps must be ordered by at_ms")
        return self


type Action = Annotated[
    MouseMove
    | MouseClick
    | MouseDown
    | MouseUp
    | MouseHold
    | MouseDrag
    | MouseWheel
    | KeyTap
    | KeyDown
    | KeyUp
    | KeyHold
    | KeyChord
    | ActionSequence,
    Field(discriminator="action_type"),
]
"""Anything an intent can ask for: one basic action or a timed sequence of them."""


class ActionIntent(ContractModel):
    """A typed request to act. Policies and Claude emit intents; only agl_io executes them."""

    record_type: Literal["action_intent"] = "action_intent"
    schema_version: CompatibleVersion = SCHEMA_VERSION
    intent_id: Identifier
    ts: Timestamp
    """When the intent was issued."""
    issuer: Issuer
    based_on: FrameRef
    """The frame the decision was based on; the input layer rejects it if that frame is stale."""
    action: Action


class Actor(StrEnum):
    """Who caused something the input audit records."""

    AGENT = "agent"
    CLAUDE = "claude"
    USER = "user"
    """The person at the keyboard: emergency stop key, human input, revoking the lease."""
    SYSTEM = "system"
    """The input layer itself: expiry, watchdog, shutdown."""


class AuditKind(StrEnum):
    """What an input audit record is about."""

    ACTION = "action"
    LEASE = "lease"
    EMERGENCY_STOP = "emergency_stop"
    HUMAN_INPUT = "human_input"
    RELEASE = "release"
    """Held keys or buttons released by the input layer (stop, abort, watchdog)."""
    FOCUS = "focus"
    """Bringing the game window to the foreground (Issue #39); `detail` names the method."""


class AuditOutcome(StrEnum):
    EXECUTED = "executed"
    REJECTED = "rejected"
    """Refused before anything was sent."""
    ABORTED = "aborted"
    """Stopped part-way; held keys and buttons were released."""
    GRANTED = "granted"
    DENIED = "denied"
    RELEASED = "released"
    REVOKED = "revoked"
    EXPIRED = "expired"
    TRIPPED = "tripped"
    CLEARED = "cleared"
    PAUSED = "paused"
    FAILED = "failed"
    """Tried and did not take effect: Windows kept another window in the foreground (`focus`), or
    did not accept a key-up (`release`, Issue #165; before that such a record said `released`
    with "failed to release" in `detail`)."""


class InputAudit(ContractModel):
    """One line of the append-only input audit log (ADR 0004, Issue #6 criterion 6)."""

    record_type: Literal["input_audit"] = "input_audit"
    schema_version: CompatibleVersion = SCHEMA_VERSION
    audit_id: Identifier
    ts: Timestamp
    kind: AuditKind
    outcome: AuditOutcome
    actor: Actor
    intent: ActionIntent | None = None
    """The request, for `AuditKind.ACTION`; it names the issuer and the frame it was based on."""
    before: FrameRef | None = None
    """The newest frame when execution started."""
    after: FrameRef | None = None
    """The first frame captured after execution ended, if one arrived in time."""
    steps_done: NonNegativeInt | None = None
    """How many steps of the action ran, for executed and aborted actions."""
    reason: Identifier | None = None
    """Machine-readable cause of a rejection, abort, denial or release, e.g. "rate_limited"."""
    detail: str = ""
    """Human-readable explanation."""
    pid: Annotated[int, Field(ge=1)] | None = None
    """The process whose input controller wrote the record (Issue #29); absent before version 7.

    One controller per machine at a time (ADR 0013), so with `actor` and the intent's issuer it
    says which program and which party caused the record."""
