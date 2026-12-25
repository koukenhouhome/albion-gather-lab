"""What the input tools take and return (Issue #27, decision 1).

The mouse actions are the contract models themselves (`agl_contracts`), so the tools and the
input layer cannot drift apart. The key actions differ in one way: Claude may name a key (`w`,
`space`, `f1`) instead of giving its scan code; `to_step_action` turns them into contract models.
Everything is checked again by the contracts and then by the input layer.

The contract models are strict: they take the JSON forms of values (an enum as its string) only
when validating JSON. Tool arguments are JSON that the MCP server has already parsed, so
`ActionArg` and `StepsArg` validate them as JSON again, keeping the contracts' rules.
"""

import json
from typing import Annotated, Any, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainValidator,
    TypeAdapter,
    model_validator,
)

from agl_contracts import (
    MAX_HOLD_MS,
    MAX_SEQUENCE_MS,
    MAX_SEQUENCE_STEPS,
    ActionSequence,
    AuditOutcome,
    DecisionKind,
    Key,
    KeyChord,
    KeyDown,
    KeyHold,
    KeyTap,
    KeyUp,
    MouseClick,
    MouseDown,
    MouseDrag,
    MouseHold,
    MouseMove,
    MouseUp,
    MouseWheel,
    StepAction,
    TimedStep,
)
from agl_io.input import Reason
from agl_workbench.change import ChangeSummary
from agl_workbench.keys import KeyName, key_named
from agl_workbench.status import InputStatus

MAX_OBSERVE_MS: Final = 5_000
DEFAULT_OBSERVE_MS: Final = 300


class _Model(BaseModel):
    """Strict like the contracts: `true` is not scan code 1, `false` is not 0 ms."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class KeyRef(_Model):
    """A key by name, or by scan code (set 1) for keys the name table does not have."""

    key: KeyName | None = None
    scan_code: Annotated[int, Field(ge=1, le=0xFF)] | None = None
    extended: bool = False
    """Only with `scan_code`: send it with the E0 prefix. Names already know it."""

    @model_validator(mode="after")
    def _one_way(self) -> Self:
        if (self.key is None) == (self.scan_code is None):
            raise ValueError("give either key (a name) or scan_code, not both and not neither")
        if self.key is not None and self.extended:
            raise ValueError("extended goes with scan_code; a key name already knows it")
        return self

    def to_key(self) -> Key:
        if self.key is not None:
            return key_named(self.key)
        assert self.scan_code is not None  # the validator guarantees it
        return Key(scan_code=self.scan_code, extended=self.extended)


class KeyTapTool(KeyRef):
    """Press and release one key."""

    action_type: Literal["key_tap"] = "key_tap"


class KeyDownTool(KeyRef):
    """Press one key and leave it held until a key_up (at most 10 s, then it is released)."""

    action_type: Literal["key_down"] = "key_down"


class KeyUpTool(KeyRef):
    """Release one held key."""

    action_type: Literal["key_up"] = "key_up"


class KeyHoldTool(KeyRef):
    """Press one key and release it after duration_ms."""

    action_type: Literal["key_hold"] = "key_hold"
    duration_ms: Annotated[int, Field(ge=1, le=MAX_HOLD_MS)]


class KeyChordTool(_Model):
    """Press the keys in order, release them in reverse (e.g. ctrl, shift, s)."""

    action_type: Literal["key_chord"] = "key_chord"
    keys: Annotated[tuple[KeyRef, ...], Field(min_length=2, max_length=4)]


type ToolAction = Annotated[
    MouseMove
    | MouseClick
    | MouseDown
    | MouseUp
    | MouseHold
    | MouseDrag
    | MouseWheel
    | KeyTapTool
    | KeyDownTool
    | KeyUpTool
    | KeyHoldTool
    | KeyChordTool,
    Field(discriminator="action_type"),
]
"""One basic action as the tools take it. Points are client-area pixels, as in screenshots."""


class ToolStep(_Model):
    """One step of a timed sequence: `action` starts `at_ms` after the sequence starts."""

    at_ms: Annotated[int, Field(ge=0, le=MAX_SEQUENCE_MS)]
    action: ToolAction


type _Steps = Annotated[list[ToolStep], Field(min_length=1, max_length=MAX_SEQUENCE_STEPS)]
_ACTION: Final = TypeAdapter[ToolAction](ToolAction)
_STEPS: Final = TypeAdapter[_Steps](_Steps)


def _as_json[T](adapter: TypeAdapter[T], value: Any) -> T:
    """Validate parsed JSON (dicts, lists, strings, numbers) as the JSON it came from.

    A string is taken as the JSON text itself: clients sometimes send an object argument
    encoded as a string."""
    return adapter.validate_json(value if isinstance(value, str) else json.dumps(value))


type ActionArg = Annotated[
    ToolAction,
    PlainValidator(lambda value: _as_json(_ACTION, value), json_schema_input_type=ToolAction),
]
type StepsArg = Annotated[
    list[ToolStep],
    PlainValidator(lambda value: _as_json(_STEPS, value), json_schema_input_type=_Steps),
]


def to_step_action(action: ToolAction) -> StepAction:
    """The contract model of a tool action."""
    match action:
        case KeyTapTool():
            key = action.to_key()
            return KeyTap(scan_code=key.scan_code, extended=key.extended)
        case KeyDownTool():
            key = action.to_key()
            return KeyDown(scan_code=key.scan_code, extended=key.extended)
        case KeyUpTool():
            key = action.to_key()
            return KeyUp(scan_code=key.scan_code, extended=key.extended)
        case KeyHoldTool():
            key = action.to_key()
            return KeyHold(
                scan_code=key.scan_code, extended=key.extended, duration_ms=action.duration_ms
            )
        case KeyChordTool():
            return KeyChord(keys=tuple(ref.to_key() for ref in action.keys))
        case _:
            return action


def to_sequence(steps: list[ToolStep]) -> ActionSequence:
    """The contract model of a timed sequence; raises `ValueError` (pydantic) if it is invalid."""
    return ActionSequence(
        steps=tuple(
            TimedStep(at_ms=step.at_ms, action=to_step_action(step.action)) for step in steps
        )
    )


_HINTS: Final[dict[str, str]] = {
    Reason.NO_LEASE: "Call acquire_input first. If you had a lease, the user's input, the "
    "emergency stop or its expiry ended it: stop and ask the user before taking it again.",
    Reason.ISSUER_MISMATCH: "Call acquire_input.",
    Reason.EMERGENCY_STOP: "The emergency stop is on. The user clears it with the physical "
    "Pause key; get_status says (input.clear_stop_with) whether the clear_stop command may clear "
    "it with the user's consent instead. Stop and ask the user; never clear it without their "
    "consent in this session.",
    Reason.MONITOR_DOWN: "The input hooks are not running; tell the user.",
    Reason.AUDIT_UNAVAILABLE: "The input audit log cannot be written (get_status: "
    "input.audit_problem), so no lease and no input until it can. Stop and tell the user the "
    "detail; never edit, move or delete audit files yourself. The user fixes it as "
    "docs/WORKBENCH.md (troubleshooting, audit_unavailable) says and restarts the workbench.",
    Reason.RELEASE_PENDING: "A key or mouse button is still down because Windows did not "
    "accept its release (get_status: input.pending_release). The workbench keeps trying; after "
    "10 s it trips the emergency stop. Tell the user which one: pressing it "
    "once themselves lets it go.",
    Reason.HUMAN_INPUT: "The user is using the mouse or keyboard: stop and ask the user.",
    Reason.GAME_NOT_FOUND: "The game is not running; ask the user to start it.",
    Reason.GAME_NOT_FOREGROUND: "The workbench tries to bring the game to the front before "
    "every act; if this still happens, Windows refused (see focus): ask the user to click the "
    "game window once.",
    Reason.FOCUS_FAILED: "Windows kept another window in front: ask the user to click the game "
    "window once.",
    Reason.FOCUS_UNAVAILABLE: "This workbench cannot focus windows; ask the user to click the "
    "game window once.",
    Reason.GAME_MINIMIZED: "Ask the user to restore the game window.",
    Reason.OUTSIDE_CLIENT_AREA: "Points are client-area pixels: (0, 0) is the top-left of the "
    "game picture; check get_status for its size.",
    Reason.FRAME_UNKNOWN: "The snapshot's frame is no longer kept (newer screenshots or snapshots"
    " pushed it out, or the game window changed); call get_state and decide again.",
    Reason.FRAME_STALE: "Call get_state and decide again.",
    Reason.NO_FRESH_FRAME: "Capture has no fresh frame; check get_status.",
    Reason.FRAME_SIZE_CHANGED: "The game window changed size; call get_state again.",
    Reason.TARGET_CHANGED: "The picture at the target changed since that frame; call get_state "
    "and decide again.",
    Reason.SITUATION_CHANGED: "The reason for the action was gone when it was about to be sent.",
    Reason.RATE_LIMITED: "Too many actions: wait a second or two. A sequence costs one token per "
    "step and at most 20 are available, so split a longer one into several calls.",
    Reason.HARD_RATE_LIMIT: "More than 30 actions in one second; spread the steps out.",
    Reason.HOTKEY_RESERVED: "Pause is the emergency stop key and cannot be sent.",
    Reason.NOT_HELD: "Release only what is held: press it first, in this or an earlier call.",
    Reason.HOLD_TOO_LONG: "Nothing may stay held longer than 10 s.",
    Reason.BUSY: "Another input call is still running; wait for it.",
    Reason.ENGAGED: "The workbench saw a target plate or the glow of a fight round the player's "
    "portrait (attacked, or a target selected) and took the lease back. Do not take it again: "
    "record a hand_back decision and hand over to the user.",
    Reason.GUARD_ERROR: "The workbench's engaged check failed, so it took the lease back. Do not "
    "take it again: hand over to the user and tell them the detail.",
    Reason.GUARD_BLIND: "The workbench had no fresh frame to check for a target, so it took the "
    "lease back. Check get_status (capture, window); hand over to the user if it stays so.",
}


def hint_for(reason: str | None) -> str | None:
    """What Claude should do about a refusal, if there is advice."""
    return None if reason is None else _HINTS.get(reason)


class FocusReport(_Model):
    """What bringing the game to the foreground did (Issue #39)."""

    outcome: Literal[
        AuditOutcome.EXECUTED, AuditOutcome.REJECTED, AuditOutcome.FAILED, AuditOutcome.ABORTED
    ]
    """executed (the game is in front); rejected (nothing tried); failed (Windows kept another
    window in front); aborted (the lease or the stop ended it part-way)."""
    reason: str | None
    detail: str
    """Each way tried and what came of it; the same text as in the audit log."""
    hint: str | None
    method: str | None
    """`set_foreground_window` or `attach_thread_input`; None if it was in front already."""
    tried: list[str]


class FocusToolResult(FocusReport):
    """The `focus_game` tool's answer."""

    input: InputStatus


class ActResult(_Model):
    """What an input tool did, and what the picture did afterwards."""

    outcome: Literal[AuditOutcome.EXECUTED, AuditOutcome.REJECTED, AuditOutcome.ABORTED]
    """executed; rejected (nothing was sent); aborted (stopped part-way, all released)."""
    reason: str | None
    """Why it was rejected or aborted, e.g. "no_lease"; the same word as in the audit log."""
    detail: str
    hint: str | None
    """What to do about the refusal."""
    intent_id: str
    """The id of this request in the audit log, and of its decision record."""
    decision_id: str
    snapshot_id: str
    based_on_frame: int
    """The snapshot's frame, which the input layer compared the picture against."""
    steps_done: int
    before_frame: int | None
    """The newest frame when the call arrived; changes are counted from it."""
    after_frame: int | None
    """The newest frame once observe_after_ms had passed after the action."""
    change: ChangeSummary | None
    """Where the picture changed from before_frame to after_frame (client-area pixels)."""
    change_note: str | None
    """Why there is no change summary."""
    frames_saved: bool
    """Whether the snapshot's frame is on disk for later checks (Issue #55)."""
    frames_note: str | None
    """Why it is not; the input ran anyway. Tell the user."""
    focus: FocusReport | None = None
    """The game was not in the foreground, so the workbench tried to bring it there before the
    action (Issue #39); None when it was in front already or no lease was held."""
    input: InputStatus


class DecisionReceipt(_Model):
    """A decision without input, as recorded."""

    decision_id: str
    kind: DecisionKind
    snapshot_id: str
    run_id: str
    frames_saved: bool
    """Whether the snapshot's frame and the cited frames are on disk (Issue #55). Always true
    for node_done, which is refused when they cannot be saved."""
    frames_note: str | None
    """Why they are not, or (node_done) why the clip is thin; the decision was recorded anyway.
    Tell the user."""
    clip_dir: str | None = None
    """node_done only: the directory with the clip around the decision."""
    clip_frames_before: int | None = None
    """node_done only: clip frames up to the decision; 0 is explained in frames_note."""
    clip_frames_after: int | None = None
    """node_done only: clip frames after the decision; 0 is explained in frames_note."""
