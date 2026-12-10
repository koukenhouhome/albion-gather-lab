"""Records exchanged between capture (#5), input (#6), the workbench (#7) and the agent.

Every record carries `record_type` (which model it is) and `schema_version`, so a JSONL file
can mix record types and still be read back into the right models (`agl_contracts.jsonl`).
"""

from enum import StrEnum
from typing import Annotated, Final, Literal

from pydantic import Field, JsonValue

from agl_contracts._model import ContractModel, Identifier, NonNegativeInt, PositiveInt
from agl_contracts.clock import Timestamp
from agl_contracts.coords import ClientPoint

SCHEMA_VERSION: Final = 1
"""Bump when a record changes incompatibly; readers reject versions they do not know."""


class FrameRef(ContractModel):
    """Names one captured frame, e.g. the frame a decision was based on."""

    frame_id: NonNegativeInt


class FrameMeta(ContractModel):
    """Metadata of one captured frame. The pixels stay in agl_io; they are not a JSON contract."""

    record_type: Literal["frame"] = "frame"
    schema_version: Literal[1] = SCHEMA_VERSION
    frame_id: NonNegativeInt
    """Increases by at least one per captured frame within a session; gaps mean dropped frames."""
    ts: Timestamp
    """When the frame was captured."""
    source: Identifier
    """Which capture backend produced it, e.g. "wgc", "dxcam" or "fake"."""
    width: PositiveInt
    height: PositiveInt

    @property
    def ref(self) -> FrameRef:
        """A reference to this frame."""
        return FrameRef(frame_id=self.frame_id)


class Event(ContractModel):
    """Something that happened, for the event stream and the recordings (ADR 0005)."""

    record_type: Literal["event"] = "event"
    schema_version: Literal[1] = SCHEMA_VERSION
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


class MouseMove(ContractModel):
    """Move the cursor to a point in the game window's client area."""

    action_type: Literal["mouse_move"] = "mouse_move"
    to: ClientPoint


class MouseClick(ContractModel):
    """Move to a point in the client area and click one button there."""

    action_type: Literal["mouse_click"] = "mouse_click"
    at: ClientPoint
    button: MouseButton = MouseButton.LEFT


class KeyTap(ContractModel):
    """Press and release one key, identified by its scan code (ADR 0004)."""

    action_type: Literal["key_tap"] = "key_tap"
    scan_code: Annotated[int, Field(ge=1, le=0xFF)]
    extended: bool = False
    """Set for keys sent with the E0 prefix (e.g. arrow keys, right Ctrl)."""


type Action = Annotated[MouseMove | MouseClick | KeyTap, Field(discriminator="action_type")]
"""The v0 actions. Drag, wheel, hold, chords and timed sequences arrive with #6."""


class ActionIntent(ContractModel):
    """A typed request to act. Policies and Claude emit intents; only agl_io executes them."""

    record_type: Literal["action_intent"] = "action_intent"
    schema_version: Literal[1] = SCHEMA_VERSION
    intent_id: Identifier
    ts: Timestamp
    """When the intent was issued."""
    issuer: Issuer
    based_on: FrameRef
    """The frame the decision was based on; the input layer rejects it if that frame is stale."""
    action: Action


type Record = Annotated[FrameMeta | Event | ActionIntent, Field(discriminator="record_type")]
"""Any record that can appear in a JSONL file."""
