"""State snapshots and decision records (ADR 0012, decisions 1 and 6; Issue #44).

A `StateSnapshot` is what the screen-state tree concluded at one moment: the path from the root
layer down to where it stopped, every detection element it measured, and the observations.
A `DecisionRecord` is what the decider (Claude during development, the rule agent from v0.2) made
of a snapshot, and why. Records with input carry the `intent_id` of the input request, so they
match the input audit log one to one.
"""

from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import Field, JsonValue, model_validator

from agl_contracts._model import ContractModel, Identifier, PositiveInt
from agl_contracts.clock import Timestamp
from agl_contracts.records import SCHEMA_VERSION, CompatibleVersionSince4, FrameRef, Issuer

type Confidence = Annotated[float, Field(ge=0.0, le=1.0)]
"""A confidence between 0 and 1."""

MAX_DECISION_CHARS: Final = 80
"""A decision is a short label, e.g. "click the tin ore node"."""
MAX_REASON_CHARS: Final = 1000
"""A reason is one to three sentences."""


class Source(ContractModel):
    """Where a measured value came from."""

    detector: Identifier
    """Which detector measured it, e.g. "window_probe" or "tin_ore_v2"."""
    version: Identifier
    """The detector's version, so a changed detector is visible in old records."""
    frame: FrameRef | None = None
    """The frame it was measured in; None for measurements that need no picture."""


class ElementResult(ContractModel):
    """One detection element measured for one candidate state."""

    state: Identifier
    """The state the element belongs to."""
    name: Identifier
    value: JsonValue
    """What it measured, as finite JSON."""
    confidence: Confidence
    passed: bool
    """Whether the value met the element's threshold."""
    required: bool = True
    """Required elements must all pass for the state to hold; the others only inform."""
    source: Source


class LayerResult(ContractModel):
    """What one layer of the tree concluded."""

    layer: Identifier
    """Which question the layer answers, e.g. "window"."""
    matched: tuple[Identifier, ...]
    """The states of this layer that held. Exactly one means the layer is decided."""
    state: Identifier | None
    """The state the tree went into, or None when the layer is unknown (none or several held)."""
    confidence: Confidence | None
    """The state's confidence; None when the layer is unknown."""

    @model_validator(mode="after")
    def _decided_once(self) -> Self:
        if len(self.matched) == 1:
            if self.state != self.matched[0] or self.confidence is None:
                raise ValueError("a layer with one matching state is decided: state and confidence")
        elif self.state is not None or self.confidence is not None:
            raise ValueError("a layer with none or several matching states is unknown")
        return self

    @property
    def unknown(self) -> bool:
        return self.state is None


class Observation(ContractModel):
    """Something on the screen that can occur several times at once, e.g. one ore node."""

    name: Identifier
    value: JsonValue
    confidence: Confidence
    source: Source


class StateSnapshot(ContractModel):
    """One run of the screen-state tree (ADR 0012, decision 1)."""

    record_type: Literal["state_snapshot"] = "state_snapshot"
    schema_version: CompatibleVersionSince4 = SCHEMA_VERSION
    snapshot_id: Identifier
    """`<run_id>/<n>`, n counting up from 0 within the run, so an id from an earlier run of the
    workbench never names a snapshot of a later one (Codex review of #44)."""
    run_id: Identifier
    """Which workbench run took it: frame ids are unique only within a run."""
    ts: Timestamp
    tree_version: PositiveInt
    """The state tree's definition version; it goes up whenever the definition changes."""
    frame: FrameRef | None
    """The frame the tree looked at. None when the window layer had no picture to give."""
    path: Annotated[tuple[LayerResult, ...], Field(min_length=1)]
    """From the root layer down; only the last layer may be unknown."""
    elements: tuple[ElementResult, ...]
    observations: tuple[Observation, ...] = ()

    @model_validator(mode="after")
    def _unknown_ends_the_path(self) -> Self:
        if not self.snapshot_id.startswith(f"{self.run_id}/"):
            raise ValueError("snapshot_id must start with its run_id and a slash")
        if any(layer.unknown for layer in self.path[:-1]):
            raise ValueError("the tree stops at an unknown layer: only the last may be unknown")
        return self

    @property
    def states(self) -> tuple[str, ...]:
        """The decided states from the root down, e.g. ("visible",)."""
        return tuple(layer.state for layer in self.path if layer.state is not None)


class DecisionKind(StrEnum):
    """What kind of decision it was (ADR 0012, decision 6)."""

    INPUT = "input"
    """Send input: an `act` or `act_sequence` call."""
    WAIT = "wait"
    NODE_DONE = "node_done"
    """The resource node is used up; a judgement across frames, so it names them."""
    HAND_BACK = "hand_back"
    """Give control back to the user."""
    GIVE_UP = "give_up"
    """Abandon the current target."""


class DecisionRecord(ContractModel):
    """Snapshot -> decision -> reason, for one decision (ADR 0012, decision 6)."""

    record_type: Literal["decision"] = "decision"
    schema_version: CompatibleVersionSince4 = SCHEMA_VERSION
    decision_id: Identifier
    ts: Timestamp
    decider: Issuer
    """Claude during development, the rule agent from v0.2."""
    kind: DecisionKind
    intent_id: Identifier | None = None
    """The input request's id in the audit log; set exactly for `DecisionKind.INPUT`."""
    snapshot: StateSnapshot
    """A full copy, so the record can be read on its own."""
    decision: Annotated[str, Field(min_length=1, max_length=MAX_DECISION_CHARS)]
    """A short label, e.g. "click the tin ore node"."""
    reason: Annotated[str, Field(min_length=1, max_length=MAX_REASON_CHARS)]
    """Why: one to three sentences from Claude, the rule's name from the agent."""
    expect: Annotated[str, Field(max_length=MAX_REASON_CHARS)] | None = None
    """What should be seen afterwards, to check the outcome against."""
    frames: tuple[FrameRef, ...] = ()
    """Frames the decision cites, in the snapshot's run; `NODE_DONE` needs at least one."""

    @model_validator(mode="after")
    def _kind_rules(self) -> Self:
        if (self.kind is DecisionKind.INPUT) != (self.intent_id is not None):
            raise ValueError("an input decision has an intent_id, and only an input decision")
        if self.kind is DecisionKind.INPUT and self.snapshot.frame is None:
            raise ValueError("input needs a snapshot with a frame to base it on")
        if self.kind is DecisionKind.NODE_DONE and not self.frames:
            raise ValueError("node_done must name the frames it was judged from")
        return self
