"""What the counterattack rules would do in a fight, and what the player did (Issue #139).

Shadow mode only: the rules write down what they would do and nothing is sent, so these records are
no `DecisionRecord`s. They have no `intent_id`, live in files of their own, and the reconciliation
of the decision log with the input audit log never sees them.
"""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from agl_contracts._model import ContractModel, Identifier, PositiveInt
from agl_contracts.combat import HudReading
from agl_contracts.records import SCHEMA_VERSION, CompatibleVersionSince7, FrameRef
from agl_contracts.state import MAX_REASON_CHARS


class FightKey(StrEnum):
    """The keys the counterattack rules know."""

    SKILL_Q = "q"
    SKILL_W = "w"
    """Goes where the player clicks next."""
    SKILL_E = "e"
    SKILL_R = "r"
    """The armour's."""
    SKILL_D = "d"
    """The helmet's."""
    SKILL_F = "f"
    """The boots'."""
    SPACE = "space"
    """The basic attack."""
    CANCEL = "esc"
    """No attack: ends the choosing of a target for a skill."""


class TargetStanding(StrEnum):
    """What the monster archive (#127) says about the target."""

    CONFIRMED = "confirmed"
    """A known creature that may be fought."""
    CANDIDATE = "candidate"
    """Seen before, but not confirmed yet: not to be fought."""
    UNKNOWN = "unknown"
    """Not recognised, or not yet: its name takes a moment to read."""


class FightDecision(ContractModel):
    """One thing the rules would do. Nothing was sent."""

    record_type: Literal["fight_decision"] = "fight_decision"
    schema_version: CompatibleVersionSince7 = SCHEMA_VERSION
    run_id: Identifier
    """Which workbench run, or which recording when replayed: frame ids are unique only in it."""
    fight: PositiveInt
    """Which fight of the run, counted from 1."""
    captured_at: AwareDatetime
    """Wall-clock time of the look, with its UTC offset."""
    rule: Identifier
    """The rule's name, which `reason` starts with."""
    key: FightKey | None
    """The key the rules would press; None for everything but an attack."""
    stops: bool = False
    """The rules would stop here and hand back to the user."""
    reason: Annotated[str, Field(min_length=1, max_length=MAX_REASON_CHARS)]
    standing: TargetStanding | None
    """What the archive says about the target; None without a target frame."""
    target_name: str | None = None
    q_ready: bool | None
    """Whether the Q icon shows it can be used; None when that could not be told."""
    reading: HudReading
    """A full copy of what it was decided on: the health on both sides and the frame."""

    @model_validator(mode="after")
    def _one_thing(self) -> Self:
        if self.stops and self.key is not None:
            raise ValueError("a decision to stop presses nothing")
        if (self.standing is None) != (self.reading.target is None):
            raise ValueError("a standing goes with a target frame, and only with one")
        return self


class FightActKind(StrEnum):
    """What the player did, told from the bars."""

    SKILL = "skill"
    """The player's energy fell: some skill was used. Which one cannot be told."""
    TARGET_HURT = "target_hurt"
    """The target's health fell: a basic attack, a skill's effect or burning."""


class FightAct(ContractModel):
    """Something the player did in a fight, inferred from two looks (never from the keyboard)."""

    record_type: Literal["fight_act"] = "fight_act"
    schema_version: CompatibleVersionSince7 = SCHEMA_VERSION
    run_id: Identifier
    fight: PositiveInt
    captured_at: AwareDatetime
    kind: FightActKind
    amount: PositiveInt
    """How much energy or health is gone, net of what came back in between."""
    before_frame: FrameRef
    """The last look with the number before it."""
    reading: HudReading
    """The look that showed it."""
