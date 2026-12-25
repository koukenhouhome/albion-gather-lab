"""What the health bars and the portraits say about a fight (Issues #134 and #135).

A `HudReading` is one look at the player's and the target's frames in the top left corner: the
numbers on the bars, the target's level, and whether the player is in a fight. A `HitEvent` is one
loss of the player's health, told from several looks. An `AvatarBaseline` describes one saved
picture of the player's portrait outside a fight. The workbench makes them about 20 times a second
from the newest frame and keeps the last ones in memory; its archive stores what it
needs of them (#127).
"""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from agl_contracts._model import ContractModel, Identifier, NonNegativeInt, PositiveInt
from agl_contracts.clock import Timestamp
from agl_contracts.records import SCHEMA_VERSION, CompatibleVersionSince7, FrameRef
from agl_contracts.state import Confidence


class Situation(StrEnum):
    """What the player is up to with a creature (Issue #134)."""

    NO_TARGET = "no_target"
    SELECTED = "selected"
    """A target frame is up, but nobody has struck: no glow round the player's portrait."""
    FIGHTING = "fighting"
    """The orange glow is round the player's portrait, with a target frame or without one."""


class GaugeProblem(StrEnum):
    """Why the numbers on a bar are unknown."""

    NOT_READ = "not_read"
    """No figures were found, e.g. the bar is covered or fading in."""
    BAD_FORMAT = "bad_format"
    """The figures are not `current/maximum`, e.g. the slash was missed."""
    OFF_CENTRE = "off_centre"
    """The game centres the text on the bar; this one is not, so a figure at one end is missing."""
    HOLE = "hole"
    """Two figures are further apart than the font puts them, so one between them is missing."""
    OVER_MAXIMUM = "over_maximum"
    BAR_DISAGREES = "bar_disagrees"
    """The share of the bar that is filled is far from current / maximum."""
    NEW_MAXIMUM = "new_maximum"
    """The maximum differs from the last one and has not been seen often enough to be believed."""


class Gauge(ContractModel):
    """The numbers on one bar: `current/maximum`, or why they are unknown. Never a guess."""

    current: NonNegativeInt | None = None
    maximum: NonNegativeInt | None = None
    """0 for a bar a creature does not have, e.g. a groundhog's energy."""
    confidence: Confidence
    """How alike the worst figure is to its glyph; 0 when unknown."""
    problem: GaugeProblem | None = None
    """Why the numbers are unknown; None when they are known."""
    text: str = ""
    """What was read off the bar, for diagnosis, e.g. "62543" when the slash was missed."""

    @model_validator(mode="after")
    def _known_or_not(self) -> Self:
        if self.problem is None:
            if self.current is None or self.maximum is None:
                raise ValueError("a known gauge has both numbers")
            if self.current > self.maximum:
                raise ValueError("current cannot be above maximum")
        elif self.current is not None or self.maximum is not None or self.confidence != 0.0:
            raise ValueError("an unknown gauge has no numbers and no confidence")
        return self

    @property
    def known(self) -> bool:
        return self.problem is None


class TargetReading(ContractModel):
    """The target frame next to the player's: its bars and its level."""

    hp: Gauge
    mp: Gauge
    level: PositiveInt | None
    """The Roman numeral on the target's portrait; None when it is not one of the known ones."""
    level_confidence: Confidence

    @model_validator(mode="after")
    def _level_or_not(self) -> Self:
        if self.level is None and self.level_confidence != 0.0:
            raise ValueError("an unknown level has no confidence")
        return self


class HudReading(ContractModel):
    """One look at the player's and the target's frames (Issues #134 and #135)."""

    record_type: Literal["hud_reading"] = "hud_reading"
    schema_version: CompatibleVersionSince7 = SCHEMA_VERSION
    ts: Timestamp
    """When the frame was captured."""
    frame: FrameRef
    """The frame everything below was read from."""
    detector: Identifier
    version: Identifier
    """Which code read it; goes up when a region, a glyph or a threshold changes."""
    situation: Situation | None
    """None while the player's own frame is not up (loading, a map, another client size)."""
    glow: Confidence = 0.0
    """The share of the ring round the player's portrait that is orange in this frame."""
    glow_at: Timestamp | None = None
    """The last look that saw the glow. The situation drops out of `fighting` with the first look
    without it; how long to wait before believing the fight is over is the reader's rule (#140)."""
    redness: Annotated[float, Field(ge=-255.0, le=255.0)] = 0.0
    """The mean of R - (G + B) / 2 in the middle of the player's portrait."""
    flash: bool | None = None
    """The portrait is red from a hit, compared with the avatar's baseline; None without one, and in
    the moment after the HUD came up."""
    hp: Gauge | None = None
    mp: Gauge | None = None
    target: TargetReading | None = None
    """None when no target frame is up."""
    read_ms: Annotated[float, Field(ge=0.0)] = 0.0
    """How long reading the frame took."""

    @model_validator(mode="after")
    def _only_with_the_hud(self) -> Self:
        shown = self.situation is not None
        if (self.hp is not None) != shown or (self.mp is not None) != shown:
            raise ValueError("the player's bars are read exactly while the HUD is up")
        if self.target is not None and not shown:
            raise ValueError("a target needs the HUD")
        if self.situation is Situation.SELECTED and self.target is None:
            raise ValueError("selected needs a target frame")
        if self.situation is Situation.NO_TARGET and self.target is not None:
            raise ValueError("no_target cannot have a target frame")
        return self


class HitEvent(ContractModel):
    """The player lost health (Issue #134): one event per loss.

    Two hits between two looks are one event with the sum. An event may be sent again with the same
    `hit_id` when a later look adds to it (the portrait turns red a moment after the number falls,
    or a number that could not be read becomes readable); the later one replaces the earlier."""

    record_type: Literal["hit"] = "hit"
    schema_version: CompatibleVersionSince7 = SCHEMA_VERSION
    hit_id: Identifier
    revision: NonNegativeInt = 0
    ts: Timestamp
    """When the frame that showed the loss was captured."""
    frame: FrameRef
    """The first frame that showed it."""
    before_frame: FrameRef | None
    """The last frame with the health before it; None when no number had been read yet."""
    hp_before: NonNegativeInt | None
    hp_after: NonNegativeInt | None
    maximum: PositiveInt | None
    damage: PositiveInt | None
    """None when only the red portrait was seen and the numbers could not be compared."""
    flash: bool | None
    """Whether the portrait turned red with it; None without an avatar baseline."""
    target_shown: bool
    target_hp: Gauge | None
    """The target's health in the same frame; None without a target frame."""
    confidence: Confidence

    @model_validator(mode="after")
    def _adds_up(self) -> Self:
        if self.damage is None:
            if not self.flash:
                raise ValueError("a hit without a number needs the red portrait")
        elif self.hp_before is None or self.hp_after is None or self.maximum is None:
            raise ValueError("a hit with a number needs the health before and after")
        elif self.hp_before - self.hp_after != self.damage:
            raise ValueError("damage must be the health before minus the health after")
        elif self.before_frame is None:
            raise ValueError("a hit with a number names the frame before it")
        if (self.target_hp is not None) != self.target_shown:
            raise ValueError("the target's health is given exactly with a target frame")
        return self


class AvatarBaseline(ContractModel):
    """A saved picture of the player's portrait outside a fight (Issue #134, decision 2).

    A changed avatar gives a new baseline; the old ones are kept and used again when the player
    changes back."""

    record_type: Literal["avatar_baseline"] = "avatar_baseline"
    schema_version: CompatibleVersionSince7 = SCHEMA_VERSION
    baseline_id: Identifier
    """`<run_id>-f<frame_id>` of the frame it was cut from."""
    run_id: Identifier
    ts: Timestamp
    frame: FrameRef
    taken_at: AwareDatetime
    """Wall-clock time with its UTC offset; `ts` is only comparable within one boot."""
    last_seen_at: AwareDatetime
    """Wall-clock time the portrait was last seen to match it."""
    redness: float
    """The portrait's `HudReading.redness` at rest, which a hit is compared with."""
