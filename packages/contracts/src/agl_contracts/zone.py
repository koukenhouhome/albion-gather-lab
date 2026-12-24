"""Which zone the player is in, read off the line under the minimap (Issue #92).

A `ZoneReading` is what is known after one look at that line. It belongs to the world model, not to
the state tree: the tree says what kind of picture a frame is, this says where in the world it was
taken. The zone is the one the picture shows now; it is never carried over from an earlier look.
"""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from agl_contracts._model import ContractModel, Identifier
from agl_contracts.clock import Timestamp
from agl_contracts.records import SCHEMA_VERSION, CompatibleVersionSince7, FrameRef
from agl_contracts.state import Confidence

type ZoneTier = Annotated[int, Field(ge=1, le=8)]


class ZoneSource(StrEnum):
    """How the name was found."""

    PICTURE = "picture"
    """The line looks like a picture kept of that zone."""
    OCR = "ocr"
    """Read by the text recogniser, often enough that a picture of the zone is kept from now on."""


class ZoneProblem(StrEnum):
    """Why the zone is unknown."""

    NOT_SHOWN = "not_shown"
    """The line is not in the picture: loading, black, covered by a panel, another client size."""
    CONFIRMING = "confirming"
    """A known zone, but not seen in enough looks in a row yet."""
    LEARNING = "learning"
    """No kept picture fits; the name is being read until there is enough evidence for it."""
    NOT_READ = "not_read"
    """No kept picture fits, and no plausible name could be read."""
    TOO_ALIKE = "too_alike"
    """The name read is nearly that of a known zone, so it is probably that name misread."""
    NO_OCR = "no_ocr"
    """No kept picture fits, and the text recogniser cannot be used."""


class ZoneReading(ContractModel):
    """The zone as of one frame, or why it is unknown. Never a guess."""

    record_type: Literal["zone_reading"] = "zone_reading"
    schema_version: CompatibleVersionSince7 = SCHEMA_VERSION
    ts: Timestamp
    """When the frame was captured."""
    frame: FrameRef
    detector: Identifier
    version: Identifier
    """Which code read it; goes up when a region, a method or a threshold changes."""
    name: Identifier | None = None
    """As the game writes it, e.g. "Prospector's Hope"; None while unknown."""
    tier: ZoneTier | None = None
    """The Roman numeral before the name; None when it could not be read."""
    confidence: Confidence = 0.0
    """How alike the least alike part of the name is to the kept picture, or how sure the
    recogniser is of its least certain character; 0 while unknown."""
    source: ZoneSource | None = None
    problem: ZoneProblem | None = None
    """Why the zone is unknown; None when it is known."""
    text: str = ""
    """What this look alone read, for diagnosis: a name not confirmed yet, or a misreading."""

    @model_validator(mode="after")
    def _known_or_not(self) -> Self:
        if self.problem is None:
            if self.name is None or self.source is None:
                raise ValueError("a known zone has a name and a source")
        elif (self.name, self.tier, self.source) != (None, None, None) or self.confidence != 0.0:
            raise ValueError("an unknown zone has no name, tier, source or confidence")
        return self

    @property
    def known(self) -> bool:
        return self.problem is None
