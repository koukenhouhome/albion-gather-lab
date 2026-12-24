"""What the archive knows about a target or the player before it is written (Issue #127)."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Final, Self

import cv2

from agl_agent.ocr import PLAYER_NAME_PICTURE, TARGET_NAME_PICTURE, CheckedName
from agl_agent.state.combat import (
    PORTRAIT_RECT,
    TARGET_PORTRAIT_RECT,
    KeptBaseline,
    Watched,
    portrait_only,
)
from agl_contracts import HitEvent, HudReading, Situation
from agl_io.capture import Frame, Pixels

SAME_PICTURE: Final = 8
"""Two pictures of the same thing differ at most this much in any pixel and channel (0-255).

Measured on `recordings/i46`, `i60` and `i106`: a name is drawn with identical pixels every time, a
portrait at rest within 1 (the scene behind it is rounded in). Two names, and two portraits, differ
by more than 100 somewhere."""


@dataclass(frozen=True, slots=True, eq=False)
class Picture:
    """A small picture of the interface, compared by its pixels. Not by its PNG file: another
    version of the encoder writes other bytes for the same picture."""

    pixels: Pixels

    def like(self, other: Picture) -> bool:
        """Whether both show the same thing."""
        one, two = self.pixels, other.pixels
        return one.shape == two.shape and float(cv2.norm(one, two, cv2.NORM_INF)) <= SAME_PICTURE


@dataclass(frozen=True, slots=True)
class Look:
    """One look of `CombatWatcher` with the pieces of its frame the archive needs. Cutting them
    takes microseconds, so it can be done on the thread that looks; the frame itself can go."""

    reading: HudReading
    hits: tuple[HitEvent, ...]
    seen: datetime
    """The time of day, with its offset."""
    baseline: KeptBaseline | None
    """The player's avatar at rest."""
    name: Pixels | None = None
    """`TARGET_NAME_PICTURE`; None without a target."""
    portrait: Pixels | None = None
    """`TARGET_PORTRAIT_RECT`; None without a target."""
    own_name: Pixels | None = None
    """`PLAYER_NAME_PICTURE`; None unless nothing is going on, as the next."""
    own_portrait: Pixels | None = None

    @classmethod
    def cut(
        cls, frame: Frame, watched: Watched, seen: datetime, baseline: KeptBaseline | None
    ) -> Self:
        reading = watched.reading
        if reading.target is not None:
            return cls(
                reading,
                watched.hits,
                seen,
                baseline,
                name=TARGET_NAME_PICTURE.cut(frame)[..., :3].copy(),
                portrait=TARGET_PORTRAIT_RECT.cut(frame)[..., :3].copy(),
            )
        if reading.situation is not Situation.NO_TARGET:
            return cls(reading, watched.hits, seen, baseline)
        return cls(
            reading,
            watched.hits,
            seen,
            baseline,
            own_name=PLAYER_NAME_PICTURE.cut(frame)[..., :3].copy(),
            own_portrait=PORTRAIT_RECT.cut(frame)[..., :3].copy(),
        )


def portrait_picture(square: Pixels) -> Picture:
    """The portrait alone, without what surrounds it."""
    return Picture(portrait_only(square))


@dataclass(frozen=True, slots=True)
class EncounterKey:
    """An encounter before it has a number in the database."""

    run_id: str
    first_frame: int
    started: datetime
    map_name: str | None
    """Where the player was when it began; None while nobody can tell (Issue #92)."""


@dataclass(frozen=True, slots=True)
class Row:
    """One raw reading of the target, for `observations`."""

    frame_id: int
    seen: datetime
    tier: int | None
    hp: int | None
    max_hp: int | None
    mp: int | None
    max_mp: int | None
    calm: bool
    """The portrait was the one at rest in this frame, not red from a hit."""
    reader: str


@dataclass(frozen=True, slots=True)
class TargetFacts:
    """What the looks at one target agree on."""

    picture: Picture
    """Of the name."""
    name: CheckedName | None
    """None when it could not be read, e.g. without the `ocr` group."""
    tier: int | None
    max_hp: int
    max_mp: int
    portrait: Picture | None
    """None while it has never been seen at rest."""
    first_seen: datetime
    last_seen: datetime
    last_frame: int

    @property
    def sure_name(self) -> str | None:
        return self.name.text if self.name is not None and self.name.sure else None

    @property
    def complete(self) -> bool:
        return None not in (self.sure_name, self.tier, self.portrait)

    @property
    def identity(self) -> tuple[object, ...]:
        """Everything but the times, within one encounter: when it is the same, there is nothing new
        to say."""
        portrait = None if self.portrait is None else id(self.portrait)
        return (self.name, self.tier, self.max_hp, self.max_mp, portrait)


class Outcome(StrEnum):
    """How an encounter ended."""

    DEFEATED = "defeated"
    """The target's health read 0."""
    TARGET_GONE = "target_gone"
    """The target frame went away with health left as far as it could be read: the last blow was
    between two looks, the target was lost, or it was deselected."""
    TARGET_CHANGED = "target_changed"
    CUT_OFF = "cut_off"
    """Nobody saw the end: the run or the recording stopped, or the HUD went away."""


class FirstBlow(StrEnum):
    """Who struck first, told from who lost health first."""

    US = "us"
    TARGET = "target"


@dataclass(frozen=True, slots=True)
class Ending:
    """An encounter that is over."""

    ended: datetime
    last_frame: int
    outcome: Outcome
    attacked_us: bool | None
    damage_taken: int
    attacks_made: int
    first_blow: FirstBlow | None


@dataclass(frozen=True, slots=True)
class PlayerFacts:
    """The player's own frame while nothing is going on."""

    run_id: str
    frame_id: int
    seen: datetime
    name: CheckedName | None
    portrait: Picture
    hp: int
    max_hp: int
    mp: int
    max_mp: int
    reader: str
