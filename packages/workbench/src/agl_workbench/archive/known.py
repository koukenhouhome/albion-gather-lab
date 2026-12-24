"""Which creature is this, and is it confirmed? Answered from memory (Issue #127).

For whoever has to decide in a moment, such as the counterattack rules (#139): no disk, no database,
no text recognition, no waiting. The index holds what the database had when it was last read, and it
is replaced as a whole, so any thread may ask at any time.

An answer needs the same picture of the name, the same level and the same maxima as
in the archive. Anything unread or different gives None: an unknown target is never confirmed.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from agl_agent.ocr import TARGET_NAME_PICTURE
from agl_agent.state import CALIBRATED_SIZE
from agl_contracts import TargetReading
from agl_io.capture import Frame
from agl_workbench.archive.evidence import Picture

type Numbers = tuple[int | None, int, int]
"""The level, the maximum health and the maximum energy."""


@dataclass(frozen=True, slots=True)
class KnownMonster:
    monster_id: int
    name: str | None
    """None for a candidate whose name could not be read for sure."""
    tier: int | None
    confirmed: bool


@dataclass(frozen=True, slots=True)
class Index:
    """The archive at one moment."""

    monsters: Mapping[Numbers, Sequence[tuple[Picture, KnownMonster]]] = field(
        default_factory=lambda: {}
    )
    """With the pictures of their names; hardly ever more than one has the same numbers."""
    confirmed: int = 0
    candidates: int = 0

    def find(self, name: Picture, numbers: Numbers) -> KnownMonster | None:
        for picture, monster in self.monsters.get(numbers, ()):
            if picture.like(name):
                return monster
        return None


class KnownMonsters:
    """The latest `Index` and the question to it."""

    def __init__(self) -> None:
        self._index = Index()

    @property
    def index(self) -> Index:
        return self._index

    def replace(self, index: Index) -> None:
        self._index = index  # one assignment: a reader sees the old one or the new one

    def identify(self, frame: Frame, target: TargetReading | None) -> KnownMonster | None:
        """The archived creature `frame` shows as the target; `target` is the reading of the same
        frame. None when there is no target, or when it is not one the archive has exactly so."""
        if target is None or (frame.meta.width, frame.meta.height) != CALIBRATED_SIZE:
            return None
        max_hp, max_mp = target.hp.maximum, target.mp.maximum
        if target.level is None or max_hp is None or max_mp is None:
            return None
        name = Picture(np.ascontiguousarray(TARGET_NAME_PICTURE.cut(frame)[..., :3]))
        return self._index.find(name, (target.level, max_hp, max_mp))
