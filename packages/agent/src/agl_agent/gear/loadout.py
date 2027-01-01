"""Which skill is on which key at present (Issue #254).

Nothing reads it off the picture yet (Issue #256): `WORN` is what the user has chosen, as the game
showed it on 2027-01-01. Whoever changes a skill in the game has to change it here until then.
"""

from dataclasses import dataclass
from typing import Final, Self

from agl_agent.gear.skills import GearSkill, SkillBook, skill_book
from agl_contracts import FightKey


@dataclass(frozen=True, slots=True)
class Loadout:
    """At most one active skill for each key. A key that is missing is not known, and not used."""

    skills: tuple[GearSkill, ...]

    def __post_init__(self) -> None:
        keys = [skill.key for skill in self.skills]
        if None in keys:
            raise ValueError("a passive skill is on no key")
        if len(set(keys)) < len(keys):
            raise ValueError("two skills on one key")

    @classmethod
    def of(cls, *skill_ids: str, book: SkillBook | None = None) -> Self:
        """By the names in the game data; raises KeyError for a skill without a description."""
        book = book or skill_book()
        return cls(tuple(book.skill(skill_id) for skill_id in skill_ids))

    def on(self, key: FightKey) -> GearSkill | None:
        return next((skill for skill in self.skills if skill.key is key), None)

    @property
    def name(self) -> str:
        """For the page that shows the settings."""
        return "、".join(f"{s.key.upper()} {s.name_zh or s.id}" for s in self.skills if s.key)


WORN: Final = Loadout.of(
    "FIRESTAFFBOLT2",
    "SKILLSHOT_FIREBALL",
    "PYROBLAST_SKILLSHOT",
    "LIFESAVIOR",
    "ENERGY_BARRIER",
    "SPRINTHOT",
)
