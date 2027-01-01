"""What each skill of the equipment is for, how it is used and what it costs (Issue #250).

The facts are in `skills.toml`, typed in by hand from the public game data and checked against
descriptions read in the game. `load_skills` reads and checks the file; `SkillBook` answers by id,
by key and by use. Skills go by their name in the game data, e.g. `LIFESAVIOR`.

Amounts are base values: what the game shows is larger and depends on the item
(docs/modules/gear-skills.md).
"""

import tomllib
from collections import Counter
from collections.abc import Iterable
from datetime import date
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agl_contracts import FightKey

SKILLS_PATH: Final = Path(__file__).with_name("skills.toml")

SLOT_KEYS: Final = {
    "main_hand": (FightKey.SKILL_Q, FightKey.SKILL_W, FightKey.SKILL_E),
    "chest": (FightKey.SKILL_R,),
    "head": (FightKey.SKILL_D,),
    "shoes": (FightKey.SKILL_F,),
}
"""The keys whose skills an item in a slot gives."""

type Number = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
type Positive = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
type Count = Annotated[int, Field(strict=True, ge=1)]
type GameName = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]*$")]
"""A name in the game data."""
type Text = Annotated[str, Field(min_length=1)]
type Source = Annotated[str, Field(pattern=r"^(data|screenshots/\S+\.png)$")]
"""`data`: the public data named at the top of the file. Otherwise a screenshot below
`AGL_DATA_ROOT` that shows the game's own description."""


class SkillsError(ValueError):
    """The file cannot be read, or something in it is missing or wrong."""


class Use(StrEnum):
    """What a skill is for."""

    DAMAGE = "damage"
    """Hurts one enemy."""
    AREA_DAMAGE = "area_damage"
    """Hurts everybody near where it lands."""
    SHIELD = "shield"
    """Absorbs or softens damage."""
    IMMUNITY = "immunity"
    """Nothing hurts for a while."""
    MOBILITY = "mobility"
    HEAL = "heal"
    CONTROL = "control"
    """Pushes, slows or frightens enemies."""
    ENERGY = "energy"
    """Gives energy or saves it."""
    OTHER = "other"


class Aim(StrEnum):
    """What the key wants besides being pressed."""

    SELF = "self"
    """Nothing."""
    TARGET = "target"
    """A selected target."""
    GROUND = "ground"
    """A click on a place."""
    DIRECTION = "direction"
    """A click on the ground that way; how far off does not matter."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Amount(_Model):
    """One thing a skill does, in numbers. Several of one kind do not simply add up: look at
    `against`, `channelled_s` and `when`."""

    what: Literal[
        "damage",
        "heal",
        "absorb",
        "energy",
        "move_speed",
        "slow",
        "knockback",
        "flee",
        "resistance",
        "defence",
        "reflect",
        "damage_bonus",
        "damage_and_heal_bonus",
        "cast_time_cut",
        "energy_cost_cut",
        "max_load",
        "control_time",
        "control_resistance",
    ]
    base: Positive
    """Each time it works, without what the item adds. A share is 0 to 1."""
    unit: Literal[
        "points", "share", "share_of_max", "share_of_missing", "metres", "seconds", "kilograms"
    ] = "points"
    scales: bool | None = None
    """Whether the item makes it larger; None when that is not known."""
    times: Count = 1
    first_s: Number = 0
    """How long after the hit it works for the first time."""
    every_s: Number = 0
    stacks: Count = 1
    """How many of it can be on one at a time."""
    for_s: Positive | None = None
    """How long it stays."""
    against: Literal["mobs", "players"] | None = None
    """None: both."""
    channelled_s: Number | None = None
    """What it is after channelling this long; the largest that was reached counts."""
    when: Text | None = None
    """Only then."""

    @model_validator(mode="after")
    def _times_have_a_pace(self) -> Self:
        if self.times > 1 and self.every_s == 0:
            raise ValueError("`times` needs `every_s`")
        if self.unit.startswith("share") and self.base > 1:
            raise ValueError("a share is at most 1")
        return self

    @property
    def total(self) -> float:
        """All the times together."""
        return self.base * self.times

    @property
    def over_s(self) -> float:
        """From the hit to the last time it works."""
        return self.first_s + (self.times - 1) * self.every_s


class GearSkill(_Model):
    """A skill that an item offers. An active one has a key; a passive one just works."""

    id: GameName
    name_zh: Text | None = None
    """Its name in the Chinese game; None when it has not been looked up."""
    passive: bool = False
    key: FightKey | None = None
    uses: Annotated[tuple[Use, ...], Field(min_length=1)]
    """The main one first."""
    aims: tuple[Aim, ...] = ()
    """One of them is enough."""
    cast_s: Number | None = None
    """Before any casting speed."""
    channel_s: Positive | None = None
    """After the cast, standing still unless the note says otherwise."""
    cooldown_s: Number | None = None
    energy: Number | None = None
    """Base value: grows with the item like damage."""
    energy_share: Annotated[float, Field(strict=True, gt=0, le=1)] | None = None
    """Instead of `energy`: this share of the energy."""
    range_m: Number | None = None
    radius_m: Positive | None = None
    """Of the circle it works in."""
    window_s: Positive | None = None
    """It waits this long for the damage that sets it off."""
    duration_s: Positive | None = None
    """How long the main effect lasts."""
    in_combat: bool = True
    """Whether it can be used in a fight."""
    amounts: tuple[Amount, ...] = ()
    note: Text | None = None
    sources: Annotated[tuple[Source, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _complete(self) -> Self:
        active_only = {
            "key": self.key,
            "aims": self.aims or None,
            "cast_s": self.cast_s,
            "cooldown_s": self.cooldown_s,
            "range_m": self.range_m,
        }
        energies = [e for e in (self.energy, self.energy_share) if e is not None]
        if self.passive:
            given = [name for name, value in active_only.items() if value is not None]
            if given or energies:
                raise ValueError(f"a passive skill has no {', '.join(given) or 'energy cost'}")
            return self
        missing = [name for name, value in active_only.items() if value is None]
        if missing:
            raise ValueError(f"an active skill needs {', '.join(missing)}")
        if len(energies) != 1:
            raise ValueError("an active skill needs either energy or energy_share")
        if not any(self.key in keys for keys in SLOT_KEYS.values()):
            raise ValueError(f"no item has skills on {self.key}")
        return self


class GearItem(_Model):
    """A piece of equipment and every skill that can be chosen on it."""

    id: GameName
    name_zh: Text | None = None
    slot: Literal["main_hand", "chest", "head", "shoes"]
    skills: Annotated[tuple[GameName, ...], Field(min_length=1)]
    """In the order of the details panel: row by row, each from left to right."""


class DataSource(_Model):
    """Which state of the public data the numbers are from."""

    repository: Text
    commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    commit_date: date
    read_on: date
    files: Annotated[tuple[Text, ...], Field(min_length=1)]


def _repeated(names: Iterable[str]) -> list[str]:
    return [name for name, count in Counter(names).items() if count > 1]


def _named[T: (GearItem, GearSkill)](things: tuple[T, ...], name: str) -> T:
    for thing in things:
        if thing.id == name:
            return thing
    raise KeyError(name)


class SkillBook(_Model):
    """Everything in the file."""

    data: DataSource
    items: Annotated[tuple[GearItem, ...], Field(alias="item", min_length=1)]
    skills: Annotated[tuple[GearSkill, ...], Field(alias="skill", min_length=1)]

    @model_validator(mode="after")
    def _fits_together(self) -> Self:
        found = [
            *(f"{name} is there twice" for name in _repeated(i.id for i in self.items)),
            *(f"{name} is there twice" for name in _repeated(s.id for s in self.skills)),
        ]
        by_id = {skill.id: skill for skill in self.skills}
        offered: set[str] = set()
        for item in self.items:
            offered.update(item.skills)
            found += [f"{item.id} lists {name} twice" for name in _repeated(item.skills)]
            for name in item.skills:
                skill = by_id.get(name)
                if skill is None:
                    found.append(f"{item.id} offers {name}, which is not described")
                elif skill.key is not None and skill.key not in SLOT_KEYS[item.slot]:
                    found.append(f"{name} is on {skill.key}, which {item.slot} does not have")
            described = {by_id[name].key for name in item.skills if name in by_id}
            found += [
                f"{item.id} has no skill on {key}"
                for key in SLOT_KEYS[item.slot]
                if key not in described
            ]
        found += [f"no item offers {name}" for name in by_id if name not in offered]
        if found:
            raise ValueError("; ".join(found))
        return self

    def skill(self, skill_id: str) -> GearSkill:
        """Raises KeyError for a skill that is not in the file."""
        return _named(self.skills, skill_id)

    def item(self, item_id: str) -> GearItem:
        """Raises KeyError for an item that is not in the file. The tier is part of the id."""
        return _named(self.items, item_id)

    def offered_by(self, item_id: str) -> tuple[GearSkill, ...]:
        """Every skill of an item, active and passive, in the order of the details panel."""
        return tuple(self.skill(name) for name in self.item(item_id).skills)

    def on_key(self, key: FightKey) -> tuple[GearSkill, ...]:
        """Every skill that can be chosen for a key."""
        return tuple(skill for skill in self.skills if skill.key is key)

    def with_use(self, use: Use, *, passive: bool | None = None) -> tuple[GearSkill, ...]:
        """Every skill for a use, also where it is not the main one. `passive` leaves out the
        others."""
        return tuple(
            skill
            for skill in self.skills
            if use in skill.uses and (passive is None or skill.passive is passive)
        )


def load_skills(path: Path = SKILLS_PATH) -> SkillBook:
    """Read and check a file; raises `SkillsError` saying what is wrong with it."""
    try:
        return SkillBook.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, ValidationError) as error:
        raise SkillsError(f"{path.name}: {error}") from error


@cache
def skill_book() -> SkillBook:
    """The file that ships with the code, read once."""
    return load_skills()
