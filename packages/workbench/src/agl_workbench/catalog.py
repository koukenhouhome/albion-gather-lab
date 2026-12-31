"""What the workbench can tell and by which rules it acts, in words, for the page `/systems` (Issue
#153).

Whatever the code knows is read from the code: the layers, states, elements and thresholds of
`GAME_TREE`, the rules' names, and the settings of this run (`RunSettings`). `catalog.toml` adds
only what a person has to write: what each means, which detections it rests on, how reliable it is
and where that was measured. `problems` compares the two; `load_catalog` refuses a file that
leaves anything out or describes something that is gone, and a test fails on it, so that a rule
cannot be added, removed or renamed without its text.

Nothing here looks at the picture or at a running workbench: `agl_workbench.systems` does.
"""

import dataclasses
import datetime
import re
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agl_agent.policy import (
    DefenceParams,
    DefenceRule,
    FightParams,
    FightRule,
    GatherParams,
    Rule,
)
from agl_agent.state import GAME_TREE, Layer, Scene
from agl_contracts import ClientPoint
from agl_io.input import HARD_RATE_LIMIT_PER_S, SafetyConfig
from agl_workbench.self_defence import (
    GUARD_FRESH_S,
    KEY_FRAME_AGE_S,
    MAX_FIGHT_S,
    MAX_UNREADABLE_S,
    OVER_S,
)

CATALOG_PATH: Final = Path(__file__).with_name("catalog.toml")

type SystemId = Literal["A", "B", "C"]
type Family = Literal["gather", "fight", "defence"]

RULES: Final[Mapping[Family, tuple[str, ...]]] = {
    "gather": tuple(Rule),
    "fight": tuple(FightRule),
    "defence": tuple(DefenceRule),
}


class CatalogError(ValueError):
    """`catalog.toml` cannot be read, or it and the code disagree."""


class Level(StrEnum):
    """How far a detection can be trusted; what each means is explained in `catalog.toml`."""

    NO_PICTURE = "no_picture"
    HOLDOUT = "holdout"
    WEAK = "weak"
    PENDING = "pending"
    FEW = "few"
    UNSUPPORTED = "unsupported"


class Limit(StrEnum):
    """The safety limits the page lists, in its order. A new one is added here, in `catalog.toml`
    and in `agl_workbench.systems`, which says how it stands now."""

    STOP = "stop"
    HUMAN = "human"
    LEASE = "lease"
    FRESH = "fresh"
    RATE = "rate"
    GUARD = "guard"
    FIGHT_GUARD = "fight_guard"
    SELF_DEFENCE = "self_defence"


class _Entry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Reliability(_Entry):
    level: Level
    evidence: tuple[str, ...] = Field(min_length=1)
    """Files of this repository, relative to its root."""
    date: datetime.date
    score: str | None = None
    tree_version: int | None = None
    """The state tree the score was measured with; None when it does not depend on the tree."""
    plan: str | None = None
    """Where it will be tested."""

    @property
    def outdated(self) -> bool:
        """Its score was measured with another state tree than the one that runs."""
        return self.tree_version is not None and self.tree_version != GAME_TREE.version


class StateText(_Entry):
    name: str
    note: str = ""
    reliability: Reliability


class System(_Entry):
    name: str
    asks: str
    how: str


class Item(_Entry):
    """One thing a system can tell. Those of the state tree have `states`, the others one
    `reliability` for the whole."""

    system: SystemId
    name: str
    about: str
    note: str = ""
    label: str | None = None
    """The detector's class."""
    params: tuple[str, ...] = ()
    states: dict[str, StateText] = Field(default_factory=dict[str, StateText])
    reliability: Reliability | None = None


class Helper(_Entry):
    name: str
    about: str
    params: tuple[str, ...] = ()


class Group(_Entry):
    family: Family
    name: str
    about: str


class RuleText(_Entry):
    group: str
    uses: tuple[SystemId, ...]
    when: str
    does: str
    params: tuple[str, ...] = ()


class LimitText(_Entry):
    name: str
    about: str
    params: tuple[str, ...] = ()


class Catalog(_Entry):
    systems: dict[SystemId, System]
    items: dict[str, Item]
    helpers: tuple[Helper, ...]
    groups: dict[str, Group]
    rules: dict[Family, dict[str, RuleText]]
    limits: dict[Limit, LimitText]
    params: dict[str, dict[str, tuple[str, str]]]
    """Namespace -> setting -> (what it is, unit)."""

    def reliabilities(self) -> Iterator[tuple[str, Reliability]]:
        for key, item in self.items.items():
            if item.reliability is not None:
                yield key, item.reliability
            for state, text in item.states.items():
                yield f"{key}.{state}", text.reliability


@dataclass(frozen=True, slots=True)
class RunSettings:
    """The settings this run of the workbench uses."""

    gather: GatherParams
    fight: FightParams
    defence: DefenceParams
    input: SafetyConfig
    guard_interval_s: float
    guard_blind_s: float
    agent_tick_s: float

    def values(self) -> dict[str, object]:
        """`namespace.setting` -> its value, every setting there is."""
        gather = _fields("gather", self.gather)
        del gather["gather.node_done"]  # a set of settings of its own
        fight = _fields("fight", self.fight)
        del fight["fight.rotation"]  # the same
        defence = _fields("defence", self.defence)
        del defence["defence.fight"]  # the same
        return {
            **gather,
            **_fields("node_done", self.gather.node_done),
            **fight,
            **_fields("rotation", self.fight.rotation),
            **defence,
            "fight_guard.max_fight_s": MAX_FIGHT_S,
            "fight_guard.max_unreadable_s": MAX_UNREADABLE_S,
            "fight_guard.over_s": OVER_S,
            "fight_guard.fresh_s": GUARD_FRESH_S,
            "fight_guard.key_frame_age_s": KEY_FRAME_AGE_S,
            **_fields("input", self.input),
            "input.hard_rate_per_s": HARD_RATE_LIMIT_PER_S,
            "guard.interval_s": self.guard_interval_s,
            "guard.blind_s": self.guard_blind_s,
            "agent.tick_s": self.agent_tick_s,
        }


def _fields(
    namespace: str, settings: GatherParams | FightParams | SafetyConfig | object
) -> dict[str, object]:
    assert dataclasses.is_dataclass(settings)
    return {
        f"{namespace}.{f.name}": getattr(settings, f.name) for f in dataclasses.fields(settings)
    }


def value_text(value: object, unit: str) -> str:
    """A setting's value with its unit, e.g. "3 秒" or "50%"."""
    match value:
        case int() | float() if unit == "%":
            return f"{value * 100:g}%"
        case int() | float():
            text = f"{value:g}"
        case ClientPoint(x=x, y=y):
            text = f"({x}, {y})"
        case _:
            text = str(getattr(value, "name", value))  # a HotKey
    return f"{text} {unit}".rstrip()


def tree_layers() -> dict[str, Layer[Scene]]:
    """The state tree's layers by name, from the root down."""
    layers: dict[str, Layer[Scene]] = {}
    waiting = [GAME_TREE.root]
    while waiting:
        layer = waiting.pop(0)
        layers[layer.name] = layer
        waiting.extend(state.below for state in layer.states if state.below is not None)
    return layers


def load_catalog(path: Path = CATALOG_PATH) -> Catalog:
    """Read the file and compare it with the code; raises `CatalogError` naming every problem."""
    try:
        catalog = Catalog.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError, ValidationError) as error:
        raise CatalogError(f"{path.name} cannot be read: {error}") from error
    found = problems(catalog)
    if found:
        raise CatalogError(f"{path.name} and the code disagree: " + "; ".join(found))
    return catalog


def problems(
    catalog: Catalog,
    *,
    layers: Mapping[str, Iterable[str]] | None = None,
    rules: Mapping[Family, Iterable[str]] = RULES,
    settings: Iterable[str] | None = None,
) -> list[str]:
    """What the catalog leaves out, and what it describes that the code does not have. Tests pass
    changed `layers` (name -> states), `rules` and `settings`."""
    if layers is None:
        layers = {name: [s.name for s in layer.states] for name, layer in tree_layers().items()}
    if settings is None:
        settings = default_settings().values()
    found: list[str] = []

    def compare(what: str, code: Iterable[str], text: Iterable[str]) -> None:
        code, text = set(code), set(text)
        found.extend(f"{what} {name} has no text" for name in sorted(code - text))
        found.extend(f"{what} {name} is not in the code" for name in sorted(text - code))

    with_states = {key: item for key, item in catalog.items.items() if item.states}
    compare("layer", layers, with_states)
    for name, states in layers.items():
        if name in with_states:
            compare(f"state {name}:", states, with_states[name].states)
    for key, item in catalog.items.items():
        if bool(item.states) == (item.reliability is not None):
            found.append(f"item {key} needs either states or a reliability")
    for key, reliability in catalog.reliabilities():
        found.extend(f"{key}: {problem}" for problem in _unproven(reliability))
        of_tree = key.partition(".")[0] in with_states
        if of_tree and reliability.score is not None and reliability.tree_version is None:
            found.append(f"{key}: a score of the state tree needs its tree_version")

    for family, names in rules.items():
        compare(f"{family} rule", names, catalog.rules.get(family, {}))
        for name, rule in catalog.rules.get(family, {}).items():
            group = catalog.groups.get(rule.group)
            if group is None or group.family != family:
                found.append(f"{family} rule {name}: there is no {family} group {rule.group}")
            if re.search(r"\d", rule.when + rule.does):
                found.append(f"{family} rule {name}: put the number in params, not in the text")
    used_groups = {rule.group for texts in catalog.rules.values() for rule in texts.values()}
    found.extend(f"group {key} has no rules" for key in catalog.groups if key not in used_groups)
    compare("limit", Limit, catalog.limits)

    described = [f"{space}.{name}" for space, names in catalog.params.items() for name in names]
    compare("setting", settings, described)
    shown = {
        *(p for item in catalog.items.values() for p in item.params),
        *(p for helper in catalog.helpers for p in helper.params),
        *(p for texts in catalog.rules.values() for rule in texts.values() for p in rule.params),
        *(p for limit in catalog.limits.values() for p in limit.params),
    }
    found.extend(f"setting {name} has no text" for name in sorted(shown - set(described)))
    found.extend(f"setting {name} is shown nowhere" for name in sorted(set(described) - shown))
    return found


def _unproven(reliability: Reliability) -> Iterator[str]:
    """What the level claims without saying it."""
    level = reliability.level
    if level in (Level.HOLDOUT, Level.WEAK, Level.FEW) and reliability.score is None:
        yield f"{level.value} needs a score"
    if level is Level.PENDING and reliability.plan is None:
        yield "pending needs a plan"


def default_settings() -> RunSettings:
    """Only for their names: the page shows the settings of the run."""
    return RunSettings(
        GatherParams(), FightParams(), DefenceParams(), SafetyConfig(), 0.0, 0.0, 0.0
    )
