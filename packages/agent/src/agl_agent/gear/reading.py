"""From the details panels of what is worn to the skills on the keys (Issue #265).

`read_details` says which cell of which row is chosen; the skill book lists the skills of an item in
the order of the panel, row by row. `read_item` puts the two together for one item, `worn_loadout`
for several. Whatever does not fit exactly is not guessed: the item then has a `problem` and gives
no skill, and the rules leave a key they know nothing of alone.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

from agl_agent.gear.details import ItemDetails, SkillRow
from agl_agent.gear.loadout import Loadout
from agl_agent.gear.skills import SLOT_KEYS, GearItem, GearSkill, SkillBook, skill_book
from agl_contracts import FightKey


@dataclass(frozen=True, slots=True)
class ItemReading:
    """What one panel says about an item, or why it says nothing for certain."""

    item: GearItem | None = None
    chosen: dict[FightKey, str] = field(default_factory=dict[FightKey, str])
    """The id of the skill chosen for every key of the item."""
    unlocked: frozenset[str] = frozenset()
    """The ids of the active skills that can be chosen."""
    cells: dict[str, tuple[int, int]] = field(default_factory=dict[str, tuple[int, int]])
    """Where each active skill is: the row and the cell in `ItemDetails.rows`."""
    problem: str | None = None


@dataclass(frozen=True, slots=True)
class Worn:
    """The items that were looked at, put together."""

    loadout: Loadout
    """A key that is missing was not read."""
    unlocked: frozenset[str]
    problems: tuple[str, ...]


def read_item(details: ItemDetails | None, book: SkillBook | None = None) -> ItemReading:
    """`details` with its text, and with the pointer away from the skills."""
    if details is None:
        return ItemReading(problem="no details panel is open")
    if details.at_top is not True:
        return ItemReading(problem="the panel is not known to be scrolled to its top")
    if details.covered:
        return ItemReading(problem="a description covers the skills: move the pointer away")
    name = None if details.text is None else details.text.name
    if name is None:
        return ItemReading(problem="the item's name was not read")
    book = book or skill_book()
    item = next((item for item in book.items if item.name_zh == name), None)
    if item is None:
        return ItemReading(problem=f"{name} is not in the skill book")
    slot = details.text.slot if details.text is not None else None
    if slot is not None and slot != item.slot:
        return ItemReading(problem=f"{name} is shown in {slot}, not in {item.slot}")
    rows = _rows_of(item, book)
    if len(details.rows) < len(rows):
        return ItemReading(problem=f"{name}: {len(details.rows)} rows seen, not {len(rows)}")
    chosen: dict[FightKey, str] = {}
    unlocked: set[str] = set()
    cells: dict[str, tuple[int, int]] = {}
    for number, ((key, skills), row) in enumerate(zip(rows, details.rows, strict=False)):
        wrong = _mismatch(key, skills, row)
        if wrong is not None:
            return ItemReading(problem=f"{name}, {key.upper()}: {wrong}")
        for place, (skill, cell) in enumerate(zip(skills, row.cells, strict=True)):
            cells[skill.id] = number, place
            if cell.locked is False:
                unlocked.add(skill.id)
            if cell.selected:
                chosen[key] = skill.id
    return ItemReading(item, chosen, frozenset(unlocked), cells)


def _rows_of(item: GearItem, book: SkillBook) -> list[tuple[FightKey, list[GearSkill]]]:
    """The item's rows with a key, from the top. The passive ones come after them."""
    offered = book.offered_by(item.id)
    return [(key, [s for s in offered if s.key is key]) for key in SLOT_KEYS[item.slot]]


def _mismatch(key: FightKey, skills: list[GearSkill], row: SkillRow) -> str | None:
    if row.key is None or row.key.lower() != key.value:
        return f"the row says {row.key or 'nothing that was read'}"
    if not row.complete or len(row.cells) != len(skills):
        return f"{len(row.cells)} skills seen, not {len(skills)}"
    if any(cell.selected is None or cell.locked is None for cell in row.cells):
        return "not every skill is seen whole"
    marked = sum(1 for cell in row.cells if cell.selected)
    return None if marked == 1 else f"{marked} skills are marked as chosen"


def worn_loadout(readings: Iterable[ItemReading], book: SkillBook | None = None) -> Worn:
    """Two items for one slot contradict each other, and neither is believed."""
    book = book or skill_book()
    found: dict[str, ItemReading] = {}
    problems: list[str] = []
    twice: set[str] = set()
    for reading in readings:
        if reading.item is None:
            problems.append(reading.problem or "nothing was read")
        elif reading.item.slot in found:
            twice.add(reading.item.slot)
        else:
            found[reading.item.slot] = reading
    for slot in sorted(twice):
        del found[slot]
        problems.append(f"two items were read for {slot}")
    chosen = [skill for reading in found.values() for skill in reading.chosen.values()]
    unlocked = frozenset[str]().union(*(reading.unlocked for reading in found.values()))
    return Worn(Loadout.of(*chosen, book=book), unlocked, tuple(problems))
