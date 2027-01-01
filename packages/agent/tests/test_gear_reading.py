"""From details panels to the loadout (Issue #265). Real panels: `test_gear_reading_real.py`."""

from dataclasses import replace

import pytest

from agl_agent.gear.details import ItemDetails, ItemText, SkillCell, SkillRow
from agl_agent.gear.loadout import WORN
from agl_agent.gear.reading import read_item, worn_loadout
from agl_contracts import ClientPoint, FightKey

CLOTH = ItemText("大师级牧师长袍", "良好", "chest", 917, 7.6, 1)


def row(key: str | None, marks: str) -> SkillRow:
    """A cell each: S chosen, L locked, . neither, ? hidden."""
    cells = tuple(
        SkillCell(
            ClientPoint(x=878 + 54 * i, y=499),
            None if mark == "?" else mark == "S",
            None if mark == "?" else mark == "L",
        )
        for i, mark in enumerate(marks)
    )
    return SkillRow(key, key is None, cells, complete=True)


def panel(*rows: SkillRow, text: ItemText | None = CLOTH) -> ItemDetails:
    return ItemDetails(rows, at_top=True, covered=False, text=text)


ROBE = panel(row("R", "..S"), row(None, ".S."))
STAFF = panel(
    row("Q", "S.L"),
    row("W", "..S.L"),
    row("E", "S"),
    row(None, "S..."),
    text=ItemText("专家级火焰法杖", "优秀", "main_hand", 832, 7.6, 1),
)
COWL = panel(
    row("D", "S.."), row(None, ".S."), text=ItemText("大师级牧师风帽", None, "head", 917, 3.8, 1)
)
BOOTS = panel(
    row("F", ".S."), row(None, "S..."), text=ItemText("大师级士兵长靴", None, "shoes", 937, 3.8, 1)
)


def test_the_four_items_give_what_is_worn() -> None:
    worn = worn_loadout(read_item(details) for details in (STAFF, ROBE, COWL, BOOTS))
    assert {s.id for s in worn.loadout.skills} == {s.id for s in WORN.skills}
    assert worn.problems == ()
    assert "SEARING_FLAME" not in worn.unlocked
    assert "FIREARTILLERY" not in worn.unlocked
    assert {"FIRESTAFFBOLT_AOE", "DODGE", "LIFESAVIOR"} <= worn.unlocked


def test_where_each_skill_is() -> None:
    reading = read_item(STAFF)
    assert reading.chosen[FightKey.SKILL_W] == "SKILLSHOT_FIREBALL"
    assert reading.cells["SKILLSHOT_FIREBALL"] == (1, 2)
    assert reading.cells["FIREARTILLERY"] == (1, 4)


@pytest.mark.parametrize(
    ("details", "why"),
    [
        (None, "no details panel"),
        (replace(ROBE, at_top=False), "scrolled"),
        (replace(ROBE, at_top=None), "scrolled"),
        (replace(ROBE, covered=True), "covers"),
        (replace(ROBE, text=None), "name was not read"),
        (replace(ROBE, text=replace(CLOTH, name=None)), "name was not read"),
        (replace(ROBE, text=replace(CLOTH, name="老手级牧师长袍")), "not in the skill book"),
        (replace(ROBE, text=replace(CLOTH, slot="head")), "shown in head"),
        (panel(), "0 rows"),
        (panel(row("F", "..S")), "says F"),
        (panel(row(None, "..S")), "nothing that was read"),
        (panel(row("R", ".S")), "2 skills"),
        (panel(replace(row("R", "..S"), complete=False)), "3 skills"),
        (panel(row("R", ".?S")), "seen whole"),
        (panel(row("R", "...")), "0 skills are marked"),
        (panel(row("R", "S.S")), "2 skills are marked"),
    ],
)
def test_what_does_not_fit_is_not_guessed(details: ItemDetails | None, why: str) -> None:
    reading = read_item(details)
    assert reading.item is None
    assert reading.chosen == {}
    assert reading.problem is not None
    assert why in reading.problem


def test_an_item_that_was_not_read_leaves_its_key_out() -> None:
    worn = worn_loadout([read_item(STAFF), read_item(replace(ROBE, covered=True))])
    assert worn.loadout.on(FightKey.SKILL_Q) is not None
    assert worn.loadout.on(FightKey.SKILL_R) is None
    assert len(worn.problems) == 1


def test_two_items_for_one_slot_are_both_left_out() -> None:
    worn = worn_loadout([read_item(STAFF), read_item(ROBE), read_item(ROBE)])
    assert worn.loadout.on(FightKey.SKILL_R) is None
    assert "LIFESAVIOR" not in worn.unlocked
    assert worn.problems == ("two items were read for chest",)
