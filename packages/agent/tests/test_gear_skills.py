"""The table of skills (Issue #250): complete, in line with what the game shows, and refused when
something in it is wrong."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from agl_agent.gear.skills import (
    SKILLS_PATH,
    Aim,
    Amount,
    GearSkill,
    SkillsError,
    Use,
    load_skills,
    skill_book,
)
from agl_contracts import FightKey

# --- Complete ---------------------------------------------------------------------------------


def test_every_skill_of_the_four_items_is_there() -> None:
    """As many per row of the details panel as the screenshots show
    (`20270101-174220-*-weapon-hover-q2`, `-174228-*-armour-details`, `-174230-*-helmet-details`,
    `-174232-*-boots-details`)."""
    book = skill_book()
    rows = {
        item.id: [
            sum(skill.key == key for skill in book.offered_by(item.id))
            for key in (*FightKey, None)
            if any(skill.key == key for skill in book.offered_by(item.id))
        ]
        for item in book.items
    }
    assert rows == {
        "T5_MAIN_FIRESTAFF": [3, 5, 1, 4],
        "T6_ARMOR_CLOTH_SET2": [3, 3],
        "T6_HEAD_CLOTH_SET2": [3, 3],
        "T6_SHOES_PLATE_SET1": [3, 4],
    }


def test_what_was_chosen_in_the_game_is_where_the_panel_shows_it() -> None:
    """The third W, the third R, the first D and the second F."""
    book = skill_book()
    chosen = [
        [s.id for s in book.offered_by(item) if s.key is key][place]
        for item, key, place in (
            ("T5_MAIN_FIRESTAFF", FightKey.SKILL_W, 2),
            ("T6_ARMOR_CLOTH_SET2", FightKey.SKILL_R, 2),
            ("T6_HEAD_CLOTH_SET2", FightKey.SKILL_D, 0),
            ("T6_SHOES_PLATE_SET1", FightKey.SKILL_F, 1),
        )
    ]
    assert chosen == ["SKILLSHOT_FIREBALL", "LIFESAVIOR", "ENERGY_BARRIER", "SPRINTHOT"]


# --- In line with the game --------------------------------------------------------------------


@dataclass(frozen=True)
class Shown:
    """A description as the game shows it, typed in from the screenshot."""

    skill: str
    screenshot: str
    name: str
    energy: float
    """A share where the game shows per cent."""
    cast_s: float
    range_m: float
    cooldown_s: float
    points: tuple[float, ...] = ()
    """Damage, absorbed damage and healing, in the order of the table."""
    radius_m: float | None = None
    channel_s: float | None = None
    duration_s: float | None = None
    window_s: float | None = None
    shares: tuple[float, ...] = ()
    growth: float = 1
    """How much larger the points are than the base values."""
    casting: float = 1
    """What is left of the cast time."""


WHOLE = 2.7205
"""The staff on 2026-12-29."""
BROKEN = 2.157
"""The same staff on 2027-01-01, broken."""

SHOWN = [
    Shown(
        "FIRESTAFFBOLT2",
        "20261229-214432-f64742-skill-q-tooltip.png",
        "火焰箭",
        energy=8,
        cast_s=0.58,
        range_m=13,
        cooldown_s=0,
        points=(169, 44),
        growth=WHOLE,
        casting=0.725,
    ),
    Shown(
        "SKILLSHOT_FIREBALL",
        "20261229-214433-f64850-skill-w-tooltip.png",
        "狂怒火光",
        energy=44,
        cast_s=0.29,
        range_m=22,
        cooldown_s=20,
        points=(558, 175),
        radius_m=5,
        growth=WHOLE,
        casting=0.725,
    ),
    Shown(
        "PYROBLAST_SKILLSHOT",
        "20261229-214435-f64959-skill-e-tooltip.png",
        "炎爆术",
        energy=41,
        cast_s=0,
        range_m=15,
        cooldown_s=15,
        points=(381, 653, 925),
        radius_m=4,
        channel_s=1.2,
        growth=WHOLE,
    ),
    Shown(
        "FIRESTAFFBOLT_AOE",
        "20270101-174220-f3332-i246-weapon-hover-q2.png",
        "烈火燎原",
        energy=13,
        cast_s=0.5,
        range_m=15,
        cooldown_s=4,
        points=(151, 119, 43),
        radius_m=3,
        duration_s=4,
        growth=BROKEN,
    ),
    Shown(
        "SPRINTHOT",
        "20270101-174253-f5346-i246-hover-f2.png",
        "恢复活力冲刺",
        energy=0,
        cast_s=0,
        range_m=0,
        cooldown_s=30,
        points=(94,),
        duration_s=5,
        shares=(0.8,),
        growth=1.632,
    ),
    Shown(
        "ENERGY_BARRIER",
        "20270101-174256-f5520-i246-hover-d1.png",
        "能量护盾",
        energy=0,
        cast_s=0,
        range_m=0,
        cooldown_s=25,
        points=(395,),
        duration_s=3,
        shares=(0.25,),
        growth=2.057,
    ),
    Shown(
        "LIFESAVIOR",
        "20270101-174306-f6154-i246-hover-r3-full.png",
        "永恒精神",
        energy=0.15,
        cast_s=0,
        range_m=0,
        cooldown_s=45,
        window_s=1.5,
        duration_s=3,
        shares=(0.2,),
    ),
    Shown(
        "FIRECONE",
        "20270101-202620-f3491-i256-hover-w4.png",
        "火焰波",
        energy=33,
        cast_s=0,
        range_m=12,
        cooldown_s=12,
        points=(471, 190),
        growth=WHOLE,
    ),
    Shown(
        "PBAOE_KNOCKBACK",
        "20270101-202629-f4049-i256-hover-d2.png",
        "力场",
        energy=0,
        cast_s=0,
        range_m=0,
        cooldown_s=30,
        points=(180,),
        radius_m=6,
        growth=2.67,
    ),
    Shown(
        "DODGE",
        "20270101-202632-f4224-i256-hover-f1.png",
        "闪避",
        energy=0,
        cast_s=0,
        range_m=5,
        cooldown_s=20,
        duration_s=0.8,
        shares=(0.4,),
    ),
]


@pytest.mark.parametrize("shown", SHOWN, ids=lambda shown: shown.skill)
def test_the_table_agrees_with_the_game(shown: Shown) -> None:
    skill = skill_book().skill(shown.skill)
    assert f"screenshots/{shown.screenshot}" in skill.sources
    assert skill.name_zh == shown.name
    assert (skill.range_m, skill.cooldown_s) == (shown.range_m, shown.cooldown_s)
    assert (skill.radius_m, skill.channel_s) == (shown.radius_m, shown.channel_s)
    assert (skill.duration_s, skill.window_s) == (shown.duration_s, shown.window_s)
    assert skill.cast_s is not None
    assert skill.cast_s * shown.casting == pytest.approx(shown.cast_s, abs=0.005)
    if skill.energy_share is not None:
        assert skill.energy_share == shown.energy
    else:
        assert skill.energy is not None
        assert skill.energy * shown.growth == pytest.approx(shown.energy, abs=0.5)
    # The burning ground is described per time, everything else in total.
    points = [a for a in skill.amounts if a.unit == "points"]
    each = [a.base if a.against else a.total for a in points]
    assert all(a.scales for a in points)
    assert [e * shown.growth for e in each] == pytest.approx(shown.points, abs=0.5)
    shares = [a for a in skill.amounts if a.unit.startswith("share")]
    assert tuple(a.base for a in shares) == shown.shares
    assert all(a.scales is False for a in shares)


def test_every_screenshot_named_as_a_source_was_compared() -> None:
    named = {s for skill in skill_book().skills for s in skill.sources if s != "data"}
    assert named == {f"screenshots/{shown.screenshot}" for shown in SHOWN}


def test_burning_takes_as_long_as_the_game_says() -> None:
    """3.3 s for Q and 3 s for W."""
    book = skill_book()
    burns = [book.skill(name).amounts[1] for name in ("FIRESTAFFBOLT2", "SKILLSHOT_FIREBALL")]
    assert [burn.over_s for burn in burns] == pytest.approx([3.3, 3])


# --- Questions --------------------------------------------------------------------------------


def ids(skills: tuple[GearSkill, ...]) -> list[str]:
    return [skill.id for skill in skills]


def test_ask_by_key() -> None:
    book = skill_book()
    assert ids(book.on_key(FightKey.SKILL_D)) == ["ENERGY_BARRIER", "PBAOE_KNOCKBACK", "ICEBLOCK2"]
    assert book.on_key(FightKey.SPACE) == ()


def test_ask_by_use() -> None:
    book = skill_book()
    assert ids(book.with_use(Use.IMMUNITY)) == ["LIFESAVIOR", "ICEBLOCK2", "DODGE"]
    assert ids(book.with_use(Use.DAMAGE, passive=False)) == ["FIRESTAFFBOLT2", "SEARING_FLAME"]
    assert ids(book.with_use(Use.DAMAGE, passive=True)) == ["PASSIVE_BURN"]


def test_ask_by_name() -> None:
    book = skill_book()
    assert book.skill("FIREWALL").aims == (Aim.DIRECTION,)
    assert book.item("T6_HEAD_CLOTH_SET2").slot == "head"
    with pytest.raises(KeyError):
        book.skill("HEROIC_STRIKE")
    with pytest.raises(KeyError):
        book.item("T4_MAIN_SWORD")


# --- Refused ----------------------------------------------------------------------------------


def swap(old: str, new: str) -> Callable[[str], str]:
    def change(text: str) -> str:
        assert old in text
        return text.replace(old, new, 1)

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (swap("cooldown_s = 25\n", ""), "needs cooldown_s"),
        (swap('aims = ["direction"]\n', ""), "needs aims"),
        (swap("energy_share = 0.15\n", ""), "either energy or energy_share"),
        (swap("energy_share = 0.15\n", "energy_share = 0.15\nenergy = 3\n"), "either energy"),
        (swap('sources = ["data"]\n', ""), "sources"),
        (swap('sources = ["data"]', 'sources = ["somebody said so"]'), "sources"),
        (swap('uses = ["damage"]', "uses = []"), "uses"),
        (swap('uses = ["damage"]', 'uses = ["fun"]'), "uses"),
        (swap('id = "FIREWALL"', 'id = "FIRECONE"'), "FIRECONE is there twice"),
        (swap('id = "FIREWALL"', 'id = "FIREWALL_2"'), "offers FIREWALL, which is not described"),
        (swap('    "ICEBLOCK2",\n', ""), "no item offers ICEBLOCK2"),
        (swap('    "ICEBLOCK2",\n', '    "ICEBLOCK2",\n' * 2), "lists ICEBLOCK2 twice"),
        (swap('key = "d"', 'key = "f"'), "ENERGY_BARRIER is on f, which head does not have"),
        (swap('key = "d"', 'key = "space"'), "no item has skills on space"),
        (swap('key = "d"', 'key = "x"'), "key"),
        (swap('key = "e"', 'key = "w"'), "T5_MAIN_FIRESTAFF has no skill on e"),
        (swap("passive = true\n", 'passive = true\nkey = "q"\n'), "a passive skill has no key"),
        (swap("passive = true\n", "passive = true\nenergy = 1\n"), "has no energy cost"),
        (swap("cooldown_s = 25", "cooldown_s = -25"), "cooldown_s"),
        (swap("cooldown_s = 25", 'cooldown_s = "25"'), "cooldown_s"),
        (swap("cooldown_s = 25", "cooldown = 25"), "cooldown"),
        (swap("base = 0.25,", "base = 25,"), "a share is at most 1"),
        (swap("times = 4, every_s = 1 ", "times = 4 "), "`times` needs `every_s`"),
        (swap("[[item]]", "[[item"), "skills.toml"),
    ],
)
def test_a_wrong_table_is_refused(
    change: Callable[[str], str], message: str, tmp_path: Path
) -> None:
    path = tmp_path / "skills.toml"
    path.write_text(change(SKILLS_PATH.read_text(encoding="utf-8")), encoding="utf-8")
    with pytest.raises(SkillsError) as error:
        load_skills(path)
    assert message in str(error.value)


def test_a_missing_table_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SkillsError):
        load_skills(tmp_path / "skills.toml")


def test_totals() -> None:
    burn = Amount(what="damage", base=10, times=3, first_s=0.5, every_s=1)
    assert (burn.total, burn.over_s) == (30, 2.5)
