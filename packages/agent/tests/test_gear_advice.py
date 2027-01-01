"""The advice on skills (Issue #255). The fight log itself: `test_gear_advice_real.py`."""

import datetime
import re

import pytest

from agl_agent.gear import advice
from agl_agent.gear.advice import KEYS, Enemy, Scene, advise, enemies_in, scene_of
from agl_agent.gear.skills import GearSkill, Use, skill_book
from agl_agent.policy.known import rules_use
from agl_contracts import (
    FightAct,
    FightActKind,
    FightDecision,
    FightKey,
    FrameRef,
    Gauge,
    HudReading,
    Situation,
    TargetReading,
    TargetStanding,
    Timestamp,
)

WHEN = datetime.datetime(2027, 1, 1, tzinfo=datetime.UTC)
BOOK = skill_book()
ACTIVE = frozenset(skill.id for skill in BOOK.skills if not skill.passive)
LOCKED_NOW = frozenset({"SEARING_FLAME", "FIREARTILLERY"})
"""On 2027-01-01 (docs/game/ui.md)."""
NOW = ACTIVE - LOCKED_NOW
TABLE = advice._TABLE  # pyright: ignore[reportPrivateUsage]

EVERY = [(scene, key) for scene in Scene for key in KEYS]


@pytest.mark.parametrize("scene", list(Scene))
def test_every_scene_has_a_skill_and_a_reason_for_every_key(scene: Scene) -> None:
    picks = advise(scene, NOW)
    assert tuple(picks) == KEYS
    for key, pick in picks.items():
        assert pick.skill_id in NOW
        assert BOOK.skill(pick.skill_id).key is key
        assert pick.reason


def test_what_is_advised_now() -> None:
    chosen = {scene: [pick.skill_id for pick in advise(scene, NOW).values()] for scene in Scene}
    blast = "PYROBLAST_SKILLSHOT"
    assert chosen == {
        Scene.STRONG_ONE: [
            "FIRESTAFFBOLT2", "FIRECONE", blast, "LIFESAVIOR", "ENERGY_BARRIER", "SPRINTHOT"
        ],
        Scene.CASTERS: [
            "FIRESTAFFBOLT2", "FIRECONE", blast, "FROSTSHIELD", "ENERGY_BARRIER", "SPRINTHOT"
        ],
        Scene.WEAK_GROUP: [
            "FIRESTAFFBOLT_AOE", "SKILLSHOT_FIREBALL", blast,
            "LIFESAVIOR", "ENERGY_BARRIER", "SPRINTHOT",
        ],
        Scene.WEAK_ONE: [
            "FIRESTAFFBOLT2", "SKILLSHOT_FIREBALL", blast,
            "LIFESAVIOR", "ENERGY_BARRIER", "SPRINTHOT",
        ],
        Scene.GATHERING: [
            "FIRESTAFFBOLT2", "FIRESTAFFIGNITE2_SPREAD", blast,
            "FROSTSHIELD", "ENERGY_BARRIER", "SPRINTHOT",
        ],
    }  # fmt: skip


@pytest.mark.parametrize("missing", sorted(ACTIVE))
def test_a_locked_skill_is_never_advised(missing: str) -> None:
    for scene in Scene:
        for pick in advise(scene, ACTIVE - {missing}).values():
            assert pick.skill_id != missing


def test_nothing_unlocked_gives_nothing() -> None:
    for scene in Scene:
        for key, pick in advise(scene, ()).items():
            assert pick.skill_id is None
            assert pick.reason
            assert pick.better_if_unlocked == tuple(name for name, _ in TABLE[scene][key])


def test_a_better_skill_is_advised_as_soon_as_it_is_unlocked() -> None:
    before = advise(Scene.CASTERS, NOW)[FightKey.SKILL_Q]
    assert (before.skill_id, before.better_if_unlocked) == ("FIRESTAFFBOLT2", ("SEARING_FLAME",))
    after = advise(Scene.CASTERS, NOW | {"SEARING_FLAME"})[FightKey.SKILL_Q]
    assert (after.skill_id, after.better_if_unlocked) == ("SEARING_FLAME", ())


@pytest.mark.parametrize("scene", list(Scene))
def test_only_skills_the_fight_rules_use_are_advised(scene: Scene) -> None:
    for pick in advise(scene, ACTIVE).values():
        assert pick.skill_id is not None
        assert rules_use(BOOK.skill(pick.skill_id))


def test_a_skill_is_advised_as_soon_as_the_rules_use_it() -> None:
    now = advise(Scene.CASTERS, NOW)[FightKey.SKILL_F]
    assert (now.skill_id, now.better_if_used) == ("SPRINTHOT", ("DODGE",))
    later = advise(Scene.CASTERS, NOW, used=lambda _: True)[FightKey.SKILL_F]
    assert (later.skill_id, later.better_if_used) == ("DODGE", ())


def test_which_skills_the_rules_do_not_use() -> None:
    unused = {s.id for s in BOOK.skills if s.key is not None and not rules_use(s)}
    assert unused == {"FIREWALL", "OUTOFCOMBATHEAL", "PBAOE_KNOCKBACK", "ICEBLOCK2", "DODGE"}


def test_a_skill_the_book_does_not_know_is_left_out() -> None:
    assert advise(Scene.WEAK_ONE, NOW | {"NEW_SKILL"}) == advise(Scene.WEAK_ONE, NOW)


@pytest.mark.parametrize(("scene", "key"), EVERY)
def test_the_table_lists_every_skill_that_can_be_used(scene: Scene, key: FightKey) -> None:
    listed = [name for name, _ in TABLE[scene][key]]
    usable = {s.id for s in BOOK.on_key(key) if s.in_combat or scene is Scene.GATHERING}
    assert len(listed) == len(set(listed))
    assert set(listed) == usable


# --- what the reasons say, against the skills' own numbers ----------------------------------------


def damage(skill: GearSkill, *, burning: bool = False) -> float:
    """All that one use does to one creature, channelled to the end."""
    hits = [a for a in skill.amounts if a.what == "damage" and a.against != "players"]
    channelled = [a.total for a in hits if a.channelled_s is not None]
    plain = sum(a.total for a in hits if a.channelled_s is None and a.when is None)
    extra = sum(a.total for a in hits if a.when is not None and burning)
    return plain + extra + max(channelled, default=0)


def rate(name: str) -> float:
    """Damage a second to one creature, used whenever it can be."""
    skill = BOOK.skill(name)
    assert skill.cast_s is not None
    assert skill.cooldown_s is not None
    return damage(skill) / max(skill.cooldown_s, skill.cast_s)


def test_the_bolt_does_most_to_one_and_the_ground_fire_to_two() -> None:
    assert rate("FIRESTAFFBOLT2") > rate("FIRESTAFFBOLT_AOE")
    assert rate("FIRESTAFFBOLT2") > 99 / 1.5
    assert 2 * rate("FIRESTAFFBOLT_AOE") > rate("FIRESTAFFBOLT2")


def test_which_w_does_most() -> None:
    shot, cone = BOOK.skill("SKILLSHOT_FIREBALL"), BOOK.skill("FIRECONE")
    quick = [s for s in BOOK.on_key(FightKey.SKILL_W) if s.channel_s is None]
    assert max(quick, key=damage) is shot
    assert damage(cone) < damage(shot)
    assert damage(cone, burning=True) < damage(shot) < 2 * damage(cone, burning=True)
    assert cone.cooldown_s == 12
    assert cone.cast_s == 0


def test_the_blast_does_most_at_once() -> None:
    blast = BOOK.skill("PYROBLAST_SKILLSHOT")
    assert [s.id for s in BOOK.on_key(FightKey.SKILL_E)] == [blast.id]
    others = [s for s in BOOK.skills if not s.passive and s is not blast]
    assert damage(blast) > max(damage(s) for s in others)


@pytest.mark.parametrize(
    ("name", "what", "base"),
    [
        ("FIRESTAFFIGNITE2_SPREAD", "move_speed", 0.6),
        ("FIRECONE", "knockback", 4),
        ("FROSTSHIELD", "slow", 0.4),
        ("PBAOE_KNOCKBACK", "knockback", 9),
        ("SPRINTHOT", "move_speed", 0.8),
        ("LIFESAVIOR", "damage_and_heal_bonus", 0.2),
    ],
)
def test_numbers_in_the_reasons(name: str, what: str, base: float) -> None:
    assert base in [a.base for a in BOOK.skill(name).amounts if a.what == what]


def test_times_in_the_reasons() -> None:
    def times(name: str) -> tuple[float | None, float | None]:
        skill = BOOK.skill(name)
        return skill.duration_s, skill.cooldown_s

    assert times("LIFESAVIOR")[0] == 3
    assert times("FROSTSHIELD")[0] == 8
    assert times("ENERGY_BARRIER") == (3, 25)
    assert times("ICEBLOCK2") == (4, 90)
    assert times("DODGE") == (0.8, 20)
    assert times("SPRINTHOT")[0] == 5
    assert BOOK.skill("DODGE").range_m == 5
    assert BOOK.skill("SEARING_FLAME").cast_s == 0.3
    artillery = BOOK.skill("FIREARTILLERY")
    assert (artillery.cast_s or 0) + (artillery.channel_s or 0) == 4.5


def test_what_cannot_be_used_in_a_fight_is_not_advised_for_one() -> None:
    for scene in Scene:
        if scene is not Scene.GATHERING:
            names = {name for some in TABLE[scene].values() for name, _ in some}
            assert all(BOOK.skill(name).in_combat for name in names)
    assert Use.HEAL in BOOK.skill("OUTOFCOMBATHEAL").uses


def test_the_reasons_are_short_and_in_chinese() -> None:
    for scene, key in EVERY:
        for _, reason in TABLE[scene][key]:
            assert re.search("[一-鿿]", reason)
            assert len(reason) <= 60


# --- telling the scene ----------------------------------------


@pytest.mark.parametrize(
    ("enemies", "scene"),
    [
        ([Enemy("强壮的保镖", 1644)], Scene.STRONG_ONE),
        ([Enemy("偷猎者", 480), Enemy("残酷的割喉者", 1302)], Scene.STRONG_ONE),
        ([Enemy(None, 1302)], Scene.STRONG_ONE),
        ([Enemy("割喉者", 651)], Scene.CASTERS),
        ([Enemy("摩亚鸟", 856), Enemy("割喉者", 651)], Scene.CASTERS),
        ([Enemy("摩亚鸟", 856), Enemy("摩亚鸟", 856)], Scene.WEAK_GROUP),
        ([Enemy("摩亚鸟", 856)], Scene.WEAK_ONE),
        ([Enemy(None, 685)], None),
        ([Enemy("没见过的怪", 500)], None),
        ([], None),
    ],
)
def test_the_scene_is_told_by_the_enemies(enemies: list[Enemy], scene: Scene | None) -> None:
    assert scene_of(enemies) is scene


def test_no_creature_is_in_both_lists() -> None:
    assert not advice.AREA_CASTERS & advice.NO_AREA


def gauge(current: int, maximum: int) -> Gauge:
    return Gauge(current=current, maximum=maximum, confidence=0.9)


def reading(health: tuple[int, int] | None) -> HudReading:
    target = None
    if health is not None:
        target = TargetReading(hp=gauge(*health), mp=gauge(0, 0), level=3, level_confidence=1.0)
    return HudReading(
        ts=Timestamp(monotonic_ns=1, session_ns=1),
        frame=FrameRef(frame_id=1),
        detector="combat_hud",
        version="1",
        situation=Situation.FIGHTING,
        hp=gauge(2307, 2307),
        mp=gauge(352, 352),
        target=target,
    )


def decided(name: str | None, health: tuple[int, int] | None) -> FightDecision:
    return FightDecision(
        run_id="run",
        fight=1,
        captured_at=WHEN,
        rule="wait_effect",
        key=None,
        reason="wait_effect: a test",
        standing=None if health is None else TargetStanding.CONFIRMED,
        target_name=name,
        q_ready=True,
        reading=reading(health),
    )


def hurt(health: tuple[int, int]) -> FightAct:
    return FightAct(
        run_id="run",
        fight=1,
        captured_at=WHEN,
        kind=FightActKind.TARGET_HURT,
        amount=28,
        before_frame=FrameRef(frame_id=1),
        reading=reading(health),
    )


def test_one_enemy_losing_health_is_one_enemy() -> None:
    records = [
        decided("摩亚鸟", (856, 856)),
        hurt((500, 856)),
        hurt((16, 856)),
        decided(None, None),
    ]
    assert enemies_in(records) == (Enemy("摩亚鸟", 856),)


def test_the_next_of_the_same_kind_is_another() -> None:
    records = [decided("摩亚鸟", (856, 856)), hurt((16, 856)), decided("摩亚鸟", (856, 856))]
    assert enemies_in(records) == (Enemy("摩亚鸟", 856), Enemy("摩亚鸟", 856))


def test_the_next_of_another_kind_is_another() -> None:
    records = [
        decided("偷猎者", (480, 480)),
        hurt((5, 480)),
        decided("残酷的割喉者", (1302, 1302)),
        hurt((900, 1302)),
    ]
    assert enemies_in(records) == (Enemy("偷猎者", 480), Enemy("残酷的割喉者", 1302))


def test_a_little_health_back_is_no_other_enemy() -> None:
    records = [decided("摩亚鸟", (856, 856)), hurt((400, 856)), hurt((500, 856))]
    assert len(enemies_in(records)) == 1


def test_a_maximum_read_once_is_a_misreading() -> None:
    records = [decided("黑斑羚", (543, 543)), hurt((368, 543)), hurt((368, 548))]
    assert enemies_in(records) == (Enemy("黑斑羚", 543),)


def test_a_fight_without_a_target_has_no_enemies() -> None:
    assert enemies_in([decided(None, None)]) == ()
    assert enemies_in([]) == ()
