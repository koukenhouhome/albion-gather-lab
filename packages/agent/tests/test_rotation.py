"""Which skill comes next (Issues #224 and #254)."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from agl_agent.gear.loadout import WORN, Loadout
from agl_agent.gear.skills import skill_book
from agl_agent.policy.rotation import (
    SKILL_KEYS,
    Attack,
    Choice,
    Rotation,
    RotationParams,
    attack_of,
)
from agl_agent.state.combat import Skill, SkillBarLook, SkillLook, SkillState
from agl_contracts import ClientPoint, FightKey

READY, COOLING, CASTING = SkillState.READY, SkillState.COOLING, SkillState.CASTING
S = 10**9


def bar(q: SkillState = READY, e: SkillState = READY) -> SkillBarLook:
    return SkillBarLook({Skill.Q: SkillLook(q), Skill.W: SkillLook(READY), Skill.E: SkillLook(e)})


def key(
    rotation: Rotation, look: SkillBarLook | None, energy: int | None, health: int | None, now: int
) -> FightKey | None:
    choice = rotation.choose(look, energy, health, now)
    return None if choice is None else choice.key


@pytest.mark.parametrize(
    ("look", "energy", "health", "expected"),
    [
        (bar(), 352, 685, FightKey.SKILL_E),
        (bar(), 40, 685, FightKey.SKILL_Q),  # not enough energy for E
        (bar(), 352, 339, FightKey.SKILL_Q),  # E would be wasted
        (bar(e=COOLING), 352, 685, FightKey.SKILL_Q),
        (bar(q=COOLING, e=COOLING), 352, 685, None),
        (bar(q=CASTING, e=CASTING), 352, 685, None),
        (bar(), 7, 685, None),
        (SkillBarLook(), 352, 685, None),  # the icons are not known yet
        (None, 352, 685, None),
        (bar(), None, 685, None),
        (bar(), 352, None, None),
    ],
)
def test_the_first_skill_that_can_be_used_and_is_worth_it(
    look: SkillBarLook | None, energy: int | None, health: int | None, expected: FightKey | None
) -> None:
    assert key(Rotation(), look, energy, health, 0) is expected


def test_nothing_goes_out_at_a_target_that_is_as_good_as_dead() -> None:
    rotation = Rotation()
    rotation.used(FightKey.SKILL_E, 0)
    choice = rotation.choose(bar(e=COOLING), 311, 685, S)
    assert choice is not None
    assert choice.key is None
    assert "925 damage on its way" in choice.why
    # It missed, or did less than it says: after a while it is not counted on any more.
    assert key(rotation, bar(e=COOLING), 311, 685, round(2.3 * S)) is None  # E lands about now
    assert key(rotation, bar(e=COOLING), 311, 685, 3 * S) is FightKey.SKILL_Q


def test_a_shot_that_landed_is_not_counted_twice() -> None:
    rotation = Rotation()
    rotation.used(FightKey.SKILL_Q, 0)
    assert key(rotation, bar(e=COOLING), 344, 160, S) is None
    rotation.landed(16)  # burning
    assert key(rotation, bar(e=COOLING), 344, 160, S) is None
    rotation.landed(169)
    assert key(rotation, bar(e=COOLING), 344, 160, S) is FightKey.SKILL_Q


def test_e_is_not_pressed_twice_whatever_its_icon_seems_to_show() -> None:
    rotation = Rotation()
    rotation.used(FightKey.SKILL_E, 0)
    rotation.new_target()
    assert key(rotation, bar(), 311, 685, 2 * S) is FightKey.SKILL_Q
    assert key(rotation, bar(), 311, 685, 3 * S) is FightKey.SKILL_E


def test_a_refused_key_was_never_used() -> None:
    rotation = Rotation()
    rotation.used(FightKey.SKILL_E, 0)
    rotation.not_sent()
    assert key(rotation, bar(), 352, 685, S) is FightKey.SKILL_E


def test_settings_that_make_no_sense_are_refused() -> None:
    with pytest.raises(ValueError, match="positive"):
        RotationParams(strength=0)


# --- W, which needs a direction (Issue #231) ------------------------------------------------------

AIM = ClientPoint(x=1200, y=500)


def with_w(w: SkillState = READY, e: SkillState = READY) -> SkillBarLook:
    looks = {Skill.Q: SkillLook(READY), Skill.W: SkillLook(w), Skill.E: SkillLook(e)}
    return SkillBarLook(looks)


@pytest.mark.parametrize(
    ("look", "energy", "health", "aim", "expected"),
    [
        (with_w(e=COOLING), 352, 685, AIM, FightKey.SKILL_W),
        (with_w(), 352, 685, AIM, FightKey.SKILL_E),  # E does more
        (with_w(), 352, 1302, AIM, FightKey.SKILL_W),  # a strong one gets both, W at once
        (with_w(e=COOLING), 352, 685, None, FightKey.SKILL_Q),  # nobody knows which way
        (with_w(), 352, 1302, None, FightKey.SKILL_E),
        (with_w(w=COOLING, e=COOLING), 352, 685, AIM, FightKey.SKILL_Q),
        (with_w(e=COOLING), 43, 685, AIM, FightKey.SKILL_Q),
        (with_w(e=COOLING), 352, 339, AIM, FightKey.SKILL_Q),  # two Firebolts are as good
    ],
)
def test_when_w_comes(
    look: SkillBarLook, energy: int, health: int, aim: ClientPoint | None, expected: FightKey
) -> None:
    choice = Rotation().choose(look, energy, health, 0, aim)
    assert choice is not None
    assert choice.key is expected
    assert choice.at == (aim if expected is FightKey.SKILL_W else None)


def test_a_refused_w_is_not_tried_again_at_once() -> None:
    rotation = Rotation()
    rotation.used(FightKey.SKILL_W, 0)
    rotation.not_sent()
    soon = rotation.choose(with_w(e=COOLING), 352, 685, S, AIM)
    later = rotation.choose(with_w(e=COOLING), 352, 685, 3 * S, AIM)
    assert soon is not None
    assert later is not None
    assert (soon.key, later.key) == (FightKey.SKILL_Q, FightKey.SKILL_W)


def test_what_w_will_do_counts_as_on_its_way() -> None:
    rotation = Rotation()
    rotation.used(FightKey.SKILL_W, 0)
    choice = rotation.choose(with_w(w=COOLING, e=COOLING), 308, 343, S, AIM)
    assert choice is not None
    assert choice.key is None


# --- as before the rules asked the table of skills (Issue #254) -----------------------------------


def test_recorded_fights_are_fought_as_before() -> None:
    """Every question to the rules of #224 and #231 in four recordings (`i243/s63-01` to `-04`,
    replayed on 2027-01-01 as if no player could be attacked), and their answers word for word."""
    path = Path(__file__).with_name("data") / "rotation_calls.jsonl"
    rotation = Rotation()
    answers: Counter[str] = Counter()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        call: Any = json.loads(line)
        match call:
            case {"recording": _}:
                rotation = Rotation()
            case ["choose", icons, energy, health, now, aim, answer]:
                look = None
                if icons is not None:
                    looks = {
                        Skill(k): SkillLook(SkillState(s), left) for k, (s, left) in icons.items()
                    }
                    look = SkillBarLook(looks)
                at = None if aim is None else ClientPoint(x=aim[0], y=aim[1])
                choice = rotation.choose(
                    look, energy, health, now, at, place=at, no_players=at is not None
                )
                said = None
                if choice is not None:
                    where = None if choice.at is None else [choice.at.x, choice.at.y]
                    said = [choice.key, choice.why, where]
                    answers[str(choice.key)] += 1
                assert said == answer, f"line {number}"
            case ["used", key, now]:
                rotation.used(FightKey(key), now)
            case ["landed", lost]:
                rotation.landed(lost)
            case ["not_sent"]:
                rotation.not_sent()
            case ["new_target"]:
                rotation.new_target()
            case _:
                raise AssertionError(f"line {number}: {call}")
    assert min(answers[key] for key in ("q", "w", "e")) >= 15


def test_what_the_worn_skills_do_is_what_was_measured() -> None:
    """Damage and energy as the game showed them on 2026-12-29, and what W did in fights."""
    worn = {
        skill.key: attack_of(skill, RotationParams().strength)
        for skill in WORN.skills
        if skill.key in SKILL_KEYS
    }
    numbers = {k: (a.damage, a.energy) for k, a in worn.items() if isinstance(a, Attack)}
    assert numbers == {
        FightKey.SKILL_Q: (169, 8),
        FightKey.SKILL_W: (390, 44),
        FightKey.SKILL_E: (925, 41),
    }


# --- other skills on the keys (Issue #254) --------------------------------------------------------

PLACE = ClientPoint(x=1100, y=480)


def asked(
    loadout: Loadout | None,
    *,
    health: int = 685,
    cooling: str = "",
    aim: ClientPoint | None = AIM,
    no_players: bool = True,
) -> Choice | None:
    looks = {s: SkillLook(COOLING if s in cooling else READY) for s in Skill}
    place = None if aim is None else PLACE
    rotation = Rotation(RotationParams(loadout=loadout))
    return rotation.choose(
        SkillBarLook(looks), 352, health, 0, aim, place=place, no_players=no_players
    )


@pytest.mark.parametrize(
    ("w", "aim", "at"),
    [
        ("FIRESTAFFIGNITE2_SPREAD", AIM, None),  # for a target: no click
        ("SKILLSHOT_FIREBALL", AIM, AIM),
        ("FIRECONE", AIM, AIM),
        ("FIREARTILLERY", None, None),
    ],
)
def test_any_w_is_used_the_way_it_is_aimed(
    w: str, aim: ClientPoint | None, at: ClientPoint | None
) -> None:
    choice = asked(Loadout.of("FIRESTAFFBOLT2", w, "PYROBLAST_SKILLSHOT"), cooling="e", aim=aim)
    assert choice is not None
    assert (choice.key, choice.at) == (FightKey.SKILL_W, at)


@pytest.mark.parametrize(
    ("q", "at"),
    [("FIRESTAFFBOLT2", None), ("FIRESTAFFBOLT_AOE", PLACE), ("SEARING_FLAME", AIM)],
)
def test_any_q_fills_the_time_between(q: str, at: ClientPoint | None) -> None:
    loadout = Loadout.of(q, "SKILLSHOT_FIREBALL", "PYROBLAST_SKILLSHOT")
    choice = asked(loadout, cooling="we")
    assert choice is not None
    assert (choice.key, choice.at) == (FightKey.SKILL_Q, at)
    nowhere = asked(loadout, cooling="we", aim=None)
    assert (nowhere is None) == (at is not None)  # nobody knows where to click


def test_a_target_with_much_health_gets_first_what_works_soonest() -> None:
    """Fire Artillery takes 4.5 s, longer than Pyroblast."""
    loadout = Loadout.of("FIRESTAFFBOLT2", "FIREARTILLERY", "PYROBLAST_SKILLSHOT")
    choice = asked(loadout, health=1500)
    assert choice is not None
    assert choice.key is FightKey.SKILL_E


def test_what_hurts_far_around_its_target_stays_in_where_players_can_be_attacked() -> None:
    blast = Loadout.of("FIRESTAFFBOLT2", "FIRESTAFFIGNITE2_SPREAD", "PYROBLAST_SKILLSHOT")
    choice = asked(blast, cooling="e", aim=None, no_players=False)
    assert choice is not None
    assert choice.key is FightKey.SKILL_Q


def test_a_wall_in_front_of_the_character_reaches_nobody() -> None:
    loadout = Loadout.of("FIRESTAFFBOLT2", "FIREWALL", "PYROBLAST_SKILLSHOT")
    choice = asked(loadout, cooling="e")
    assert choice is not None
    assert choice.key is FightKey.SKILL_Q
    assert Rotation(RotationParams(loadout=Loadout.of("FIREWALL"))).no_skills == (
        "no skill to attack with: Q is not known, W (FIREWALL) reaches only 3 m, E is not known"
    )


def test_a_refused_click_waits_also_for_a_quick_skill() -> None:
    loadout = Loadout.of("FIRESTAFFBOLT_AOE")
    rotation = Rotation(RotationParams(loadout=loadout))
    rotation.used(FightKey.SKILL_Q, 0)
    rotation.not_sent()
    look = bar()
    assert rotation.choose(look, 352, 685, S, AIM, place=PLACE, no_players=True) is None
    assert rotation.choose(look, 352, 685, 3 * S, AIM, place=PLACE, no_players=True) is not None


def test_without_a_loadout_no_skill_is_used() -> None:
    assert asked(None) is None
    rotation = Rotation(RotationParams(loadout=None))
    assert rotation.no_skills == "which skills are on the keys is not known"
    assert rotation.placed == ()


def test_every_attack_in_the_table_can_be_used_or_says_why_not() -> None:
    """A new skill in the table must not surprise the rules in a fight."""
    attacks = {
        skill.id: attack_of(skill, 1) for key in SKILL_KEYS for skill in skill_book().on_key(key)
    }
    assert {name: a for name, a in attacks.items() if isinstance(a, str)} == {
        "FIREWALL": "reaches only 3 m"
    }


def test_a_loadout_has_one_active_skill_for_a_key() -> None:
    with pytest.raises(ValueError, match="two skills"):
        Loadout.of("FIRESTAFFBOLT2", "SEARING_FLAME")
    with pytest.raises(ValueError, match="passive"):
        Loadout.of("PASSIVE_BURN")
    with pytest.raises(KeyError):
        Loadout.of("HEROIC_STRIKE")
    assert WORN.on(FightKey.SPACE) is None
    assert WORN.name.startswith("Q 火焰箭、W 狂怒火光")
