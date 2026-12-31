"""Which skill comes next (Issue #224)."""

import pytest

from agl_agent.policy.rotation import Rotation, RotationParams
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
        RotationParams(q_damage=0)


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
