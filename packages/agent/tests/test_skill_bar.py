"""Whether Q is ready and whether something is in the way of a key press (Issue #139)."""

from dataclasses import dataclass, field

import pytest

from agl_agent.state.combat import SkillBar, SkillBarLook, look_at_hud
from agl_agent.state.combat.skill_bar import REST_S
from agl_agent.state.combat.testing import Skills, draw_hud
from agl_agent.state.combat.tracker import CombatTracker
from agl_io.capture import Pixels
from agl_io.testing import GEOMETRY, make_frame

LOOK_S = 0.05
PARCHMENT = (150, 200, 230)
RAIL = (220, 220, 220)


@dataclass
class Watch:
    bar: SkillBar = field(default_factory=SkillBar)
    tracker: CombatTracker = field(default_factory=lambda: CombatTracker("run"))
    frame: int = 0

    def look(self, image: Pixels) -> SkillBarLook:
        self.frame += 1
        frame = make_frame(self.frame, round((100 + self.frame * LOOK_S) * 1e9), GEOMETRY, image)
        meta = frame.meta
        reading = self.tracker.look(look_at_hud(frame), meta.ts, meta.ref).reading
        return self.bar.look(frame, reading)

    def rest(self, skills: Skills = Skills.READY, seconds: float = REST_S + 0.5) -> SkillBarLook:
        """Stand still with nothing going on."""
        look = SkillBarLook()
        for _ in range(round(seconds / LOOK_S)):
            look = self.look(draw_hud(skills=skills))
        return look


@pytest.fixture
def watch() -> Watch:
    return Watch()


def fight(skills: Skills) -> Pixels:
    return draw_hud(glow=True, target_hp="171/171", skills=skills)


def told(look: SkillBarLook) -> tuple[bool | None, str | None]:
    return look.q_ready, look.busy


def test_the_icon_at_rest_is_the_ready_one(watch: Watch) -> None:
    assert watch.rest(seconds=REST_S - 0.2).q_ready is None
    assert watch.rest(seconds=0.5).q_ready is True
    assert told(watch.look(fight(Skills.READY))) == (True, None)
    assert told(watch.look(fight(Skills.COOLING))) == (False, None)


def test_a_fight_teaches_it_nothing(watch: Watch) -> None:
    """The workbench was started in the middle of a fight: nobody knows how a ready Q looks."""
    for _ in range(100):
        assert watch.look(fight(Skills.COOLING)).q_ready is None


@pytest.mark.parametrize("skills", [Skills.CAST, Skills.MOUNTED])
def test_grey_icons_are_not_taken_for_the_ones_at_rest(watch: Watch, skills: Skills) -> None:
    assert watch.rest(skills).q_ready is None


def test_another_skill_on_q_is_learned_when_all_is_quiet(watch: Watch) -> None:
    watch.rest()
    assert watch.rest(Skills.COOLING, seconds=0.5).q_ready is False
    # Nothing that cools down stays the same this long: another weapon was taken up.
    assert watch.rest(Skills.COOLING).q_ready is True


def test_a_mount_is_in_the_way(watch: Watch) -> None:
    watch.rest()
    assert told(watch.look(fight(Skills.MOUNTED))) == (None, "the character is mounted")


def test_a_flash_is_waited_out(watch: Watch) -> None:
    watch.rest()
    assert told(watch.look(fight(Skills.FLASH))) == (None, "the skill icons flash")


def test_a_cast_bar_is_in_the_way(watch: Watch) -> None:
    watch.rest()
    image = fight(Skills.CAST)
    image[829:833, 885:1075, :3] = RAIL
    assert watch.look(image).busy == "a cast bar is up"


def test_the_inventory_is_in_the_way(watch: Watch) -> None:
    watch.rest()
    image = fight(Skills.READY)
    image[190:370, 1858:1888, :3] = PARCHMENT
    look = watch.look(image)
    assert look.busy == "a panel is open (inventory_panel)"
    assert look.q_ready is True


def test_without_the_hud_it_has_nothing_to_say(watch: Watch) -> None:
    watch.rest()
    image = draw_hud(skills=Skills.READY)
    image[:120] = 0
    assert watch.look(image) == SkillBarLook()
