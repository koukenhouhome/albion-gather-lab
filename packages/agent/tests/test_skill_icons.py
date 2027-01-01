"""The three skill icons on real pictures (Issue #224): `data/skill_bars.png` holds the row of Q, W
and E from 23 frames of 2026-12-29, one below the other. The figures' pictures were cut from some of
them, so the numbers below are no independent test."""

from functools import cache
from pathlib import Path

import cv2
import numpy as np
import pytest

from agl_agent.state.combat import Skill, SkillBar, SkillBarLook, SkillState, look_at_hud, skill_bar
from agl_agent.state.combat.skill_bar import BROKEN, WEAPON
from agl_agent.state.combat.testing import draw_hud, draw_inventory
from agl_agent.state.combat.tracker import CombatTracker
from agl_io.capture import Pixels
from agl_io.testing import GEOMETRY, make_frame

LEFT, TOP, WIDTH, HEIGHT = 690, 1011, 192, 41
ROWS: tuple[str, ...] = (
    *("rest", "aim_w", "cast", "after_cast", "aim_e", "flash", "fading"),
    *("19", "18", "17", "16", "12", "11", "8", "7", "6", "4", "4b", "3", "2"),
    *("last", "ready_flash", "ready"),
)
READY, COOLING, CASTING = SkillState.READY, SkillState.COOLING, SkillState.CASTING


@cache
def sheet() -> Pixels:
    picture = cv2.imread(str(Path(__file__).parent / "data" / "skill_bars.png"))
    assert picture is not None
    assert picture.shape == (len(ROWS) * HEIGHT, WIDTH, 3)
    return np.asarray(picture, dtype=np.uint8)


def screen(row: str, *, aiming: bool = False, fighting: bool = True) -> Pixels:
    image = draw_hud(glow=fighting, target_hp="171/171" if fighting else None, aiming=aiming)
    at = ROWS.index(row) * HEIGHT
    image[TOP : TOP + HEIGHT, LEFT : LEFT + WIDTH, :3] = sheet()[at : at + HEIGHT]
    return image


def look_at(*images: Pixels) -> SkillBarLook:
    """The last of `images`, after 2 s of the icons at rest."""
    bar, tracker, look = SkillBar(), CombatTracker("run"), SkillBarLook()
    for number, image in enumerate([screen("rest", fighting=False)] * 30 + list(images), start=1):
        frame = make_frame(number, round((100 + number * 0.1) * 1e9), GEOMETRY, image)
        reading = tracker.look(look_at_hud(frame), frame.meta.ts, frame.meta.ref).reading
        look = bar.look(frame, reading)
    return look


def states(look: SkillBarLook) -> list[SkillState]:
    """Those of the weapon: the pictures end before the others."""
    return [look.of(skill).state for skill in WEAPON if skill in look.skills]


def test_at_rest_all_three_are_ready() -> None:
    assert states(look_at()) == [READY] * 3
    assert states(look_at(screen("ready"))) == [READY] * 3


@pytest.mark.parametrize("row", ["19", "18", "17", "16", "12", "11", "8", "7", "6", "4", "4b", "3"])
def test_the_seconds_left_on_w_are_read(row: str) -> None:
    look = look_at(screen(row))
    assert states(look) == [READY, COOLING, READY]
    assert [look.of(skill).left_s for skill in WEAPON] == [None, int(row[:2].rstrip("b")), None]


def test_a_number_that_is_not_clear_is_not_read() -> None:
    """A 2 over the brightest part of the icon looks as much like a 3."""
    look = look_at(screen("2"))
    assert states(look) == [READY, COOLING, READY]
    assert list(look.skills.values())[1].left_s is None


def test_the_last_second_has_no_number_and_is_not_ready() -> None:
    assert states(look_at(screen("last"))) == [READY, COOLING, READY]


def test_a_cast_shows_on_every_icon() -> None:
    assert states(look_at(screen("cast"))) == [CASTING] * 3


@pytest.mark.parametrize("row", ["flash", "fading"])
def test_the_flash_after_a_cast_is_waited_out(row: str) -> None:
    look = look_at(screen(row))
    assert look.busy == "the skill icons flash"
    assert READY not in states(look)


@pytest.mark.parametrize("row", ["aim_w", "aim_e"])
def test_aiming_is_told_and_no_skill_is_ready_then(row: str) -> None:
    look = look_at(screen(row, aiming=True))
    assert look.aiming
    assert not look.skills


def test_faded_icons_are_never_learned() -> None:
    """The game waits for a target for as long as nobody chooses one, and the picture is still."""
    look = look_at(*[screen("aim_e", aiming=True, fighting=False)] * 25, screen("rest"))
    assert not look.aiming
    assert states(look) == [READY] * 3


def test_a_panel_over_the_gear_is_no_aiming() -> None:
    """Otherwise the agent would press Esc and close what the user opened."""
    image = screen("ready", aiming=True)
    draw_inventory(image)
    look = look_at(image)
    assert look.busy == "a panel is open (inventory_panel)"
    assert not look.aiming


def all_six(row: int) -> Pixels:
    """`data/skill_bar_six.png` (`i243/s63-02` files 201, 397, 391 and 393): at rest, E cooling, a
    cast, and the spark after it."""
    picture = cv2.imread(str(Path(__file__).parent / "data" / "skill_bar_six.png"))
    assert picture is not None
    image = draw_hud(glow=row > 0, target_hp="171/171" if row > 0 else None)
    image[TOP : TOP + HEIGHT, LEFT : LEFT + 411, :3] = picture[row * HEIGHT : (row + 1) * HEIGHT]
    return image


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (0, [READY] * 6),
        (1, [READY, READY, COOLING, READY, READY, READY]),
        (2, [CASTING] * 6),
    ],
)
def test_the_skills_of_armour_helmet_and_boots_are_told_too(
    row: int, expected: list[SkillState]
) -> None:
    look = look_at(*[all_six(0)] * 40, all_six(row))
    assert [look.of(skill).state for skill in Skill] == expected


def test_with_broken_equipment_no_skill_can_be_used() -> None:
    """The grey swords would otherwise read as a mount."""
    picture = cv2.imread(str(Path(skill_bar.__file__).with_name("broken_equipment.png")))
    assert picture is not None
    image = all_six(0)
    image[880:970, 910:1016, :3] = picture
    assert look_at(image).busy == BROKEN
    worn = picture.copy()
    worn[..., 1] = worn[..., 2]  # yellow: worn, but it works
    image[880:970, 910:1016, :3] = worn
    assert look_at(image).busy is None


def test_a_flash_of_the_armours_skill_alone_stops_no_attack() -> None:
    image = all_six(0)
    image[1011:1052, 912:953, :3] = 255
    look = look_at(*[all_six(0)] * 40, image)
    assert look.busy is None
    assert look.of(Skill.Q).state is READY
    assert look.of(Skill.R).state is SkillState.UNKNOWN
