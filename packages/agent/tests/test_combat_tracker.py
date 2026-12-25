"""Is it a fight, and when was the player hit: every rule on looks made by hand (Issue #134).

The same rules on real recordings are in `test_combat_real.py`.
"""

from dataclasses import dataclass, field

import numpy as np
import pytest

from agl_agent.state.combat import CombatTracker, HudSight
from agl_agent.state.combat.figures import TEXT_CENTRE, Figures
from agl_agent.state.combat.gauge import MAXIMUM_LOOKS, Bar
from agl_agent.state.combat.sight import PORTRAIT_RECT, TargetSight
from agl_agent.state.combat.tracker import RED_ALONE, RED_UNREADABLE, UNSEEN_FLASH, CombatLook
from agl_contracts import FrameRef, GaugeProblem, HitEvent, Situation, Timestamp

REST = 28.0
RED = 120.0
LIKENESS = 0.95
PORTRAIT = np.zeros((PORTRAIT_RECT.height, PORTRAIT_RECT.width, 3), dtype=np.uint8)


def bar(current: int, maximum: int) -> Bar:
    share = current / maximum
    return Bar(Figures(f"{current}/{maximum}", LIKENESS, TEXT_CENTRE, 3), (share, share))


UNREADABLE = Bar(None, (0.0, 1.0))


def sight(
    hp: int | None = 2307,
    *,
    maximum: int = 2307,
    glow: bool = False,
    target: int | None = None,
    red: bool = False,
) -> HudSight:
    """One frame; `hp=None` cannot be read, `target` is the target's health of 171."""
    return HudSight(
        glow=0.5 if glow else 0.0,
        redness=RED if red else REST,
        hp=UNREADABLE if hp is None else bar(hp, maximum),
        mp=bar(352, 352),
        target=None if target is None else TargetSight(bar(target, 171), bar(71, 71), 3, 1.0),
        portrait=PORTRAIT,
    )


@dataclass
class Fight:
    """Looks 50 ms apart; `events` keeps the latest revision of every hit, as a reader does."""

    baseline: float | None = REST
    tracker: CombatTracker = field(default_factory=lambda: CombatTracker("run"))
    now_ms: int = 1_000
    frame: int = 0
    events: dict[str, HitEvent] = field(default_factory=dict[str, HitEvent])

    def look(self, seen: HudSight | None, after_ms: int = 50) -> CombatLook:
        self.now_ms += after_ms
        self.frame += 1
        ns = self.now_ms * 1_000_000
        look = self.tracker.look(
            seen,
            Timestamp(monotonic_ns=ns, session_ns=ns),
            FrameRef(frame_id=self.frame),
            baseline_redness=self.baseline,
        )
        self.events.update({hit.hit_id: hit for hit in look.hits})
        return look

    def quiet(self, looks: int = 20, hp: int = 2307) -> None:
        """Long enough for the maximum to be believed and the portrait to be trusted."""
        for _ in range(looks):
            self.look(sight(hp))

    @property
    def hits(self) -> list[HitEvent]:
        return list(self.events.values())


@pytest.fixture
def fight() -> Fight:
    ready = Fight()
    ready.quiet()
    assert not ready.hits
    return ready


# --- the four rows of the table (criterion 1) -------------------------------------------------


@pytest.mark.parametrize(
    ("target", "glow", "situation"),
    [
        (None, False, Situation.NO_TARGET),
        (171, False, Situation.SELECTED),
        (171, True, Situation.FIGHTING),
        (None, True, Situation.FIGHTING),
    ],
    ids=["nothing", "selected", "fighting", "fighting-without-target"],
)
def test_the_situation_follows_the_target_frame_and_the_glow(
    fight: Fight, target: int | None, glow: bool, situation: Situation
) -> None:
    fight.look(sight(target=target, glow=glow))
    reading = fight.look(sight(target=target, glow=glow)).reading
    assert reading.situation is situation
    assert (reading.target is None) == (target is None)


def test_without_the_hud_there_is_no_situation(fight: Fight) -> None:
    reading = fight.look(None).reading
    assert (reading.situation, reading.hp, reading.mp, reading.target) == (None,) * 4


def test_a_fight_needs_two_looks_and_ends_with_the_first_without_the_glow(fight: Fight) -> None:
    assert fight.look(sight(glow=True)).reading.situation is Situation.NO_TARGET
    begun = fight.look(sight(glow=True)).reading
    assert begun.situation is Situation.FIGHTING
    assert begun.glow_at == begun.ts
    over = fight.look(sight()).reading
    assert over.situation is Situation.NO_TARGET
    assert over.glow_at == begun.ts  # for the rule that waits before believing it (#140)


def test_the_glow_in_every_other_look_is_no_fight(fight: Fight) -> None:
    for glow in (True, False, True, False):
        assert fight.look(sight(glow=glow)).reading.situation is Situation.NO_TARGET


def test_the_target_carries_its_numbers_and_level(fight: Fight) -> None:
    for _ in range(MAXIMUM_LOOKS - 1):
        fight.look(sight(target=95))
    target = fight.look(sight(target=95)).reading.target
    assert target is not None
    assert (target.hp.current, target.hp.maximum, target.level) == (95, 171, 3)


def test_another_target_starts_over(fight: Fight) -> None:
    for _ in range(MAXIMUM_LOOKS):
        fight.look(sight(target=95))
    fight.look(sight())
    target = fight.look(sight(target=95)).reading.target
    assert target is not None
    assert target.hp.problem is GaugeProblem.NEW_MAXIMUM


# --- hits (criterion 2) ---------------------------------------------------------------------------


def test_a_hit_carries_the_loss_the_frames_and_the_target(fight: Fight) -> None:
    for _ in range(MAXIMUM_LOOKS):
        fight.look(sight(glow=True, target=95))
    before = fight.frame
    fight.look(sight(2278, glow=True, target=95, red=True))
    (hit,) = fight.hits
    assert (hit.hp_before, hit.hp_after, hit.maximum, hit.damage) == (2307, 2278, 2307, 29)
    assert (hit.before_frame, hit.frame) == (
        FrameRef(frame_id=before),
        FrameRef(frame_id=before + 1),
    )
    assert hit.ts.monotonic_ns == fight.now_ms * 1_000_000
    assert hit.flash is True
    assert hit.target_hp is not None
    assert hit.target_hp.current == 95
    assert hit.confidence == LIKENESS


def test_one_loss_is_one_event_however_long_the_portrait_stays_red(fight: Fight) -> None:
    for _ in range(8):
        fight.look(sight(2278, red=True))
    fight.quiet(hp=2278)
    assert [hit.damage for hit in fight.hits] == [29]


def test_every_loss_is_an_event_and_two_between_looks_are_one(fight: Fight) -> None:
    fight.look(sight(2278, red=True))
    fight.look(sight(2249, red=True), after_ms=400)
    fight.look(sight(2249 - 58, red=True), after_ms=400)
    fight.quiet(hp=2249 - 58)
    assert [hit.damage for hit in fight.hits] == [29, 29, 58]


def test_a_loss_without_red_is_a_hit_with_less_confidence(fight: Fight) -> None:
    fight.look(sight(2278))
    fight.quiet(hp=2278)
    (hit,) = fight.hits
    assert (hit.damage, hit.flash) == (29, False)
    assert hit.confidence == round(LIKENESS * UNSEEN_FLASH, 3)


def test_red_just_after_the_loss_confirms_the_same_event(fight: Fight) -> None:
    (first,) = fight.look(sight(2278)).hits
    fight.look(sight(2278))
    (second,) = fight.look(sight(2278, red=True)).hits
    fight.quiet(hp=2278)
    assert (second.hit_id, second.revision) == (first.hit_id, 1)
    assert (first.flash, second.flash) == (False, True)
    assert second.confidence > first.confidence
    assert (second.damage, second.frame, second.ts) == (first.damage, first.frame, first.ts)
    assert len(fight.hits) == 1


def test_red_just_before_the_loss_belongs_to_it(fight: Fight) -> None:
    assert fight.look(sight(red=True)).hits == ()
    fight.look(sight())
    fight.look(sight(2278))
    fight.quiet(hp=2278)
    (hit,) = fight.hits
    assert (hit.damage, hit.flash) == (29, True)


def test_red_while_the_health_reads_as_not_falling_is_kept_as_a_doubtful_event(
    fight: Fight,
) -> None:
    fight.look(sight(red=True))
    assert not fight.hits  # the number may still fall
    fight.quiet()
    (hit,) = fight.hits
    assert (hit.damage, hit.flash, hit.confidence) == (None, True, RED_ALONE)


def test_red_while_the_health_cannot_be_read_is_an_event_at_once(fight: Fight) -> None:
    fight.look(sight(None, red=True))
    (hit,) = fight.hits
    assert (hit.damage, hit.confidence) == (None, RED_UNREADABLE)
    assert hit.hp_before == 2307


def test_the_number_of_such_a_hit_is_filled_in_once_it_can_be_read(fight: Fight) -> None:
    (blind,) = fight.look(sight(None, red=True)).hits
    for _ in range(15):  # longer than the window: still the same loss
        fight.look(sight(None))
    (told,) = fight.look(sight(2278)).hits
    fight.quiet(hp=2278)
    assert (told.hit_id, told.revision, told.damage) == (blind.hit_id, 1, 29)
    assert told.frame == blind.frame
    assert len(fight.hits) == 1
    (following,) = fight.look(sight(2249, red=True)).hits
    assert following.hit_id != told.hit_id


def test_a_changed_maximum_is_no_hit(fight: Fight) -> None:
    """Putting on other equipment lowers both numbers."""
    for _ in range(MAXIMUM_LOOKS + 2):
        fight.look(sight(2100, maximum=2100))
    assert not fight.hits
    fight.look(sight(2071, maximum=2100, red=True))
    assert [hit.damage for hit in fight.hits] == [29]


def test_healing_is_no_hit_and_moves_the_mark(fight: Fight) -> None:
    fight.look(sight(2200, red=True))
    fight.look(sight(2250), after_ms=1_000)
    fight.look(sight(2240, red=True), after_ms=1_000)
    assert [hit.damage for hit in fight.hits] == [107, 10]


def test_a_loss_found_after_the_hud_was_away_is_told_with_doubt(fight: Fight) -> None:
    for _ in range(40):  # the map is open for two seconds
        fight.look(None)
    fight.look(sight(2278))
    (hit,) = fight.hits
    assert hit.damage == 29
    assert hit.confidence < LIKENESS * UNSEEN_FLASH


def test_without_a_baseline_the_numbers_still_tell_every_hit() -> None:
    fight = Fight(baseline=None)
    fight.quiet()
    fight.look(sight(2278, red=True))
    fight.quiet(hp=2278)
    (hit,) = fight.hits
    assert (hit.damage, hit.flash) == (29, None)


def test_another_avatar_that_is_redder_is_no_hit(fight: Fight) -> None:
    """Its redness does not fade; the baseline changes only after three quiet seconds."""
    for _ in range(40):
        fight.look(sight(red=True))
    assert not fight.hits


def test_the_scene_where_the_portrait_will_be_is_no_hit() -> None:
    """After a loading screen the bars come first (recordings/i60/s14-04 frame 493)."""
    fight = Fight()
    fight.quiet()
    fight.look(None)
    fight.look(sight(red=True))
    fight.quiet()
    assert not fight.hits
