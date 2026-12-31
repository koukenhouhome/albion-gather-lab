"""The counterattack rules: every rule fires when it should and not a moment before (Issue #139)."""

from dataclasses import dataclass, field, replace
from itertools import pairwise

import pytest

from agl_agent.policy import (
    UNKNOWN_TARGET,
    Errand,
    FightMachine,
    FightMode,
    FightNote,
    FightParams,
    FightRule,
    FightSight,
    TargetVerdict,
    WorldPoint,
    nowhere_allowed,
)
from agl_agent.state.combat import Skill, SkillBarLook, SkillLook, SkillState
from agl_contracts import (
    FightKey,
    FrameRef,
    Gauge,
    GaugeProblem,
    HudReading,
    Situation,
    TargetReading,
    TargetStanding,
    Timestamp,
)

LOOK_S = 0.05
FULL = 2307
POACHER = TargetVerdict(TargetStanding.CONFIRMED, "偷猎者")
CANDIDATE = TargetVerdict(TargetStanding.CANDIDATE, "偷猎者")
UNREAD = Gauge(confidence=0.0, problem=GaugeProblem.NOT_READ)


def gauge(current: int | None, maximum: int) -> Gauge:
    return UNREAD if current is None else Gauge(current=current, maximum=maximum, confidence=0.95)


@dataclass
class Game:
    """What the screen shows; `look` gives the machine one more look 50 ms later."""

    machine: FightMachine = field(default_factory=FightMachine)
    now: float = 100.0
    frame: int = 0
    hud: bool = True
    glow: bool = True
    hp: int | None = FULL
    mp: int | None = 352
    target: tuple[int | None, int] | None = (480, 480)
    archive: TargetVerdict = POACHER
    map_allowed: bool = True
    no_players: bool = False
    busy: str | None = None
    errand: Errand | None = None
    skills: SkillBarLook | None = None
    notes: list[tuple[float, FightNote]] = field(default_factory=list[tuple[float, FightNote]])
    """(seconds since the first look, note)."""

    def look(self) -> tuple[FightNote, ...]:
        self.now += LOOK_S
        self.frame += 1
        ns = round(self.now * 1e9)
        ts = Timestamp(monotonic_ns=ns, session_ns=ns)
        target = self.target if self.hud else None
        situation = Situation.NO_TARGET if target is None else Situation.SELECTED
        reading = HudReading(
            ts=ts,
            frame=FrameRef(frame_id=self.frame),
            detector="combat_hud",
            version="1",
            situation=(Situation.FIGHTING if self.glow else situation) if self.hud else None,
            glow_at=ts if self.glow and self.hud else None,
            hp=gauge(self.hp, FULL) if self.hud else None,
            mp=gauge(self.mp, 352) if self.hud else None,
            target=None
            if target is None
            else TargetReading(hp=gauge(*target), mp=UNREAD, level=3, level_confidence=1.0),
        )
        sight = FightSight(
            reading,
            self.archive,
            self.map_allowed,
            self.no_players,
            self.busy,
            self.errand,
            self.skills,
        )
        new = self.machine.step(sight)
        self.notes += [(round((self.frame - 1) * LOOK_S, 2), note) for note in new]
        return new

    def watch(self, seconds: float) -> list[FightNote]:
        """Look for this long; the notes that came."""
        return [note for _ in range(round(seconds / LOOK_S)) for note in self.look()]

    def rules(self) -> list[FightRule]:
        return [note.rule for _, note in self.notes]

    @property
    def stop(self) -> tuple[float, FightRule] | None:
        return next(((at, note.rule) for at, note in self.notes if note.stops), None)


@pytest.fixture
def game() -> Game:
    return Game()


# --- starting --------------------------------------------------------------------------------


def test_nothing_happens_without_a_fight(game: Game) -> None:
    game.glow = False  # a target is selected, nobody has struck
    assert game.watch(5) == []
    assert game.machine.mode is FightMode.IDLE
    assert game.machine.fights == 0


def test_a_confirmed_attacker_is_struck_back_at_once(game: Game) -> None:
    start, attack = game.look()
    assert start.rule is FightRule.FIGHT_START
    assert start.key is None
    assert "偷猎者 level 3 480/480" in start.reason
    assert start.reason.startswith("fight_start: ")
    assert (attack.rule, attack.key) == (FightRule.ATTACK_BASIC, FightKey.SPACE)
    assert game.machine.mode is FightMode.ATTACK


def test_the_start_remembers_what_gathering_was_doing(game: Game) -> None:
    game.errand = Errand(WorldPoint(10, 20), WorldPoint(130, 20))
    start, _ = game.look()
    assert game.machine.errand == game.errand
    assert "gathering stood at" in start.reason
    game.errand = None  # the caller stopped gathering; the first answer stays
    game.look()
    assert game.machine.errand == Errand(WorldPoint(10, 20), WorldPoint(130, 20))


def test_the_name_may_take_a_moment(game: Game) -> None:
    game.archive = UNKNOWN_TARGET
    assert [note.rule for note in game.watch(1.0)] == [FightRule.WAIT_TARGET]
    assert game.machine.mode is FightMode.IDENTIFY
    game.archive = POACHER
    assert [note.rule for note in game.look()] == [FightRule.FIGHT_START, FightRule.ATTACK_BASIC]


# --- attacking -------------------------------------------------------------------------------


def test_one_press_is_enough_while_the_target_loses_health(game: Game) -> None:
    """The character goes on by itself until the target is dead (`recordings/i142/s27-09`)."""
    for health in range(480, 0, -20):
        game.target = (health, 480)
        game.watch(1.0)
    attacks = [at for at, note in game.notes if note.key is not None]
    assert attacks == [0.0]
    assert game.rules() == [
        FightRule.FIGHT_START,
        FightRule.ATTACK_BASIC,
        FightRule.WAIT_EFFECT,
    ]


def test_without_an_effect_it_is_pressed_again_after_a_while(game: Game) -> None:
    game.watch(3.0)
    game.target = (450, 480)  # at 3 s: the wait starts there
    game.watch(10.0)
    attacks = [at for at, note in game.notes if note.key is not None]
    assert attacks == pytest.approx([0.0, 7.0, 11.0])


def test_another_target_is_struck_at_once_but_never_faster_than_the_pace(game: Game) -> None:
    game.watch(2.0)
    for number in range(12):  # the frame goes back and forth on every look
        game.target = (300, 480 + number % 2)
        game.look()
        game.look()
    attacks = [at for at, note in game.notes if note.key is not None]
    assert attacks[:2] == [0.0, 2.1]
    assert all(b - a >= 0.7 - 1e-6 for a, b in pairwise(attacks))


def test_the_effect_is_told_with_the_next_attack(game: Game) -> None:
    game.look()
    game.target = (311, 480)
    attack = game.watch(4.05)[-1]
    assert attack.rule is FightRule.ATTACK_BASIC
    assert "169 lost since the last attack" in attack.reason
    assert "unchanged since the last attack" in game.watch(4.0)[-1].reason


def test_an_open_panel_is_waited_out(game: Game) -> None:
    """The inventory opened in the middle of a fight."""
    game.look()
    game.busy = "a panel is open (inventory_panel)"
    notes = game.watch(4.5)
    assert [note.rule for note in notes] == [FightRule.WAIT_EFFECT, FightRule.WAIT_BUSY]
    assert "inventory_panel" in notes[-1].reason
    game.busy = None
    assert [note.rule for note in game.look()] == [FightRule.ATTACK_BASIC]


def test_a_dead_target_is_not_struck(game: Game) -> None:
    game.look()
    game.target = (0, 480)
    assert [note.key for note in game.watch(1.0)] == [None]


def test_without_the_glow_nobody_is_struck(game: Game) -> None:
    """Self-defence: the target is still selected, but it has stopped fighting."""
    game.look()
    game.glow = False
    assert all(note.key is None for note in game.watch(5.0))


# --- stopping --------------------------------------------------------------------------------


def test_low_health_stops_no_fight(game: Game) -> None:
    """Nobody may be there to take over (user, 2026-12-27)."""
    game.look()
    game.hp, game.target = 27, (100, 480)
    game.watch(3.0)
    assert game.stop is None
    game.target = (343, 343)  # and the next one is still struck back at
    assert game.look()[-1].key is FightKey.SPACE


def test_a_fight_that_takes_too_long_stops_whatever_the_targets(game: Game) -> None:
    for number in range(12):
        game.target = (400 + number, 400 + number)
        game.watch(10.0)
    assert game.stop is None
    game.watch(0.1)
    assert game.stop == (120.05, FightRule.FIGHT_TOO_LONG)


def test_attacks_without_effect_stop_the_fight(game: Game) -> None:
    for _ in range(4):
        assert game.watch(4.0)[-1].rule is not FightRule.FIGHT_NO_EFFECT
        game.machine.attacked()
    assert game.stop is None
    (note,) = game.watch(0.05)
    assert note.rule is FightRule.FIGHT_NO_EFFECT
    assert "4 attacks in a row" in note.reason


def test_any_effect_starts_the_count_again(game: Game) -> None:
    for attack in range(20):
        game.watch(4.0)
        game.machine.attacked()
        if attack % 3 == 2:
            assert game.target is not None
            game.target = (480 - attack, 480)
    assert game.stop is None


def test_attacks_nobody_sent_have_no_effect_to_miss(game: Game) -> None:
    """Shadow mode: the target keeps its health because no key was pressed."""
    game.watch(60.0)
    assert game.stop is None


@pytest.mark.parametrize("archive", [UNKNOWN_TARGET, CANDIDATE])
def test_where_no_player_can_be_attacked_anything_is_struck_back_at(
    game: Game, archive: TargetVerdict
) -> None:
    game.archive, game.no_players = archive, True
    start, attack = game.look()
    assert (start.rule, attack.key) == (FightRule.FIGHT_START, FightKey.SPACE)
    game.watch(3.0)
    assert game.stop is None


def test_a_fall_ends_the_fight(game: Game) -> None:
    game.watch(1.0)
    game.machine.knocked_down()
    assert game.machine.mode is FightMode.IDLE
    game.glow, game.target = False, None
    assert game.watch(3.0) == []


def test_a_candidate_is_left_alone_at_once(game: Game) -> None:
    game.archive = CANDIDATE
    (note,) = game.look()
    assert (note.rule, note.stops) == (FightRule.FIGHT_UNKNOWN_TARGET, True)
    assert "candidate" in note.reason


def test_a_target_nobody_recognises_stops_after_two_seconds(game: Game) -> None:
    game.archive = UNKNOWN_TARGET
    game.watch(2.05)
    assert game.stop is None
    game.watch(0.1)
    assert game.stop == (2.05, FightRule.FIGHT_UNKNOWN_TARGET)
    assert all(note.key is None for _, note in game.notes)


def test_a_fight_without_a_target_frame_stops_after_five_seconds(game: Game) -> None:
    game.target = None
    game.watch(5.05)
    assert game.stop is None
    game.watch(0.1)
    assert game.stop == (5.05, FightRule.FIGHT_NO_TARGET)
    assert game.rules() == [FightRule.WAIT_TARGET, FightRule.FIGHT_NO_TARGET]


def test_a_target_nobody_fights_any_more_stops_after_five_seconds(game: Game) -> None:
    """It stays chosen, so this is not the end of the fight; it took 120 s before (#233)."""
    game.watch(1.0)
    game.glow = False
    game.watch(4.9)
    assert game.stop is None
    game.watch(0.3)
    assert game.stop == (pytest.approx(6.0, abs=0.1), FightRule.FIGHT_NO_GLOW)


def test_a_blinking_target_frame_without_the_glow_does_not_go_on_for_ever(game: Game) -> None:
    game.watch(1.0)
    game.glow = False
    for number in range(140):
        game.target = None if number % 20 == 19 else (480, 480)
        game.look()
    assert game.stop is not None
    assert game.stop[1] is FightRule.FIGHT_NO_GLOW


def test_a_pause_before_a_look_without_the_glow_is_no_reason_to_stop(game: Game) -> None:
    """The first look after it shows the target dead: the fight was won meanwhile."""
    game.watch(1.0)
    game.now += 6.0
    game.glow, game.target = False, (0, 480)
    game.watch(2.0)
    assert game.stop is None


def test_a_glow_now_and_then_is_a_fight_that_goes_on(game: Game) -> None:
    for number in range(12):
        game.target = (480 - 10 * number, 480)
        game.glow = number % 4 == 0  # away for three seconds
        game.watch(1.0)
    assert game.stop is None


Q_ONLY = SkillBarLook({Skill.Q: SkillLook(SkillState.READY)})


def test_skills_without_effect_stop_the_fight_and_keep_the_pace(game: Game) -> None:
    game.skills = Q_ONLY
    for _ in range(round(16 / LOOK_S)):
        if any(note.key is not None for note in game.look()):
            game.machine.attacked()
    pressed = [at for at, note in game.notes if note.key is FightKey.SKILL_Q]
    assert len(pressed) > 4
    assert min(b - a for a, b in pairwise(pressed)) >= 0.7 - 1e-6
    assert game.stop is not None
    at, rule = game.stop
    assert rule is FightRule.FIGHT_NO_EFFECT
    assert 12.0 <= at <= 13.5


def test_no_key_is_decided_on_a_look_without_the_own_health(game: Game) -> None:
    game.hp = None
    assert not any(note.key for note in game.watch(1.0))
    game.hp = FULL
    assert any(note.key for note in game.look())


def test_a_map_that_is_not_allowed_stops_before_the_first_attack(game: Game) -> None:
    game.map_allowed = nowhere_allowed()
    (note,) = game.look()
    assert (note.rule, note.stops) == (FightRule.FIGHT_MAP_NOT_ALLOWED, True)


def test_health_that_stays_unreadable_stops_the_fight(game: Game) -> None:
    game.look()
    game.hp = None
    notes = game.watch(2.0)
    assert all(note.key is None for note in notes)  # no attack while nobody knows the health
    assert game.stop is None
    (note,) = game.look()
    assert note.rule is FightRule.FIGHT_UNREADABLE
    assert "not_read" in note.reason


def test_a_picture_without_the_hud_stops_the_fight(game: Game) -> None:
    """The connection dropped in a fight: a loading or black screen, then the login."""
    game.look()
    game.hud = False
    assert game.watch(2.0) == []
    (note,) = game.look()
    assert note.rule is FightRule.FIGHT_UNREADABLE
    assert "not up" in note.reason
    assert game.watch(10.0) == []  # and it is not called over: nobody can see that


def test_a_moment_without_numbers_is_no_reason_to_stop(game: Game) -> None:
    game.look()
    for _ in range(5):
        game.hp = None
        game.watch(1.5)
        game.hp = FULL
        game.look()
    assert game.stop is None


def test_after_a_stop_it_stays_silent_until_the_fight_is_over(game: Game) -> None:
    game.map_allowed = False
    game.watch(5.0)
    assert game.rules() == [FightRule.FIGHT_MAP_NOT_ALLOWED]
    game.map_allowed = True  # allowed again: still the user's fight
    assert game.watch(5.0) == []
    game.glow, game.target = False, None
    assert [note.rule for note in game.watch(2.5)] == [FightRule.FIGHT_OVER]
    game.glow, game.target = True, (480, 480)
    assert FightRule.ATTACK_BASIC in [note.rule for note in game.look()]
    assert game.machine.fights == 2


# --- several targets, and the end ----------------------------------------------------------------


def test_the_fight_is_over_two_seconds_after_the_glow_and_the_target(game: Game) -> None:
    game.watch(1.0)
    game.glow, game.target = False, None
    assert game.watch(2.0) == []
    (note,) = game.look()
    assert (note.rule, note.stops) == (FightRule.FIGHT_OVER, False)
    assert game.machine.mode is FightMode.IDLE


@pytest.mark.parametrize("stopped", [False, True])
def test_a_gap_in_the_looks_is_not_two_quiet_seconds(game: Game, stopped: bool) -> None:
    """The look or the capture hung for 3 s and then missed the glow and the frame once. Nobody saw
    the fight end, so its time goes on, and a stop stays a stop."""
    game.watch(110.0)
    if stopped:
        game.map_allowed = False
        game.look()
        game.map_allowed = True
    game.now += 3.0
    game.glow, game.target = False, None
    assert game.look() == ()
    game.glow, game.target = True, (480, 480)
    notes = game.watch(10.0)
    assert game.machine.fights == 1
    assert FightRule.FIGHT_OVER not in game.rules()
    if stopped:
        assert notes == []
    else:
        assert notes[-1].rule is FightRule.FIGHT_TOO_LONG


def test_a_glow_that_comes_back_goes_on_with_the_same_fight(game: Game) -> None:
    game.watch(1.0)
    game.glow, game.target = False, None
    game.watch(1.5)
    game.glow, game.target = True, (300, 480)
    game.watch(1.0)
    assert FightRule.FIGHT_OVER not in game.rules()
    assert game.machine.fights == 1


def test_a_target_frame_that_blinks_does_not_start_anything_again(game: Game) -> None:
    """In `recordings/i46/s4-04` the target frame is gone for a look in the middle of a fight."""
    for _ in range(80):
        game.target = (300, 480)
        game.watch(1.0)
        game.target = None
        game.watch(0.5)
    assert game.rules().count(FightRule.FIGHT_START) == 1
    game.target = (300, 480)
    game.watch(1.0)
    assert game.stop == (120.05, FightRule.FIGHT_TOO_LONG)


def test_the_next_attacker_is_checked_on_its_own(game: Game) -> None:
    game.watch(20.0)
    game.target, game.archive = (1302, 1302), UNKNOWN_TARGET
    assert all(note.key is None for note in game.watch(1.0))
    game.archive = TargetVerdict(TargetStanding.CONFIRMED, "残酷的割喉者")
    assert [note.rule for note in game.look()] == [FightRule.FIGHT_START, FightRule.ATTACK_BASIC]
    assert game.machine.fights == 1


def test_the_next_attacker_of_the_same_kind_is_struck_at_once(game: Game) -> None:
    """The character only selects the next one, it does not strike it by itself (#199)."""
    game.target = (30, 480)
    game.watch(1.0)
    game.target = (0, 480)
    game.look()
    game.target = None
    game.watch(0.5)
    game.target = (480, 480)
    assert [note.rule for note in game.look()] == [FightRule.FIGHT_START, FightRule.ATTACK_BASIC]


def test_a_healthier_one_of_the_same_kind_is_struck_though_nobody_saw_the_first_die(
    game: Game,
) -> None:
    game.target = (30, 480)
    game.watch(1.0)
    game.target = (480, 480)
    assert game.look()[-1].key is FightKey.SPACE


@pytest.mark.parametrize("blinks", [False, True])
def test_changing_between_two_of_a_kind_is_no_effect(game: Game, blinks: bool) -> None:
    """Both are out of reach: the health shown falls only because the other one is shown again."""
    sent = 0
    while game.stop is None:
        for health in (400, 100):
            if blinks:
                game.target = None
                game.look()
            game.target = (health, 480)
            for note in game.watch(0.7):
                if note.key is not None:
                    game.machine.attacked()
                    sent += 1
        assert game.now < 200
    assert game.stop[1] is FightRule.FIGHT_NO_EFFECT
    assert sent == 5  # the first change cannot be told from an effect, after that four count


def test_the_other_one_of_a_kind_can_be_hurt(game: Game) -> None:
    """After a change to the healthier one, what it loses is an effect like any other."""
    game.target = (100, 480)
    game.watch(1.0)
    for health in range(480, 180, -20):
        game.target = (health, 480)
        game.watch(0.7)
        game.machine.attacked()
    assert game.stop is None


def test_a_target_that_comes_back_is_no_new_start(game: Game) -> None:
    """The target frame goes back and forth between two attackers (`recordings/i46/s4-03`)."""
    for _ in range(10):
        game.target = (600, 685)
        game.watch(1.0)
        game.target = (500, 543)
        game.watch(1.0)
    assert game.rules().count(FightRule.FIGHT_START) == 2


# --- the settings ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "wrong",
    [
        {"attack_every_s": 0},
        {"max_fight_s": -1},
        {"press_again_s": 0},
        {"healed_share": 1.0},
        {"no_effect_attacks": 0},
    ],
)
def test_settings_that_make_no_sense_are_refused(wrong: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r"must|at least"):
        FightParams(**wrong)  # pyright: ignore[reportArgumentType]


def test_the_defaults_know_nobody_and_allow_nothing() -> None:
    sight = FightSight(HudReadingStub)
    assert sight.target.standing is TargetStanding.UNKNOWN
    assert not sight.map_allowed
    assert not sight.no_players
    assert not sight.known
    assert replace(sight, map_allowed=True).target.name is None


HudReadingStub = HudReading(
    ts=Timestamp(monotonic_ns=1, session_ns=1),
    frame=FrameRef(frame_id=0),
    detector="combat_hud",
    version="1",
    situation=None,
)
"""A reading for the calls that do not look at it."""


def test_a_pause_between_two_quiet_looks_is_not_the_end(game: Game) -> None:
    """Nobody saw what was between them (#140, safety review)."""
    game.watch(1.0)
    game.glow, game.target = False, None
    game.look()
    game.now += 5
    game.look()
    assert FightRule.FIGHT_OVER not in game.rules()
    game.watch(1.6)
    assert FightRule.FIGHT_OVER in game.rules()
