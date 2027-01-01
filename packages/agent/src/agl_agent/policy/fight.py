"""The rule agent's fight mode: when to strike back and when to stop (Issues #139 and #212; ADR 0001
decisions 3 and 7: rules only, and a fight that has begun is fought to its end).

    idle --in a fight--> identify --target confirmed (fight_start)--> attack
    identify, attack --a stop condition--> stopped, the user takes over
    any of them --no glow and no target frame for `over_s` (fight_over)--> idle

A state machine of its own next to `GatherMachine`, which still hands back when it is engaged:
it sends nothing and owns no input, it says what it *would* press. Whoever runs it reads the
result: the workbench's shadow mode writes it down (`agl_workbench.fight_shadow`). Pressing the
keys and going back to gathering are #140.

What it takes on trust from the caller, and assumes the worst about when nobody says:

- whether the target is a creature the archive has confirmed (`TargetCheck`, #127): unknown;
- whether the user has authorised fighting here and now (`MapCheck`, #210): not allowed;
- whether the user said that no player can be attacked on this map: no. Only where they said so may
  the target be anything; elsewhere an unknown one may be a player and is not struck.

Checked on every look during a fight, in this order. The transition watchdog, the login screen and
the lease come before all of this and belong to the caller.

1. the fight is over;
2. the stop conditions: own health unreadable, map, time, no target frame, a target that may be a
   player, attacks without effect. Low health is none (user, 2026-12-27): with nobody there to take
   over, to stop is to stand there and be hit;
3. something is in the way of a key press (a cast bar, a panel): wait;
4. attack with the first skill that can be used (`agl_agent.policy.rotation`, #224);
5. without one the space bar, once for each target. After any attack the character goes on striking
   until the target is dead (`recordings/i142/s27-09`), so it is pressed again only for another
   target, or when the target has lost nothing for `press_again_s`.

A step yields notes only when something changes, and the attack last. Times are the capture times of
the frames, so a recording replays exactly as the live picture does.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Final

from agl_agent.motion import WorldPoint
from agl_agent.policy.rotation import Rotation, RotationParams
from agl_agent.state.combat import Skill, SkillBarLook
from agl_contracts import (
    ClientPoint,
    FightKey,
    Gauge,
    HudReading,
    Situation,
    TargetReading,
    TargetStanding,
)
from agl_io.capture import Frame


class FightRule(StrEnum):
    """The rules' names, which the records carry as the start of their reason."""

    FIGHT_START = "fight_start"
    ATTACK_SKILL = "attack_skill"
    ATTACK_BASIC = "attack_basic"
    WAIT_EFFECT = "wait_effect"
    WAIT_TARGET = "wait_target"
    WAIT_BUSY = "wait_busy"
    FIGHT_UNREADABLE = "fight_unreadable"
    FIGHT_MAP_NOT_ALLOWED = "fight_map_not_allowed"
    FIGHT_TOO_LONG = "fight_too_long"
    FIGHT_NO_TARGET = "fight_no_target"
    FIGHT_NO_GLOW = "fight_no_glow"
    FIGHT_UNKNOWN_TARGET = "fight_unknown_target"
    FIGHT_NO_EFFECT = "fight_no_effect"
    FIGHT_OVER = "fight_over"


@dataclass(frozen=True, slots=True)
class TargetVerdict:
    """What the monster archive says about the target."""

    standing: TargetStanding
    name: str | None = None


UNKNOWN_TARGET: Final = TargetVerdict(TargetStanding.UNKNOWN)

LONGEST_GAP_S: Final = 0.5
"""Two looks further apart than this do not show what was between them. The recordings have up to
0.65 s between two frames."""

type TargetCheck = Callable[[Frame | None, HudReading], TargetVerdict]
"""Asks the archive (#127) about the target of a reading; the frame it was read from is None when a
recorded reading is judged without its picture. Called about 20 times a second in a fight:
it answers from memory at once, `UNKNOWN` while the name is still being read."""
type MapCheck = Callable[[], bool]
"""Whether fighting back is allowed on the current map (#92): False when it is not known."""


def nothing_confirmed(_frame: Frame | None, _reading: HudReading) -> TargetVerdict:
    """The `TargetCheck` without an archive."""
    return UNKNOWN_TARGET


def nowhere_allowed() -> bool:
    """The `MapCheck` while the map cannot be read."""
    return False


@dataclass(frozen=True, slots=True)
class Errand:
    """What gathering was doing when the fight began, for going back to it (#140)."""

    position: WorldPoint
    """Where the character was."""
    target: WorldPoint | None
    """The node it was walking to or gathering."""


@dataclass(frozen=True, slots=True)
class FightParams:
    """The rules' settings, checked against the recorded fights in
    docs/trials/2026-12-25-fight-rules.md."""

    attack_every_s: float = 0.7
    """At least this long between two presses, also when the target frame goes back and forth
    between two creatures."""
    press_again_s: float = 4.0
    """Press again for the same target when it has lost nothing for this long. A far shot shows
    after 0.75 s, and out of reach the character walks up to it first."""
    max_fight_s: float = 120.0
    """The longest fight, whatever its targets (user, 2026-12-27)."""
    no_effect_attacks: int = 4
    """Stop when this many presses in a row leave the target's health as it was,"""
    no_effect_s: float = 12.0
    """and it has lost nothing for this long either: skills are pressed faster than the character
    walks up to a target out of reach."""
    cast_s: float = 2.5
    """For this long after a skill its own cast bar and flash are nothing in the way, or longer if
    it is cast for longer: E is channelled for 1.2 s."""
    rotation: RotationParams = field(default_factory=RotationParams)
    unknown_target_s: float = 2.0
    no_target_s: float = 5.0
    """The next one's frame comes about 1 s after the death of the one before."""
    no_glow_s: float = 5.0
    """A target frame without the glow: nobody fights any more, but the target is still chosen. The
    frame of a dead one stays for 2.1 to 2.3 s (22 fights, Issue #233)."""
    unreadable_s: float = 2.0
    """How long the player's own health may be unreadable: without it no stop rule works."""
    over_s: float = 2.0
    """No glow and no target frame for this long: the fight is over."""
    healed_share: float = 0.1
    """Health that jumps up by more than this share of its maximum belongs to another creature of
    the same kind: none has been seen to heal in a fight."""

    def __post_init__(self) -> None:
        times = (
            self.attack_every_s,
            self.press_again_s,
            self.max_fight_s,
            self.unknown_target_s,
            self.no_target_s,
            self.no_glow_s,
            self.unreadable_s,
            self.over_s,
            self.no_effect_s,
            self.cast_s,
        )
        if any(value <= 0 for value in times):
            raise ValueError("times must be positive")
        if not 0 < self.healed_share < 1:
            raise ValueError("shares must be between 0 and 1")
        if self.no_effect_attacks < 1:
            raise ValueError("at least one attack")


@dataclass(frozen=True, slots=True)
class FightSight:
    """What one look shows. The defaults are what an unanswered question must read as."""

    reading: HudReading
    target: TargetVerdict = UNKNOWN_TARGET
    map_allowed: bool = False
    no_players: bool = False
    """The user said that no player can be attacked here, so the target is a creature."""
    busy: str | None = None
    """What is in the way of a key press now, e.g. an open panel; None when nothing is."""
    errand: Errand | None = None
    skills: SkillBarLook | None = None
    """What the skill icons show; without them only the space bar is used."""
    aim: ClientPoint | None = None
    """Where to click to send a skill towards the target; None when that is not known, and wherever
    a player can be attacked: such a skill hurts whoever stands near the target."""
    place: ClientPoint | None = None
    """The same for a skill that is dropped on the target."""

    @property
    def known(self) -> bool:
        """Whether the target is known not to be a player."""
        return self.no_players or self.target.standing is TargetStanding.CONFIRMED


@dataclass(frozen=True, slots=True)
class FightNote:
    """One thing the rules say."""

    rule: FightRule
    why: str
    key: FightKey | None = None
    """The key they would press."""
    at: ClientPoint | None = None
    """Where they would click right after it."""
    stops: bool = False
    """They stop here and hand back."""

    @property
    def reason(self) -> str:
        return f"{self.rule}: {self.why}"


class FightMode(StrEnum):
    IDLE = "idle"
    """No fight: gathering's business."""
    IDENTIFY = "identify"
    ATTACK = "attack"
    STOPPED = "stopped"
    """Handed back. Nothing more until this fight is over."""


@dataclass(slots=True)
class _Target:
    """One creature in this fight. Times are in nanoseconds."""

    since: int
    """When it was first seen in this fight."""
    health: int | None = None
    """As last read."""
    unknown_since: int | None = None
    confirmed: bool = False
    """`fight_start` was said for it."""
    health_at_attack: int | None = None
    """Its health when the last attack was decided."""
    unanswered: int = 0
    """Attacks sent since it last lost health."""
    hurt_at: int = 0
    """When it last lost health."""
    other_health: int | None = None
    """What the health was before it jumped up, which is the health of the other one when two of a
    kind attack at once."""


@dataclass(slots=True)
class _Fight:
    """One fight, from the glow to `fight_over`. Times are in nanoseconds."""

    since: int
    health_at: int
    """The last look with the player's health."""
    target_at: int
    """The last look with a target frame."""
    looked_at: int
    """The last look, whatever it showed."""
    target: _Target
    targets: dict[int, _Target] = field(default_factory=dict[int, _Target])
    """The creatures of this fight by their maximum health, which is all the picture tells them
    apart by: the target frame may go back and forth between two of them. Two of the same kind
    share one entry while it does."""
    quiet_at: int | None = None
    """The last look, if it showed the fight as over; None while it goes on."""
    quiet_ns: int = 0
    """How long the looks in a row have shown it as over. A pause between two of them shows nothing
    and counts for `LONGEST_GAP_S` at most."""
    dark_ns: int = 0
    """How long the looks have shown a target frame since the last glow; a pause between two of them
    counts as for `quiet_ns`."""
    stopped: bool = False
    attack_at: int | None = None
    attacked: _Target | None = None
    """Whom the last attack was for."""
    skill_at: int | None = None
    """When the last skill was decided on."""
    own_cast_s: float = 0.0
    """How long its cast bar may be seen."""
    said: FightRule | None = None
    """The last wait that was noted, so that it is noted once."""


class FightMachine:
    """The fight rules, one step per look. Not thread safe: one loop owns it."""

    def __init__(self, params: FightParams | None = None) -> None:
        self.params = params or FightParams()
        self._rotation = Rotation(self.params.rotation)
        self.fights = 0
        """How many fights there were, the present one included."""
        self.errand: Errand | None = None
        """What gathering was doing when the last fight began."""
        self.held_up = False
        """At the last look an attack was due and something was in its way."""
        self._struck_first = False
        """The next fight begins with an attack that is under way already."""
        self._fight: _Fight | None = None

    @property
    def placed(self) -> tuple[Skill, ...]:
        """The icons of the skills for which `FightSight.aim` or `place` is wanted."""
        return self._rotation.placed

    def may_hit_others(self, key: FightKey) -> bool:
        """Whether this key's skill may hurt a player who stands near the target."""
        return self._rotation.may_hit_others(key)

    @property
    def mode(self) -> FightMode:
        fight = self._fight
        if fight is None:
            return FightMode.IDLE
        if fight.stopped:
            return FightMode.STOPPED
        return FightMode.ATTACK if fight.target.confirmed else FightMode.IDENTIFY

    def attacked(self) -> None:
        """An attack really went out. Until this is said, attacks that were only decided do not
        count for `fight_no_effect`: a key nobody pressed cannot have an effect."""
        if self._fight is not None:
            self._fight.target.unanswered += 1

    def struck_first(self, begun: bool = True) -> None:
        """A click has begun an attack: the character strikes by itself, so the first target needs
        no key unless it loses nothing for `press_again_s`. False: nothing came of the click."""
        self._struck_first = begun

    def not_sent(self) -> None:
        """The attack just decided was refused: decide it again after `attack_every_s`, not only
        after `press_again_s`. The first press of a fight waits for three records and is too late
        in about one of ten (docs/trials/2026-12-27-strike-back.md)."""
        if self._fight is not None:
            self._fight.attacked = None
            if self._fight.skill_at is not None and self._fight.skill_at == self._fight.attack_at:
                self._fight.skill_at = None
                self._rotation.not_sent()

    def walked(self) -> None:
        """The character has walked, which ended its basic attacks: begin them again."""
        if self._fight is not None:
            self._fight.attacked = None

    def knocked_down(self) -> None:
        """The character lies on the ground: this fight is over, and lost."""
        self._fight = None

    def step(self, sight: FightSight) -> tuple[FightNote, ...]:
        """Take in one new look. Looks must come in order, and the same frame only once."""
        reading = sight.reading
        now = reading.ts.monotonic_ns
        self.held_up = False
        fight = self._fight
        if fight is None:
            if reading.situation is not Situation.FIGHTING:
                return ()
            fight = self._fight = _Fight(now, now, now, now, _Target(now))
            self.fights += 1
            self.errand = sight.errand
            if self._struck_first:
                fight.attack_at, fight.attacked = now, fight.target
            self._struck_first = False
            self._rotation.new_target()
        self._take_in(fight, reading, now)
        quiet_s = _s(fight.quiet_ns)
        if quiet_s >= self.params.over_s:
            self._fight = None
            over = f"no glow and no target frame for {quiet_s:.1f} s"
            return (FightNote(FightRule.FIGHT_OVER, over),)
        if fight.stopped:
            return ()
        stop = self._stop(fight, sight, now)
        if stop is not None:
            fight.stopped = True
            return (stop,)
        return self._act(fight, sight, now)

    # --- what a look adds ----------------------------------------------------------------------

    def _take_in(self, fight: _Fight, reading: HudReading, now: int) -> None:
        if reading.situation is None or reading.target is not None or _glows(reading):
            fight.quiet_at, fight.quiet_ns = None, 0  # without the HUD nobody can say it is over
        else:
            if fight.quiet_at is not None:
                fight.quiet_ns += min(now - fight.quiet_at, round(LONGEST_GAP_S * 1e9))
            fight.quiet_at = now
        if reading.situation in (None, Situation.FIGHTING) or _glows(reading):
            fight.dark_ns = 0
        elif reading.target is not None:  # a frame that blinks starts nothing again
            fight.dark_ns += min(now - fight.looked_at, round(LONGEST_GAP_S * 1e9))
        fight.looked_at = now
        if reading.hp is not None and reading.hp.known:
            fight.health_at = now
        if reading.target is not None:
            fight.target_at = now
            health = reading.target.hp
            if health.current is not None and health.maximum is not None:
                self._take_in_target(fight, health.current, health.maximum, now)

    def _take_in_target(self, fight: _Fight, health: int, maximum: int, now: int) -> None:
        target = fight.targets.get(maximum)
        if target is None or (target.health == 0 and health > 0):
            # One is dead and the next one strikes, or a second one joined in: start again with
            # it. The first target of the fight has been waited on since the fight began.
            target = _Target(now) if fight.targets else fight.target
            fight.targets[maximum] = target
        if target is not fight.target:
            self._rotation.new_target()
            fight.target = target
            fight.said = None
        if target.health is not None:
            jump = self.params.healed_share * maximum
            if self._compare(target, target.health, health, jump):
                target.hurt_at = now
                self._rotation.landed(target.health - health)
            elif health - target.health > jump and fight.attacked is target:
                fight.attacked = None  # another one of its kind is shown: it was not struck yet
        target.health = health

    @staticmethod
    def _compare(target: _Target, before: int, health: int, jump: float) -> bool:
        """Did it lose health, or is the other one of the same kind shown again? Neither of the two
        has died, so they keep one count; a fall back to about what the other one had is not the
        effect of an attack."""
        if health - before > jump:
            target.other_health = before
        elif health < before:
            other = target.other_health
            if other is not None and before - health > jump and other <= health <= other + jump:
                target.other_health = None
            else:
                target.unanswered = 0
                return True
        return False

    # --- stopping ------------------------------------------------------------------------------

    def _stop(self, fight: _Fight, sight: FightSight, now: int) -> FightNote | None:
        reading, params = sight.reading, self.params
        blind_s = _s(now - fight.health_at)
        if blind_s > params.unreadable_s:
            return _stop(
                FightRule.FIGHT_UNREADABLE,
                f"the player's own health could not be read for {blind_s:.1f} s "
                f"({_problem(reading)})",
            )
        if fight.quiet_at is not None:
            return None  # it looks over; what follows is about a fight that goes on
        if not sight.map_allowed:
            return _stop(
                FightRule.FIGHT_MAP_NOT_ALLOWED,
                "the user has not authorised fighting on this map now, or it is not known",
            )
        lasted_s = _s(now - fight.since)
        if lasted_s > params.max_fight_s:
            return _stop(
                FightRule.FIGHT_TOO_LONG,
                f"the fight has lasted {lasted_s:.1f} s, more than {params.max_fight_s:g} s; "
                f"target {_target(sight)}",
            )
        if reading.situation is None:
            return None  # what the target frame shows is not known
        if reading.target is None:
            gone_s = _s(now - fight.target_at)
            if gone_s > params.no_target_s:
                return _stop(
                    FightRule.FIGHT_NO_TARGET,
                    f"in a fight without a target frame for {gone_s:.1f} s",
                )
            return None
        dark_s = _s(fight.dark_ns)
        if dark_s > params.no_glow_s:
            return _stop(
                FightRule.FIGHT_NO_GLOW,
                f"{_target(sight)} is still chosen, but nobody has fought for {dark_s:.1f} s",
            )
        return self._stop_for_target(fight, sight, now)

    def _stop_for_target(self, fight: _Fight, sight: FightSight, now: int) -> FightNote | None:
        params, target = self.params, fight.target
        match sight.target.standing:
            case _ if sight.known:
                target.unknown_since = None
            case TargetStanding.CANDIDATE:
                return _stop(
                    FightRule.FIGHT_UNKNOWN_TARGET,
                    f"the archive has {_target(sight)} only as a candidate, and it may be a player",
                )
            case _:
                if target.unknown_since is None:
                    target.unknown_since = now
                unknown_s = _s(now - target.unknown_since)
                if unknown_s > params.unknown_target_s:
                    return _stop(
                        FightRule.FIGHT_UNKNOWN_TARGET,
                        f"{_target(sight)} was not recognised within {unknown_s:.1f} s, and it may "
                        "be a player",
                    )
        if target.unanswered >= params.no_effect_attacks and self._in_vain(fight, now):
            return _stop(
                FightRule.FIGHT_NO_EFFECT,
                f"{target.unanswered} attacks in a row left {_target(sight)} as it was; it may be "
                "out of reach",
            )
        return None

    def _in_vain(self, fight: _Fight, now: int) -> bool:
        """Whether the attacks have had the time to show: skills go out faster than they land."""
        if fight.skill_at is None or fight.skill_at != fight.attack_at:
            return self._due(fight, now)
        target = fight.target
        return _s(now - max(target.since, target.hurt_at)) > self.params.no_effect_s

    # --- fighting ------------------------------------------------------------------------------

    def _act(self, fight: _Fight, sight: FightSight, now: int) -> tuple[FightNote, ...]:
        reading = sight.reading
        if reading.situation is not Situation.FIGHTING:
            return ()  # it may be over, or the HUD is gone: self-defence needs somebody attacking
        if reading.target is None:
            return self._wait(fight, FightRule.WAIT_TARGET, "in a fight, no target frame yet")
        if not sight.known:
            return self._wait(
                fight, FightRule.WAIT_TARGET, f"in a fight, {_target(sight)} is not recognised yet"
            )
        if reading.target.hp.current == 0:
            return self._wait(fight, FightRule.WAIT_TARGET, f"{_target(sight)} is dead")
        notes: list[FightNote] = []
        if not fight.target.confirmed:
            fight.target.confirmed = True
            fight.said = None
            notes.append(FightNote(FightRule.FIGHT_START, self._start(sight)))
        choice = self._rotation.choose(
            sight.skills,
            _energy(reading),
            reading.target.hp.current,
            now,
            sight.aim,
            place=sight.place,
            no_players=sight.no_players,
        )
        skill = None if choice is None or not self._paced(fight, now) else choice.key
        if skill is None and (choice is not None or not self._due(fight, now)):
            why = f"attacking; {_target(sight)}"
            return (*notes, *self._wait(fight, FightRule.WAIT_EFFECT, why))
        busy = sight.busy
        if busy is None and (reading.hp is None or not reading.hp.known):
            busy = f"own health cannot be read ({_problem(reading)})"
        if busy is not None:
            own = fight.skill_at is not None and _s(now - fight.skill_at) < fight.own_cast_s
            self.held_up = not own
            return (*notes, *self._wait(fight, FightRule.WAIT_BUSY, busy))
        if skill is not None and choice is not None:
            self._rotation.used(skill, now)
            fight.skill_at = now
            fight.own_cast_s = max(self.params.cast_s, self._rotation.cast_s(skill))
            attack = self._attack(fight, sight, now, skill, choice.why)
            return (*notes, replace(attack, at=choice.at))
        return (*notes, self._attack(fight, sight, now))

    def _start(self, sight: FightSight) -> str:
        errand = self.errand
        before = ""
        if errand is not None:
            place = "no node" if errand.target is None else f"the node at {errand.target}"
            before = f"; gathering stood at {errand.position} with {place}"
        return f"in a fight with {_target(sight)}, own health {_shown(sight.reading.hp)}{before}"

    def _attack(
        self,
        fight: _Fight,
        sight: FightSight,
        now: int,
        key: FightKey = FightKey.SPACE,
        chosen: str | None = None,
    ) -> FightNote:
        target = fight.target
        again = "" if fight.attacked is not target or chosen else "no effect so far; "
        since = self._since_last(target)
        fight.attack_at, fight.attacked = now, target
        target.health_at_attack = target.health
        fight.said = None
        rule = FightRule.ATTACK_BASIC if chosen is None else FightRule.ATTACK_SKILL
        if chosen is None:
            chosen = self._rotation.no_skills
        why = "" if chosen is None else f"{chosen}; "
        return FightNote(rule, f"{why}{again}{_target(sight)}{since}", key)

    @staticmethod
    def _since_last(target: _Target) -> str:
        """How much the target lost since the last attack on it was decided."""
        if target.health_at_attack is None or target.health is None:
            return ""
        lost = target.health_at_attack - target.health
        if lost == 0:
            return ", unchanged since the last attack"
        return f", {abs(lost)} {'lost' if lost > 0 else 'gained'} since the last attack"

    def _paced(self, fight: _Fight, now: int) -> bool:
        return fight.attack_at is None or _s(now - fight.attack_at) >= self.params.attack_every_s

    def _due(self, fight: _Fight, now: int) -> bool:
        """Whether a press of the space bar is wanted: the first for this target, or one more when
        the last had no effect."""
        at, target = fight.attack_at, fight.target
        if at is None:
            return True
        if fight.attacked is not target:
            return _s(now - at) >= self.params.attack_every_s
        return _s(now - max(at, target.hurt_at)) >= self.params.press_again_s

    @staticmethod
    def _wait(fight: _Fight, rule: FightRule, why: str) -> tuple[FightNote, ...]:
        if fight.said is rule:
            return ()
        fight.said = rule
        return (FightNote(rule, why),)


def _stop(rule: FightRule, why: str) -> FightNote:
    return FightNote(rule, why, stops=True)


def _glows(reading: HudReading) -> bool:
    """Whether this very look saw the glow: `fighting` needs two in a row."""
    return reading.glow_at is not None and reading.glow_at == reading.ts


def _s(ns: int) -> float:
    return ns / 1e9


def _energy(reading: HudReading) -> int | None:
    return None if reading.mp is None else reading.mp.current


def _shown(gauge: Gauge | None) -> str:
    return "unknown" if gauge is None or not gauge.known else f"{gauge.current}/{gauge.maximum}"


def _problem(reading: HudReading) -> str:
    if reading.hp is None:
        return "the player's frame is not up"
    return "readable now" if reading.hp.problem is None else reading.hp.problem.value


def _target(sight: FightSight) -> str:
    """The target in a few words, e.g. "偷猎者 level 3 436/480"."""
    target: TargetReading | None = sight.reading.target
    if target is None:
        return "no target frame"
    name = sight.target.name or "the target"
    level = "level unknown" if target.level is None else f"level {target.level}"
    return f"{name} {level} {_shown(target.hp)}"
