"""The rule agent's fight mode: when to strike back, with what, and when to stop (Issue #139, option
A; ADR 0001 decisions 3 and 7: rules only, self-defence only, always supervised).

    idle --in a fight--> identify --target confirmed (fight_start)--> attack
    identify, attack --a stop condition--> stopped, the user takes over
    any of them --no glow and no target frame for `over_s` (fight_over)--> idle

A state machine of its own next to `GatherMachine`, which still hands back when it is engaged:
it sends nothing and owns no input, it says what it *would* press. Whoever runs it reads the
result: the workbench's shadow mode writes it down (`agl_workbench.fight_shadow`). Pressing the
keys and going back to gathering are #140.

What it takes on trust from the caller, and assumes the worst about when nobody says:

- whether the target is a creature the archive has confirmed (`TargetCheck`, #127): unknown;
- whether this map is one where fighting back is allowed (`MapCheck`, #92): not allowed.

Checked on every look during a fight, in this order. The transition watchdog, the login screen and
the lease come before all of this and belong to the caller.

1. the fight is over;
2. the stop conditions: own health unreadable, low health, map, time, no target frame, a target that
   is not confirmed, attacks without effect;
3. something is in the way of a key press (a cast bar, a panel): wait;
4. attack: Q when its icon shows it is ready and there is energy for it, else the basic attack.

Assumed, not yet seen in the game (#142): that the space bar starts the basic attack on the
current target. The player says that Q, now "火焰箭", strikes the current target without the mouse;
in the recordings up to 2026-12-24 Q was another skill, aimed with the mouse (docs/game/combat.md).

A step yields notes only when something changes, and the attack last. Times are the capture times of
the frames, so a recording replays exactly as the live picture does.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

from agl_agent.policy.motion import WorldPoint
from agl_contracts import FightKey, Gauge, HudReading, Situation, TargetReading, TargetStanding
from agl_io.capture import Frame


class FightRule(StrEnum):
    """The rules' names, which the records carry as the start of their reason."""

    FIGHT_START = "fight_start"
    ATTACK_Q = "attack_q"
    ATTACK_BASIC = "attack_basic"
    WAIT_EFFECT = "wait_effect"
    WAIT_TARGET = "wait_target"
    WAIT_BUSY = "wait_busy"
    FIGHT_UNREADABLE = "fight_unreadable"
    FIGHT_LOW_HP = "fight_low_hp"
    FIGHT_MAP_NOT_ALLOWED = "fight_map_not_allowed"
    FIGHT_TOO_LONG = "fight_too_long"
    FIGHT_NO_TARGET = "fight_no_target"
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
    """At least this long between two attacks: a cast takes 0.5 to 0.6 s."""
    max_fight_s: float = 30.0
    """The longest fight with one target."""
    min_health: float = 0.5
    """Stop below this share of the player's health."""
    no_effect_attacks: int = 4
    """Stop when this many attacks in a row leave the target's health as it was. An attack shows
    0.6 to 1.4 s after the key at the latest, so two of the four may still be on their way."""
    unknown_target_s: float = 2.0
    no_target_s: float = 2.0
    unreadable_s: float = 2.0
    """How long the player's own health may be unreadable: without it no stop rule works."""
    over_s: float = 2.0
    """No glow and no target frame for this long: the fight is over."""
    q_energy: int = 16
    """With less energy than this Q is not tried: the most a Q has cost in the recordings."""
    healed_share: float = 0.1
    """Health that jumps up by more than this share of its maximum belongs to another creature of
    the same kind: none has been seen to heal in a fight."""

    def __post_init__(self) -> None:
        times = (
            self.attack_every_s,
            self.max_fight_s,
            self.unknown_target_s,
            self.no_target_s,
            self.unreadable_s,
            self.over_s,
        )
        if any(value <= 0 for value in times):
            raise ValueError("times must be positive")
        if not (0 < self.min_health < 1 and 0 < self.healed_share < 1):
            raise ValueError("shares must be between 0 and 1")
        if self.no_effect_attacks < 1 or self.q_energy < 0:
            raise ValueError("at least one attack, and no negative energy")


@dataclass(frozen=True, slots=True)
class FightSight:
    """What one look shows. The defaults are what an unanswered question must read as."""

    reading: HudReading
    target: TargetVerdict = UNKNOWN_TARGET
    map_allowed: bool = False
    q_ready: bool | None = None
    """Whether the Q icon shows it can be used; None when that cannot be told."""
    busy: str | None = None
    """What is in the way of a key press now, e.g. an open panel; None when nothing is."""
    errand: Errand | None = None


@dataclass(frozen=True, slots=True)
class FightNote:
    """One thing the rules say."""

    rule: FightRule
    why: str
    key: FightKey | None = None
    """The key they would press."""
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
    other_health: int | None = None
    """What the health was before it jumped up, which is the health of the other one when two of a
    kind attack at once."""


@dataclass(slots=True)
class _Fight:
    """One fight, from the glow to `fight_over`. Times are in nanoseconds."""

    health_at: int
    """The last look with the player's health."""
    target_at: int
    """The last look with a target frame."""
    target: _Target
    targets: dict[int, _Target] = field(default_factory=dict[int, _Target])
    """The creatures of this fight by their maximum health, which is all the picture tells them
    apart by: the target frame may go back and forth between two of them. Two of the same kind
    share one entry while it does, and so one time limit."""
    quiet_at: int | None = None
    """The last look, if it showed the fight as over; None while it goes on."""
    quiet_ns: int = 0
    """How long the looks in a row have shown it as over. A pause between two of them shows nothing
    and counts for `LONGEST_GAP_S` at most."""
    stopped: bool = False
    attack_at: int | None = None
    said: FightRule | None = None
    """The last wait that was noted, so that it is noted once."""


class FightMachine:
    """The fight rules, one step per look. Not thread safe: one loop owns it."""

    def __init__(self, params: FightParams | None = None) -> None:
        self.params = params or FightParams()
        self.fights = 0
        """How many fights there were, the present one included."""
        self.errand: Errand | None = None
        """What gathering was doing when the last fight began."""
        self._fight: _Fight | None = None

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

    def step(self, sight: FightSight) -> tuple[FightNote, ...]:
        """Take in one new look. Looks must come in order, and the same frame only once."""
        reading = sight.reading
        now = reading.ts.monotonic_ns
        fight = self._fight
        if fight is None:
            if reading.situation is not Situation.FIGHTING:
                return ()
            fight = self._fight = _Fight(now, now, _Target(now))
            self.fights += 1
            self.errand = sight.errand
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
            fight.target = target
            fight.said = None
        if target.health is not None:
            self._compare(target, target.health, health, self.params.healed_share * maximum)
        target.health = health

    @staticmethod
    def _compare(target: _Target, before: int, health: int, jump: float) -> None:
        """Did it lose health, or is the other one of the same kind shown again? Neither of the two
        has died, so they keep one time and one count; a fall back to about what the other one had
        is not the effect of an attack."""
        if health - before > jump:
            target.other_health = before
        elif health < before:
            other = target.other_health
            if other is not None and before - health > jump and other <= health <= other + jump:
                target.other_health = None
            else:
                target.unanswered = 0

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
        share = _share(reading.hp)
        if share is not None and share < params.min_health:
            return _stop(
                FightRule.FIGHT_LOW_HP,
                f"own health {_shown(reading.hp)} is below {params.min_health:.0%}",
            )
        if fight.quiet_at is not None:
            return None  # it looks over; what follows is about a fight that goes on
        if not sight.map_allowed:
            return _stop(
                FightRule.FIGHT_MAP_NOT_ALLOWED,
                "this map is not known to be one where fighting back is allowed",
            )
        lasted_s = _s(now - fight.target.since)
        if lasted_s > params.max_fight_s:
            return _stop(
                FightRule.FIGHT_TOO_LONG,
                f"{lasted_s:.1f} s with this target, more than {params.max_fight_s:g} s; "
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
        return self._stop_for_target(fight, sight, now)

    def _stop_for_target(self, fight: _Fight, sight: FightSight, now: int) -> FightNote | None:
        params, target = self.params, fight.target
        match sight.target.standing:
            case TargetStanding.CONFIRMED:
                target.unknown_since = None
            case TargetStanding.CANDIDATE:
                return _stop(
                    FightRule.FIGHT_UNKNOWN_TARGET,
                    f"the archive has {_target(sight)} only as a candidate",
                )
            case TargetStanding.UNKNOWN:
                if target.unknown_since is None:
                    target.unknown_since = now
                unknown_s = _s(now - target.unknown_since)
                if unknown_s > params.unknown_target_s:
                    return _stop(
                        FightRule.FIGHT_UNKNOWN_TARGET,
                        f"{_target(sight)} was not recognised within {unknown_s:.1f} s",
                    )
        if target.unanswered >= params.no_effect_attacks and self._due(fight, now):
            return _stop(
                FightRule.FIGHT_NO_EFFECT,
                f"{target.unanswered} attacks in a row left {_target(sight)} as it was; it may be "
                "out of reach",
            )
        return None

    # --- fighting ------------------------------------------------------------------------------

    def _act(self, fight: _Fight, sight: FightSight, now: int) -> tuple[FightNote, ...]:
        reading = sight.reading
        if reading.situation is not Situation.FIGHTING:
            return ()  # it may be over, or the HUD is gone: self-defence needs somebody attacking
        if reading.target is None:
            return self._wait(fight, FightRule.WAIT_TARGET, "in a fight, no target frame yet")
        if sight.target.standing is not TargetStanding.CONFIRMED:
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
        if not self._due(fight, now):
            why = f"attacked just now; {_target(sight)}"
            return (*notes, *self._wait(fight, FightRule.WAIT_EFFECT, why))
        busy = sight.busy
        if busy is None and (reading.hp is None or not reading.hp.known):
            busy = f"own health cannot be read ({_problem(reading)})"
        if busy is not None:
            return (*notes, *self._wait(fight, FightRule.WAIT_BUSY, busy))
        return (*notes, self._attack(fight, sight, now))

    def _start(self, sight: FightSight) -> str:
        errand = self.errand
        before = ""
        if errand is not None:
            place = "no node" if errand.target is None else f"the node at {errand.target}"
            before = f"; gathering stood at {errand.position} with {place}"
        return f"in a fight with {_target(sight)}, own health {_shown(sight.reading.hp)}{before}"

    def _attack(self, fight: _Fight, sight: FightSight, now: int) -> FightNote:
        energy = sight.reading.mp
        if sight.q_ready is None:
            why_not = "the Q icon cannot be judged"
        elif not sight.q_ready:
            why_not = "the Q icon shows it is not ready"
        elif energy is None or energy.current is None:
            why_not = "the energy cannot be read"
        elif energy.current < self.params.q_energy:
            why_not = f"energy {energy.current} is below {self.params.q_energy}"
        else:
            why_not = None
        since = self._since_last(fight.target)
        fight.attack_at = now
        fight.target.health_at_attack = fight.target.health
        fight.said = None
        seen = f"{_target(sight)}{since}"
        if why_not is None:
            return FightNote(FightRule.ATTACK_Q, f"Q is ready; {seen}", FightKey.SKILL_Q)
        return FightNote(FightRule.ATTACK_BASIC, f"{why_not}; {seen}", FightKey.SPACE)

    @staticmethod
    def _since_last(target: _Target) -> str:
        """How much the target lost since the last attack on it was decided."""
        if target.health_at_attack is None or target.health is None:
            return ""
        lost = target.health_at_attack - target.health
        if lost == 0:
            return ", unchanged since the last attack"
        return f", {abs(lost)} {'lost' if lost > 0 else 'gained'} since the last attack"

    def _due(self, fight: _Fight, now: int) -> bool:
        at = fight.attack_at
        return at is None or _s(now - at) >= self.params.attack_every_s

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


def _share(gauge: Gauge | None) -> float | None:
    if gauge is None or gauge.current is None or not gauge.maximum:
        return None
    return gauge.current / gauge.maximum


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
