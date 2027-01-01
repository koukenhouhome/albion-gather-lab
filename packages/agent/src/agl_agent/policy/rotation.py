"""Which skill to use next in a fight (Issues #224 and #254): the first one of a list that can be
used and is worth it, judged afresh on every look, so a key that did nothing or a cast that broke
off puts nothing out of step.

What is on the keys comes as a `Loadout`; what each skill is for, how it is aimed and what it costs
comes from the table (`agl_agent.gear.skills`). Of Q, W and E those that hurt are used:

    strong skills   (a cooldown of 10 s or more) while the target has enough health left to be worth
                    one: the one that hurts most first, but at a target with much health the one
                    that works soonest, because the others still come
    quick skills    (the others) while what is already on its way does not kill the target
    nothing         the character strikes by itself after any attack, or the space bar makes it

With the skills worn now (`WORN`) that is E (Pyroblast), W (Raging Flare), Q (Firebolt), and W, E, Q
at a target with much health.

A skill for a target wants one: pressed without, the game waits for the player to choose. So nothing
is sent at a target that is about to die, and `agl_agent.policy.defence` presses Esc if it happened.

A skill for a direction or a place goes where the player clicks next, so it goes out as one input
with a click (`agl_agent.policy.aim`). Like every skill that hurts far around its target it may hit
a player who stands there, so it is used only where no player can be attacked (Issue #231).

Not used at all: skills that do not hurt or hurt around the character itself, and those that do not
reach as far as the character stands from its target. Without a loadout nothing is known about the
keys, and only the basic attack is left.
"""

from dataclasses import dataclass
from typing import Final

from agl_agent.gear.loadout import WORN, Loadout
from agl_agent.gear.skills import Aim, GearSkill, Use
from agl_agent.state.combat import Skill, SkillBarLook, SkillState
from agl_contracts import ClientPoint, FightKey

MEASURED: Final = {"SKILLSHOT_FIREBALL": 390}
"""What a skill took off at once in fights, where that is not what its description promises. 558 are
promised for Raging Flare; 387 came off, and about 70 more in the next 1.5 s (docs/trials/
2026-12-29-skills.md). With `RotationParams.strength` as it was then."""
STRONG_S: Final = 10.0
"""A skill that cools for this long is kept for a target that is worth it."""
WIDE_M: Final = 4.0
"""A skill for a target that hurts farther around it than this is used only where no player can be
attacked. Pyroblast, 4 m, goes out everywhere since #224."""
REACH_M: Final = 12.0
"""The character shoots from up to 13 m. What is sent in a direction has to come about as far."""
FLIES_S: Final = 1.1
"""From the end of a cast until it shows on the target: 2.3 s for Pyroblast, 1.2 s of it cast."""
BAR_S: Final = 1.0
"""The cast bar and the flash are gone this long after the end of a cast."""


@dataclass(frozen=True, slots=True)
class RotationParams:
    loadout: Loadout | None = WORN
    """What is on the keys; None when that is not known."""
    strength: float = 2.7205
    """How much more the weapon does than the base values, and how much more energy it takes: read
    off the descriptions of Q, W and E on 2026-12-29 (docs/modules/gear-skills.md)."""
    least_health: int = 340
    """What is left of a target worth a strong skill: two Firebolts take as long as Pyroblast and
    bring one with less down."""
    first_health: int = 1000
    """At a target with this much left the strong skill that works soonest goes first."""
    again_s: float = 3.0
    """Not the same strong skill again this soon, whatever its icon seems to show; nor one that
    needs a click when it was refused: something moves where it was to be clicked."""
    lands_s: float = 2.6
    """An attack that has not shown on the target after this long is not counted on any more: Q
    shows about 1 s after the key, E about 2.3 s (docs/game/combat.md)."""

    def __post_init__(self) -> None:
        numbers = (
            self.strength,
            self.least_health,
            self.first_health,
            self.again_s,
            self.lands_s,
        )
        if any(number <= 0 for number in numbers):
            raise ValueError("strength, health and times must be positive")


@dataclass(frozen=True, slots=True)
class Choice:
    key: FightKey | None
    """None: wait for what is on its way."""
    why: str
    at: ClientPoint | None = None
    """Where to click for a skill that needs a place."""


@dataclass(frozen=True, slots=True)
class Attack:
    """A skill on a key, as the rules see it."""

    key: FightKey
    icon: Skill
    aim: Aim
    damage: int
    """What it takes off at once, or in all if it only burns."""
    energy: int
    strong: bool
    wide: bool
    """It may hurt a player who stands near the target."""
    cast_s: float
    """Casting and channelling to the end."""
    works_s: float
    """From the key until it hurts, its flight aside."""

    @property
    def placed(self) -> bool:
        """Whether it needs a click."""
        return self.aim is not Aim.TARGET


@dataclass(slots=True)
class _Shot:
    attack: Attack
    at_ns: int


SKILL_KEYS: Final = {
    FightKey.SKILL_Q: Skill.Q,
    FightKey.SKILL_W: Skill.W,
    FightKey.SKILL_E: Skill.E,
}


def attack_of(skill: GearSkill, strength: float) -> Attack | str:
    """How a skill is used to hurt a target, or why it is not."""
    if Use.DAMAGE not in skill.uses and Use.AREA_DAMAGE not in skill.uses:
        return "does not hurt"
    if not skill.in_combat or skill.energy is None or skill.cooldown_s is None:
        return "not for a fight"
    aim = next((a for a in skill.aims if a is not Aim.SELF), None)
    if aim is None:
        return "works around the character"
    if aim is not Aim.TARGET and (skill.range_m or 0) < REACH_M:
        return f"reaches only {skill.range_m:g} m"
    hits = [
        a
        for a in skill.amounts
        if a.what == "damage"
        and a.against != "players"
        and a.when is None
        and a.channelled_s in (None, skill.channel_s)
    ]
    at_once = [a for a in hits if a.every_s == 0]
    base = sum(a.total for a in at_once or hits)
    damage = MEASURED.get(skill.id, round(base * strength))
    if damage <= 0 or skill.key is None:
        return "does not hurt"
    cast_s = (skill.cast_s or 0) + (skill.channel_s or 0)
    return Attack(
        key=skill.key,
        icon=SKILL_KEYS[skill.key],
        aim=aim,
        damage=damage,
        energy=round(skill.energy * strength),
        strong=skill.cooldown_s >= STRONG_S,
        wide=(skill.radius_m or 0) > WIDE_M,
        cast_s=cast_s,
        works_s=cast_s + max((a.first_s for a in at_once), default=0),
    )


class Rotation:
    """Remembers what is on its way to the present target. Not thread safe."""

    def __init__(self, params: RotationParams | None = None) -> None:
        self.params = params or RotationParams()
        found: list[Attack] = []
        left_out: list[str] = []
        loadout = self.params.loadout
        for key in SKILL_KEYS:
            skill = None if loadout is None else loadout.on(key)
            if skill is None:
                left_out.append(f"{key.upper()} is not known")
                continue
            attack = attack_of(skill, self.params.strength)
            if isinstance(attack, Attack):
                found.append(attack)
            else:
                left_out.append(f"{key.upper()} ({skill.id}) {attack}")
        found.sort(key=lambda attack: -attack.damage)
        self._attacks = {attack.key: attack for attack in found}
        self._strong = [attack for attack in found if attack.strong]
        self._quick = [attack for attack in found if not attack.strong]
        self.no_skills: str | None = None
        """Why only the basic attack is used; None when there are skills to use."""
        if loadout is None:
            self.no_skills = "which skills are on the keys is not known"
        elif not found:
            self.no_skills = "no skill to attack with: " + ", ".join(left_out)
        self._flying: list[_Shot] = []
        self._rests: dict[FightKey, int] = {}
        """Until when a key is left alone."""

    @property
    def placed(self) -> tuple[Skill, ...]:
        """The icons of the skills that need to know where the target stands."""
        return tuple(a.icon for a in self._attacks.values() if a.placed)

    def may_hit_others(self, key: FightKey) -> bool:
        """Whether the skill is only for places where no player can be attacked."""
        attack = self._attacks.get(key)
        return attack is not None and (attack.placed or attack.wide)

    def cast_s(self, key: FightKey) -> float:
        """How long a cast of the agent's own may be seen after the key."""
        attack = self._attacks.get(key)
        return 0.0 if attack is None else attack.cast_s + BAR_S

    def choose(
        self,
        bar: SkillBarLook | None,
        energy: int | None,
        health: int | None,
        now: int,
        aim: ClientPoint | None = None,
        *,
        place: ClientPoint | None = None,
        no_players: bool = False,
    ) -> Choice | None:
        """None when no skill can be used, or when that is not known: the caller goes on without.
        `aim`: where to click to send a skill towards the target, `place`: and to drop one on it,
        if that is known. Both are given only where no player can be attacked (`no_players`)."""
        if bar is None or energy is None or health is None or self.no_skills is not None:
            return None
        params = self.params
        self._flying = [s for s in self._flying if now - s.at_ns < self._lands_ns(s.attack)]
        coming = sum(shot.attack.damage for shot in self._flying)
        left = health - coming
        if left <= 0:
            return Choice(None, f"{coming} damage on its way to a target with {health}")

        def clicked(attack: Attack) -> ClientPoint | None:
            return place if attack.aim is Aim.GROUND else aim

        def usable(attack: Attack) -> bool:
            return (
                bar.of(attack.icon).state is SkillState.READY
                and now >= self._rests.get(attack.key, now)
                and energy >= attack.energy
                and (clicked(attack) is not None if attack.placed else True)
                and (no_players or attack.placed or not attack.wide)
            )

        ready = [a for a in self._strong if left >= params.least_health and usable(a)]
        if left >= params.first_health:
            ready.sort(key=lambda attack: attack.works_s)
        ready += [a for a in self._quick if usable(a)]
        if not ready:
            return None
        attack = ready[0]
        why = f"{attack.key.upper()} is ready, energy {energy}, {left} health to go"
        if not attack.strong and self._strong:
            why += f"; {_shown(bar, self._strong[0])}"
        at = clicked(attack) if attack.placed else None
        if at is not None:
            why += f"; towards ({at.x}, {at.y})"
        return Choice(attack.key, why, at)

    def _lands_ns(self, attack: Attack) -> float:
        return max(self.params.lands_s, attack.works_s + FLIES_S) * 1e9

    def used(self, key: FightKey, now: int) -> None:
        """The key was decided on at `now`."""
        attack = self._attacks.get(key)
        if attack is None:
            return
        self._flying.append(_Shot(attack, now))
        if attack.strong:
            self._rest(attack, now)

    def _rest(self, attack: Attack, now: int) -> None:
        self._rests[attack.key] = now + round(self.params.again_s * 1e9)

    def not_sent(self) -> None:
        """The last key was refused. One that needs a click is left alone for a while all the
        same."""
        if not self._flying:
            return
        shot = self._flying.pop()
        if shot.attack.placed:
            self._rest(shot.attack, shot.at_ns)
        else:
            self._rests.pop(shot.attack.key, None)

    def landed(self, lost: int) -> None:
        """The target lost this much. Burning and basic attacks take little, so only a loss of
        about a shot's size takes the oldest one out of the air."""
        if self._flying and lost >= self._flying[0].attack.damage / 2:
            del self._flying[0]

    def new_target(self) -> None:
        """What is on its way goes to another creature. The keys go on resting."""
        self._flying.clear()


def _shown(bar: SkillBarLook, attack: Attack) -> str:
    look = bar.of(attack.icon)
    left = "" if look.left_s is None else f" for {look.left_s} s"
    return f"{attack.key.upper()} {look.state}{left}"
