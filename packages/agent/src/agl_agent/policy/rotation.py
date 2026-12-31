"""Which skill to use next in a fight (Issue #224): the first one of a list that can be used and is
worth it, judged afresh on every look, so a key that did nothing or a cast that broke off puts
nothing out of step.

    W (Raging Flare)  as below, but first at a target with much health
    E (Pyroblast)  ready, energy for it, and the target would outlive two Firebolts
    W              ready, energy for it, the target would outlive two Firebolts, and it is known
                   which way it stands
    Q (Firebolt)   ready, energy for it, and what is already on its way does not kill the target
    nothing        the character strikes by itself after any attack, or the space bar makes it

Q and E want a target: pressed without one, the game waits for the player to choose. So nothing
is sent at a target that is about to die, and `agl_agent.policy.defence` presses Esc if it happened.

W flies where the player clicks next, so it goes out as one input with a click on the ground towards
the target (`agl_agent.policy.aim`). It hurts everybody near where it bursts, so
whoever asks gives a direction only where no player can be attacked (Issue #231).

The numbers are those of the user's fire staff on 2026-12-29 (docs/game/combat.md). With another
weapon they are wrong, but what a key does is still told by the icons and the bars.
"""

from dataclasses import dataclass
from typing import Final

from agl_agent.state.combat import Skill, SkillBarLook, SkillState
from agl_contracts import ClientPoint, FightKey


@dataclass(frozen=True, slots=True)
class RotationParams:
    q_damage: int = 169
    q_energy: int = 8
    e_damage: int = 925
    """Channelled to the end, 1.2 s."""
    e_energy: int = 41
    e_least_health: int = 340
    """Two Firebolts take as long as E and bring a target below this down."""
    w_damage: int = 390
    """558 are promised; 387 came off at once, and about 70 more in the next 1.5 s."""
    w_energy: int = 44
    w_least_health: int = 340
    w_first_health: int = 1000
    """Before E at a target with this much left: it works at once, and E still comes."""
    w_again_s: float = 3.0
    """Not W again this soon, sent or refused: something moves where it was to be clicked."""
    lands_s: float = 2.6
    """An attack that has not shown on the target after this long is not counted on any more: Q
    shows about 1 s after the key, E about 2.3 s (docs/game/combat.md)."""
    e_again_s: float = 3.0
    """Not E again this soon after E, whatever its icon seems to show."""

    def __post_init__(self) -> None:
        numbers = (
            self.q_damage,
            self.q_energy,
            self.e_damage,
            self.e_energy,
            self.e_least_health,
            self.w_damage,
            self.w_energy,
            self.w_least_health,
            self.w_first_health,
            self.w_again_s,
            self.lands_s,
            self.e_again_s,
        )
        if any(number <= 0 for number in numbers):
            raise ValueError("damage, energy and times must be positive")


@dataclass(frozen=True, slots=True)
class Choice:
    key: FightKey | None
    """None: wait for what is on its way."""
    why: str
    at: ClientPoint | None = None
    """Where to click for a skill that needs a place."""


@dataclass(slots=True)
class _Shot:
    key: FightKey
    at_ns: int
    damage: int


SKILL_KEYS: Final = {
    FightKey.SKILL_Q: Skill.Q,
    FightKey.SKILL_W: Skill.W,
    FightKey.SKILL_E: Skill.E,
}


class Rotation:
    """Remembers what is on its way to the present target. Not thread safe."""

    def __init__(self, params: RotationParams | None = None) -> None:
        self.params = params or RotationParams()
        self._flying: list[_Shot] = []
        self._e_ns: int | None = None
        self._w_ns: int | None = None

    def choose(
        self,
        bar: SkillBarLook | None,
        energy: int | None,
        health: int | None,
        now: int,
        aim: ClientPoint | None = None,
    ) -> Choice | None:
        """None when no skill can be used, or when that is not known: the caller goes on without.
        `aim`: where to click to send a skill towards the target, if that is known."""
        if bar is None or energy is None or health is None:
            return None
        params = self.params
        self._flying = [s for s in self._flying if now - s.at_ns < params.lands_s * 1e9]
        coming = sum(shot.damage for shot in self._flying)
        left = health - coming
        if left <= 0:
            return Choice(None, f"{coming} damage on its way to a target with {health}")
        w_rested = self._w_ns is None or now - self._w_ns >= params.w_again_s * 1e9
        flare = None
        if (
            aim is not None
            and bar.of(Skill.W).state is SkillState.READY
            and w_rested
            and energy >= params.w_energy
            and left >= params.w_least_health
        ):
            why = f"W is ready, energy {energy}, {left} health to go; towards ({aim.x}, {aim.y})"
            flare = Choice(FightKey.SKILL_W, why, aim)
        if flare is not None and left >= params.w_first_health:
            return flare
        e_rested = self._e_ns is None or now - self._e_ns >= params.e_again_s * 1e9
        if (
            bar.of(Skill.E).state is SkillState.READY
            and e_rested
            and energy >= params.e_energy
            and left >= params.e_least_health
        ):
            return Choice(FightKey.SKILL_E, f"E is ready, energy {energy}, {left} health to go")
        if flare is not None:
            return flare
        if bar.of(Skill.Q).state is SkillState.READY and energy >= params.q_energy:
            return Choice(
                FightKey.SKILL_Q,
                f"Q is ready, energy {energy}, {left} health to go; E {_shown(bar)}",
            )
        return None

    def used(self, key: FightKey, now: int) -> None:
        """The key was decided on at `now`."""
        if key is FightKey.SKILL_E:
            self._e_ns = now
            self._flying.append(_Shot(key, now, self.params.e_damage))
        elif key is FightKey.SKILL_W:
            self._w_ns = now
            self._flying.append(_Shot(key, now, self.params.w_damage))
        elif key is FightKey.SKILL_Q:
            self._flying.append(_Shot(key, now, self.params.q_damage))

    def not_sent(self) -> None:
        """The last key was refused. W is left alone for a while all the same."""
        if self._flying and self._flying.pop().key is FightKey.SKILL_E:
            self._e_ns = None

    def landed(self, lost: int) -> None:
        """The target lost this much. Burning and basic attacks take little, so only a loss of
        about a shot's size takes the oldest one out of the air."""
        if self._flying and lost >= self._flying[0].damage / 2:
            del self._flying[0]

    def new_target(self) -> None:
        """What is on its way goes to another creature. E's cooldown stays."""
        self._flying.clear()


def _shown(bar: SkillBarLook) -> str:
    look = bar.of(Skill.E)
    return f"{look.state}" + ("" if look.left_s is None else f" for {look.left_s} s")
