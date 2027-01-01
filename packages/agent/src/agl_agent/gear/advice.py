"""Which skill to choose for each key, by the kind of fight that is expected, and why (Issue #255).

Advice only: nothing here presses a key or changes a skill. `_TABLE` holds the whole of it: for
each kind of fight and each key the skills in the order they are wanted, each with its reason. The
first one that is unlocked and that the fight rules know how to use is advised, so a skill unlocked
later, or one the rules learn, moves up by itself. The reasons are in Chinese because they are shown
to the user.

Damage is compared within `skills.toml` only: in the game it grows with the item, by the same factor
for every skill of that item (docs/modules/gear-skills.md). docs/modules/gear-advice.md says how the
kinds of fight were told apart in the fight log and how often each came up.
"""

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from agl_agent.gear.skills import GearSkill, SkillBook, skill_book
from agl_agent.policy.known import rules_use
from agl_contracts import FightAct, FightDecision, FightKey

KEYS: Final = (
    FightKey.SKILL_Q,
    FightKey.SKILL_W,
    FightKey.SKILL_E,
    FightKey.SKILL_R,
    FightKey.SKILL_D,
    FightKey.SKILL_F,
)
"""The keys with a choice of skills."""


class Scene(StrEnum):
    """The kind of fight that is expected."""

    STRONG_ONE = "strong_one"
    """An enemy with much health, which takes long and hits hard."""
    CASTERS = "casters"
    """Humanoids that strike a whole area, which has to be left in time."""
    WEAK_GROUP = "weak_group"
    """Several weak enemies without such skills."""
    WEAK_ONE = "weak_one"
    """A single one of them. Most fights in the log are this."""
    GATHERING = "gathering"
    """No fight is wanted: when attacked, get away."""


STRONG_HP: Final = 900
"""An enemy with at least this much health is a strong one. Of those met so far the weak ones have
up to 856 (摩亚鸟), the strong ones 959 and more."""

AREA_CASTERS: Final = frozenset(
    {
        "割喉者",
        "残酷的割喉者",
        "瘦削的采集者",
        "纵火者",
        "狡猾的纵火者",
        "强壮的保镖",
        "偷猎者",
        "灵巧的偷猎者",
    }
)
"""Seen striking an area (docs/game/combat.md, #241)."""
NO_AREA: Final = frozenset({"摩亚鸟", "黑斑羚", "美洲狮", "土拨鼠", "瘦削的拾荒者"})
"""Never seen doing so."""


@dataclass(frozen=True, slots=True)
class Enemy:
    """What the target frame says about one enemy."""

    name: str | None
    max_hp: int

    @property
    def strong(self) -> bool:
        return self.max_hp >= STRONG_HP


@dataclass(frozen=True, slots=True)
class Pick:
    """The skill advised for one key."""

    skill_id: str | None
    """None when nothing that suits the fight is unlocked."""
    reason: str
    better_if_unlocked: tuple[str, ...] = ()
    """Skills that would be wanted more but are locked, the best first."""
    better_if_used: tuple[str, ...] = ()
    """The same for skills that the fight rules do not know how to use."""


_BOLT: Final = "没有冷却，可以一直放，对一个敌人的持续伤害最高"
_BARRIER_HIT: Final = "马上生效，一次能挡下一记重击的大部分，冷却只有 25 秒"
_DODGE: Final = (
    "一下跳开 5 米，0.8 秒内不受伤害，正好离开技能范围，冷却 20 秒，负重到 150% 就跳不了"
)
_PYROBLAST: Final = "这把法杖的 E 只有这一个，引导满时是单次伤害最高的技能"

_E: Final = (("PYROBLAST_SKILLSHOT", _PYROBLAST),)

_TABLE: Final[Mapping[Scene, Mapping[FightKey, tuple[tuple[str, str], ...]]]] = {
    Scene.STRONG_ONE: {
        FightKey.SKILL_Q: (
            ("FIRESTAFFBOLT2", _BOLT),
            ("SEARING_FLAME", "伤害和火焰箭差不多，但要瞄方向，可能打空"),
            ("FIRESTAFFBOLT_AOE", "4 秒才能放一次，对一个敌人的伤害较低"),
        ),
        FightKey.SKILL_W: (
            ("FIRECONE", "这种战斗常在 20 秒上下，冷却 12 秒，能放两次。先用 Q 点燃，伤害更高"),
            ("FIRESTAFFIGNITE2_SPREAD", "冷却 12 秒，直接对目标放，不用瞄方向"),
            ("SKILLSHOT_FIREBALL", "一次的伤害高，但冷却 20 秒"),
            ("FIREWALL", "伤害较低，只在 3 米处有用"),
            ("FIREARTILLERY", "要站着不动 4.5 秒，这段时间不能放 Q，也躲不开攻击"),
        ),
        FightKey.SKILL_E: _E,
        FightKey.SKILL_R: (
            ("LIFESAVIOR", "挨一下之后免疫 3 秒，同时伤害加 20%，适合打得久的敌人"),
            ("FROSTSHIELD", "8 秒内减轻伤害，还让打你的敌人变慢"),
        ),
        FightKey.SKILL_D: (
            ("ENERGY_BARRIER", _BARRIER_HIT),
            ("ICEBLOCK2", "4 秒内不受伤害，但什么也做不了，冷却 90 秒"),
            ("PBAOE_KNOCKBACK", "把敌人推开 9 米，暂时打不到你，但挡不住远处的攻击"),
        ),
        FightKey.SKILL_F: (
            ("DODGE", _DODGE),
            ("SPRINTHOT", "跑得快，还回一点血，但没有免疫"),
            ("WANDERLUST", "要 8 秒才到最快，救不了急"),
        ),
    },
    Scene.CASTERS: {
        FightKey.SKILL_Q: (
            ("SEARING_FLAME", "施放只要 0.3 秒，看到范围时来得及走开，要瞄方向"),
            ("FIRESTAFFBOLT2", "走开再回来以后马上能接着放，不用等冷却"),
            ("FIRESTAFFBOLT_AOE", "走位时敌人会离开火圈，后面的伤害打不满"),
        ),
        FightKey.SKILL_W: (
            ("FIRECONE", "按下就放，不用站着施法，把近身的敌人推开 4 米"),
            ("FIRESTAFFIGNITE2_SPREAD", "按下就放，对自己放能加速 60%，帮助走出范围"),
            ("SKILLSHOT_FIREBALL", "一次的伤害高，但要站着施法 0.4 秒"),
            ("FIREWALL", "按下就放，但敌人要在 3 米处才碰得到"),
            ("FIREARTILLERY", "要站着不动 4.5 秒，正好挨范围技能的打"),
        ),
        FightKey.SKILL_E: _E,
        FightKey.SKILL_R: (
            ("FROSTSHIELD", "重击隔几秒才来一下：8 秒能减轻好几下，还让打你的敌人变慢"),
            ("LIFESAVIOR", "触发它的那一下重击挡不住，只挡之后 3 秒"),
        ),
        FightKey.SKILL_D: (
            ("ENERGY_BARRIER", "来不及走开时按，一次能挡下一记范围技能的大部分，冷却只有 25 秒"),
            ("PBAOE_KNOCKBACK", "把近身的敌人推开 9 米，对远处放技能的没用"),
            ("ICEBLOCK2", "4 秒内不受伤害，但什么也做不了，冷却 90 秒"),
        ),
        FightKey.SKILL_F: (
            ("DODGE", _DODGE),
            ("SPRINTHOT", "加速 80%，能更快走出范围"),
            ("WANDERLUST", "要 8 秒才到最快，来不及走出范围"),
        ),
    },
    Scene.WEAK_GROUP: {
        FightKey.SKILL_Q: (
            ("FIRESTAFFBOLT_AOE", "3 米内的敌人都受伤，两只以上站在火圈里时，总伤害超过火焰箭"),
            ("FIRESTAFFBOLT2", "只打一个，但没有冷却"),
            ("SEARING_FLAME", "只打路上的第一个，还要瞄方向"),
        ),
        FightKey.SKILL_W: (
            ("SKILLSHOT_FIREBALL", "5 米内都受伤，不依赖其他技能时一次的伤害最高，也不会推开敌人"),
            ("FIRESTAFFIGNITE2_SPREAD", "5 米内都受伤，直接对目标放，但伤害较低"),
            ("FIREARTILLERY", "能打一片，但要站着不动 4.5 秒"),
            ("FIRECONE", "能打一片，但会把敌人推出火圈"),
            ("FIREWALL", "敌人要碰到墙才受伤，还会被吓跑"),
        ),
        FightKey.SKILL_E: _E,
        FightKey.SKILL_R: (
            ("LIFESAVIOR", "敌人多，很快就会触发，而且触发的那一下很轻，之后免疫 3 秒，伤害加 20%"),
            ("FROSTSHIELD", "8 秒内减轻每一下，还反弹一部分伤害"),
        ),
        FightKey.SKILL_D: (
            ("ENERGY_BARRIER", "3 秒内几只一起打也挡得住，敌人还留在火圈里"),
            ("PBAOE_KNOCKBACK", "推开所有近身的敌人，但也把它们推出火圈"),
            ("ICEBLOCK2", "4 秒内不受伤害，但什么也做不了，弱怪用不着"),
        ),
        FightKey.SKILL_F: (
            ("SPRINTHOT", "没有要躲的范围技能，回一点血更有用，打不过也能跑"),
            ("DODGE", "能跳开，但弱怪没有要躲的范围技能"),
            ("WANDERLUST", "要 8 秒才到最快，打完了还没用上"),
        ),
    },
    Scene.WEAK_ONE: {
        FightKey.SKILL_Q: (
            ("FIRESTAFFBOLT2", _BOLT),
            ("SEARING_FLAME", "伤害和火焰箭差不多，但要瞄方向，可能打空"),
            ("FIRESTAFFBOLT_AOE", "4 秒才能放一次，只有一个敌人时不划算"),
        ),
        FightKey.SKILL_W: (
            (
                "SKILLSHOT_FIREBALL",
                "几秒就打完，只放得了一次，所以选不依赖其他技能时一次伤害最高的",
            ),
            ("FIRECONE", "先点燃时伤害接近狂怒火光，但敌人会被推远"),
            ("FIRESTAFFIGNITE2_SPREAD", "直接对目标放，但伤害较低"),
            ("FIREWALL", "伤害较低，还会把敌人吓跑"),
            ("FIREARTILLERY", "要站着不动 4.5 秒，不如一直放 Q"),
        ),
        FightKey.SKILL_E: _E,
        FightKey.SKILL_R: (
            ("LIFESAVIOR", "触发的那一下很轻，之后免疫 3 秒，伤害加 20%，打得更快"),
            ("FROSTSHIELD", "减轻伤害，但一只弱怪本来就打不疼"),
        ),
        FightKey.SKILL_D: (
            ("ENERGY_BARRIER", "马上生效，不打断攻击，冷却只有 25 秒"),
            ("PBAOE_KNOCKBACK", "有一点伤害，但会把敌人推远"),
            ("ICEBLOCK2", "什么也做不了 4 秒，弱怪用不着"),
        ),
        FightKey.SKILL_F: (
            ("SPRINTHOT", "没有要躲的范围技能，回一点血更有用"),
            ("DODGE", "能跳开，但弱怪没有要躲的范围技能"),
            ("WANDERLUST", "要 8 秒才到最快，打完了还没用上"),
        ),
    },
    Scene.GATHERING: {
        FightKey.SKILL_Q: (
            ("FIRESTAFFBOLT2", "不得不还手时最省事：选中目标就能放，没有冷却"),
            ("SEARING_FLAME", "还手时要瞄方向"),
            ("FIRESTAFFBOLT_AOE", "还手时要点地面，4 秒才能放一次"),
        ),
        FightKey.SKILL_W: (
            ("FIRESTAFFIGNITE2_SPREAD", "对自己放能加速 60%，帮助离开"),
            ("FIRECONE", "把追来的敌人推开 4 米"),
            ("FIREWALL", "隔在中间，碰到的敌人会被吓跑一下"),
            ("SKILLSHOT_FIREBALL", "只有伤害，帮不上离开"),
            ("FIREARTILLERY", "要站着不动 4.5 秒，走不了"),
        ),
        FightKey.SKILL_E: _E,
        FightKey.SKILL_R: (
            ("FROSTSHIELD", "打你的敌人变慢 40%，更容易走掉"),
            ("LIFESAVIOR", "挨一下之后免疫 3 秒，可以趁机离开，但不拖慢敌人"),
            ("OUTOFCOMBATHEAL", "脱战后几秒就自己回满，基本用不上"),
        ),
        FightKey.SKILL_D: (
            ("PBAOE_KNOCKBACK", "把围上来的敌人都推开 9 米，趁机离开"),
            ("ENERGY_BARRIER", "离开时挡住 3 秒内的伤害"),
            ("ICEBLOCK2", "不受伤害但走不了，敌人还在旁边"),
        ),
        FightKey.SKILL_F: (
            ("SPRINTHOT", "马上加速 80%，持续 5 秒，说明里没有负重限制"),
            ("WANDERLUST", "越跑越快，适合走远路，但要 8 秒才到最快"),
            ("DODGE", "只跳 5 米，而且负重到 150% 就跳不了"),
        ),
    },
}


def advise(
    scene: Scene,
    unlocked: Collection[str],
    book: SkillBook | None = None,
    *,
    used: Callable[[GearSkill], bool] = rules_use,
) -> dict[FightKey, Pick]:
    """The skill for every key of `KEYS`. `unlocked` are the ids of the skills that can be chosen
    now; those that `book` does not describe are left out of account. `used` says whether whoever
    fights can use a skill: one that nobody presses is no help, however good it is."""
    skills = (book or skill_book()).skills
    usable = {skill.id for skill in skills}.intersection(unlocked)
    unused = {skill.id for skill in skills if skill.key in KEYS and not used(skill)}
    return {key: _pick(_TABLE[scene][key], usable, unused) for key in KEYS}


def _pick(
    wanted: tuple[tuple[str, str], ...], usable: Collection[str], unused: Collection[str]
) -> Pick:
    locked: list[str] = []
    passed: list[str] = []
    for skill_id, reason in wanted:
        if skill_id not in usable:
            locked.append(skill_id)
        elif skill_id in unused:
            passed.append(skill_id)
        else:
            return Pick(skill_id, reason, tuple(locked), tuple(passed))
    why = "这个键没有适合这种场景、已经解锁、战斗规则又会用的技能"
    return Pick(None, why, tuple(locked), tuple(passed))


def scene_of(enemies: Collection[Enemy]) -> Scene | None:
    """The kind of fight against these enemies, the most dangerous one deciding. None when there are
    none or when it cannot be told whether a weak one strikes areas."""
    if any(enemy.strong for enemy in enemies):
        return Scene.STRONG_ONE
    if any(enemy.name in AREA_CASTERS for enemy in enemies):
        return Scene.CASTERS
    if not enemies or any(enemy.name not in NO_AREA for enemy in enemies):
        return None
    return Scene.WEAK_ONE if len(enemies) == 1 else Scene.WEAK_GROUP


def enemies_in(records: Iterable[FightDecision | FightAct]) -> tuple[Enemy, ...]:
    """The enemies that were the target in one fight, in the order they came up, from the fight's
    records in the order of time.

    The log shows only the target, never how many fight at once. The next enemy is told by another
    maximum, or by health that jumps up by a third of it. A maximum read only once is a misreading.
    """
    looks: list[tuple[str | None, int, int]] = []
    for record in records:
        target = record.reading.target
        if target is None or target.hp.current is None or not target.hp.maximum:
            continue
        name = record.target_name if isinstance(record, FightDecision) else None
        looks.append((name, target.hp.maximum, target.hp.current))
    maxima = [maximum for _, maximum, _ in looks]
    names = {maximum: name for name, maximum, _ in looks if name is not None}
    found: list[Enemy] = []
    last = 0
    for _, maximum, current in looks:
        if maxima.count(maximum) < 2:
            continue
        another = not found or found[-1].max_hp != maximum
        if another or current - last > maximum / 3:
            found.append(Enemy(names.get(maximum), maximum))
        last = current
    return tuple(found)
