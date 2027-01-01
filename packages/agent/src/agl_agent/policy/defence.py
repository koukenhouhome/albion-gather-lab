"""Fighting in the middle of a gathering run, and going back to gathering (Issues #140 and #214).

    gather --target frame or glow--> hold --in a fight--> fight --fight_over--> settle --> gather
    hold --`hold_s` without a fight (selected_only)--> hand_back
    fight --a stop condition, blocked, keys refused, too many fights--> hand_back
    settle --the picture does not come to rest (not_settled)--> hand_back
    any of them --knocked down--> down --up again--> settle
    gather --a creature in the way or beside the next node is clicked--> hold

`FightMachine` (#139) says when to strike and when to stop. `Defence` adds what a run needs around
it, as plain logic over looks:

- **Gathering stands still** from the first look with a target frame or a glow until the picture has
  settled after the fight. A click is one short action, so none is left waiting then.
- **What stops a key press**: anything the skill bar reports, a chat line that is not known to be
  closed, a picture the tree does not know. While one lasts nothing
  is pressed, and after `blocked_s` the agent hands back instead of standing there being hit.
- **The creature in the frame is struck**, also when another one strikes the player: which it is
  cannot be told. A groundhog in the frame dies at once and makes room (user, 2026-12-27).
- **Knocked down** (`agl_agent.state.knocked`): nothing is pressed or clicked until the character
  has got up by itself; then gathering goes on. The workbench counts it for the authorisation. No
  health without the words that it gets up again may be a death: hand back.
- **What came of each attack** goes into the decision log, and with each fight whether the agent had
  clicked shortly before: a click meant for a node may hit a creature. That it is struck back at all
  the same is the user's decision (2026-12-25).
- **Right before a key goes out** the newest picture is judged once more (`Defence.still`): the
  decision's record is written first, and a busy disk may take seconds.
- **Striking first** (#214, user, 2026-12-27): at a creature in the way, which is where the pointer
  shows a sword before a click on ground or a node, and at one within `near_px` of the node to
  gather next: something that moves there (`agl_agent.movers`) is pointed at, and clicked only when
  the pointer shows a sword. Never without the user's word that no player can be attacked on the
  map, for the pointer cannot tell one from a creature; never below `start_health`
  (`Defence.may_start`). The click begins the basic attack, so no key follows it at once.
- **Out of a skill's way** (#241, user, 2027-01-01): where the area of a humanoid's skill shows on
  the ground (`agl_agent.telegraph`) and the character stands in it, it walks straight out and then
  strikes on; no key goes out meanwhile, it would stop the walk. When there is no time left to get
  out it stands and fights. The basic attack shows nothing and cannot be avoided.
- **Left alone**: a place where an attack did not begin, for `leave_s`; the surroundings of a fall,
  for the rest of the run. Who beat the character is only known once it is the target, so it is the
  place that is remembered, not the name.
- **Going back**: at rest, the node that was being gathered comes first if a live one is seen where
  it should be, else the nearest. Clicks go to nodes detected now, never to a remembered place.
  Health is not waited for (user, 2026-12-25).

`DefendingAgent` runs it with the gathering rules. It reads the bars and the skill icons itself, on
the frames it decides on; the workbench's guard reads its own (ADR 0012, decision 3).

Whether any of this may run is not decided here: `agl_workbench.self_defence`.
"""

from __future__ import annotations

import datetime
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

from agl_agent.click_area import clickable
from agl_agent.motion import Shift, WorldPoint
from agl_agent.movers import Movers, MoverWatch, Unknown
from agl_agent.nodes import NodeDetector, RawDetection
from agl_agent.policy.aim import aim_at, drop_on, target_stands, turned
from agl_agent.policy.armour import (
    ARMOUR_KEYS,
    KEY_TO_CLICK_S,
    WORKS_S,
    Armour,
)
from agl_agent.policy.casts import Casts
from agl_agent.policy.fight import (
    UNKNOWN_TARGET,
    Errand,
    FightMachine,
    FightMode,
    FightNote,
    FightParams,
    FightRule,
    FightSight,
    TargetVerdict,
)
from agl_agent.policy.loop import (
    TICK_S,
    AgentIO,
    Look,
    View,
    Wayfinder,
    gather_step,
    record,
    use_terrain,
)
from agl_agent.policy.machine import (
    Click,
    GatherMachine,
    GatherParams,
    Mode,
    Note,
    Sight,
    Step,
)
from agl_agent.policy.pointer import Under
from agl_agent.policy.rotation import SKILL_KEYS
from agl_agent.state import ENGAGED, GATHERING, OPERABLE
from agl_agent.state.chat import ChatCheck, ChatLine, chat_line
from agl_agent.state.combat import (
    CAST_BAR,
    CombatWatcher,
    Skill,
    SkillBar,
    SkillBarLook,
    SkillState,
    mounted,
)
from agl_agent.state.combat.cast_bar import cast_bars
from agl_agent.state.combat.target_bar import HealthBar, health_bars
from agl_agent.state.knocked import knocked_down
from agl_agent.telegraph import FEET as GROUND_FEET
from agl_agent.telegraph import SQUASH, Telegraph, TelegraphWatcher, way_out
from agl_agent.terrain import MapKeeper
from agl_agent.terrain.relief import CHARACTER_AREA
from agl_agent.watchdog import transition_cause
from agl_contracts import (
    ClientPoint,
    DecisionKind,
    FightKey,
    FrameRef,
    Gauge,
    HudReading,
    NodeObservations,
    Situation,
    StateSnapshot,
    TargetStanding,
    Timestamp,
)
from agl_io.capture import Frame, Pixels

HUNT_PX: Final = 650.0
"""A run that only fights attacks what moves this near the character."""
MAN_PX: Final = 25
"""A man's feet are this much farther below his health bar than `HealthBar.feet` says, which is for
animals too."""
LATE_S: Final = 0.7
"""A walk may take this much longer than reckoned before the agent strikes on regardless."""
MOVED_PX: Final = 15.0
"""The picture has moved this far: the character walks."""
WAY_RAD: Final = math.radians(40)
"""Ways closer together than this lead to the same obstacle."""
NEXT_AREA_NS: Final = 600_000_000
"""An area that hits so much later than the last one is another one."""
AREA_FADES_S: Final = 0.5
"""An area still shows for a moment after it has hit: it is not another one."""
FIGHT_COLUMNS: Final = (260, 1660)
"""Where those in a fight are looked for, in client pixels from the left."""
SLOW_BAR_EVERY_S: Final = 0.9
"""While W looks for the target anyway, which takes as long."""
BAR_EVERY_S: Final = 0.3
FIGHT_TICK_S: Final = 0.1
"""How often the agent looks while gathering stands still."""

SHIELD_AGAIN_S: Final = 0.5
"""After R or D was refused."""


class DefenceRule(StrEnum):
    """The names of the rules added here, which the decision records carry like the others."""

    FIGHT_BEGAN = "fight_began"
    SELECTED_ONLY = "selected_only"
    FIGHT_BLOCKED = "fight_blocked"
    KEYS_REFUSED = "keys_refused"
    TOO_MANY_FIGHTS = "too_many_fights"
    CANCEL_AIM = "cancel_aim"
    DODGE_SKILL = "dodge_skill"
    TOO_LATE_TO_DODGE = "too_late_to_dodge"
    SHIELD = "shield"
    ATTACK_LANDED = "attack_landed"
    ATTACK_UNSEEN = "attack_unseen"
    RESUME_GATHERING = "resume_gathering"
    NOT_SETTLED = "not_settled"
    KNOCKED_DOWN = "knocked_down"
    UP_AGAIN = "up_again"
    STAYED_DOWN = "stayed_down"
    NO_HEALTH = "no_health"
    LOOK_NEAR_NODE = "look_near_node"
    STRIKE_IN_THE_WAY = "strike_in_the_way"
    STRIKE_NEAR_NODE = "strike_near_node"
    LOOK_FOR_PREY = "look_for_prey"
    STRIKE_PREY = "strike_prey"
    ATTACK_NOT_BEGUN = "attack_not_begun"
    CLICK_UNFINISHED_NODE = "click_unfinished_node"
    ON_A_MOUNT = "on_a_mount"
    STRIKE_CHOSEN = "strike_chosen"
    LET_GO = "let_go"


@dataclass(frozen=True, slots=True)
class DefenceParams:
    fight: FightParams = field(default_factory=FightParams)
    hold_s: float = 2.0
    """A target frame without a glow for this long: nobody attacks, so it is not self-defence."""
    own_click_s: float = 2.0
    """A click of the agent's this shortly before a fight goes into its record: it may have hit the
    creature. It is struck back at all the same (user, 2026-12-25)."""
    blocked_s: float = 2.0
    max_fights: int = 10
    """Fights in one run, one more for every further creature in one of them. The next one is still
    fought, and the run ends after it."""
    max_refused_keys: int = 3
    effect_s: float = 3.5
    """An attack shows on the target 0.6 to 1.4 s after the key (docs/game/combat.md), later when
    the character has to walk up to it."""
    aim_s: float = 0.3
    """The game has waited this long for a target for a skill: Esc ends that."""
    aim_after_s: float = 10.0
    """Only this soon after a skill of the agent's own: nobody else's aiming is touched."""
    aim_tries: int = 2
    settle_looks: int = 3
    """This many new frames in a row without movement: the picture is at rest."""
    settle_px: float = 2.0
    settle_timeout_s: float = 10.0
    down_max_s: float = 120.0
    """The one seen took 20 s, the user says about 60 (docs/game/combat.md)."""
    up_s: float = 2.0
    """Without the words and without the cast bar of getting up for this long: it stands."""
    upright_s: float = 0.5
    """Without the words and the cast bar for this long, an attacker is struck back at: the one may
    be gone a moment before the other is seen."""
    no_health_s: float = 2.0
    start_health: float = 0.7
    """No attack is begun below this share of the player's health (user, 2026-12-27)."""
    recover_health: float = 0.0
    """After a fight it stands still until it has this share again; 0: it goes on at once."""
    recover_s: float = 60.0
    """It waits no longer than that."""
    start_s: float = 8.0
    """After a click on a creature: this long for the fight to begin. It may have to walk up."""
    near_px: float = 350.0
    """How far from the next node a creature counts as beside it: archers and arsonists struck from
    310 to 370 px away. In four recordings something moved this near the node at 7 of 25 stands."""
    hunt_px: float = 0.0
    """With no node in view, a creature this near the character is attacked as well. 0: never, as
    in every run so far; only a trial of the skills turns it on (Issue #224)."""
    near_confidence: float = 0.3
    """Low, because a wrong guess costs one move of the mouse: the pointer decides."""
    watch_s: float = 1.5
    """How long to stand before a node is clicked when it is not known yet what moves, which takes
    three frames after a walk, or how healthy the player is, which takes two."""
    vain_attacks: int = 3
    """After so many clicks on creatures in a row that began no fight, none is attacked any more
    until a fight begins: what moves on each time would keep the agent from gathering."""
    tries: int = 3
    """Attacks refused in a row, e.g. because the creature walked on, before gathering goes on."""
    leave_s: float = 120.0
    leave_px: float = 120.0
    look_again_s: float = 30.0
    """What was no enemy is not pointed at again for this long."""
    fall_px: float = 600.0
    dodge: bool = True
    dodge_margin_px: float = 15.0
    """How far beyond the edge of a skill's area the character walks (ground pixels)."""
    dodge_click_px: float = 170.0
    """The click goes at least this far: nearer the character and its fire cover the ground, and the
    input layer refuses a click where the picture changes."""
    walk_px_s: float = 250.0
    """How fast it walks on foot."""
    dodge_start_s: float = 0.3
    """From the click until it walks, the way to the server included."""
    dodge_stuck_s: float = 0.7
    """This long after the click without having moved: something is in the way there."""
    dodge_tries: int = 3
    """Places tried for one area when clicks are refused."""
    armour: bool = False
    """Use R, D and F (`agl_agent.policy.armour`). Off until they have been tried in the game."""
    low_health: float = 0.5
    """Below this share of the player's health a blow is answered with R or D."""
    hurt_s: float = 1.0
    """That long after the blow."""
    shield_s: float = 3.0
    """One of R and D at a time: both last this long."""

    def __post_init__(self) -> None:
        times = (
            self.hold_s,
            self.own_click_s,
            self.blocked_s,
            self.effect_s,
            self.aim_s,
            self.aim_after_s,
            self.settle_px,
            self.settle_timeout_s,
            self.down_max_s,
            self.up_s,
            self.upright_s,
            self.no_health_s,
            self.start_s,
            self.near_px,
            self.watch_s,
            self.leave_s,
            self.leave_px,
            self.look_again_s,
            self.fall_px,
            self.dodge_margin_px,
            self.dodge_click_px,
            self.walk_px_s,
            self.dodge_start_s,
            self.dodge_stuck_s,
            self.hurt_s,
            self.shield_s,
        )
        if any(value <= 0 for value in times):
            raise ValueError("times and distances must be positive")
        counts = (
            self.max_fights,
            self.max_refused_keys,
            self.aim_tries,
            self.settle_looks,
            self.vain_attacks,
            self.tries,
            self.dodge_tries,
        )
        if min(counts) < 1:
            raise ValueError("counts must be at least 1")
        if self.hunt_px < 0:
            raise ValueError("the hunting distance must not be negative")
        if not (
            0 < self.start_health < 1 and 0 < self.low_health < 1 and 0 < self.near_confidence <= 1
        ):
            raise ValueError("shares must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class Press:
    """Press a key."""

    key: FightKey
    decision: str
    reason: str
    expect: str
    at: ClientPoint | None = None
    """Click here right after it: the skill goes that way."""


@dataclass(frozen=True, slots=True)
class Dodge:
    """Walk there, out of a skill's area."""

    at: ClientPoint
    decision: str
    reason: str
    expect: str
    takes_s: float
    far_px: float = 0.0
    """How far it is, in ground pixels."""
    key: FightKey | None = None
    """Pressed right before the click: the character runs."""


@dataclass(frozen=True, slots=True)
class Turn:
    """What one look leads to. While `holds`, gathering does nothing."""

    holds: bool = False
    decisions: tuple[Note | Press | Dodge, ...] = ()
    """At most one key press or walk, always last."""
    finish: bool = False
    resumes: bool = False
    """Gathering starts again, on this very look."""
    knocked_down: bool = False
    """The character was knocked down just now."""


@dataclass(frozen=True, slots=True)
class DefenceSight:
    """What one new frame shows. The defaults are what an unanswered question must read as."""

    snapshot: StateSnapshot
    reading: HudReading
    target: TargetVerdict = UNKNOWN_TARGET
    map_allowed: bool = False
    no_players: bool = False
    """The user said that no player can be attacked on this map."""
    down: bool = False
    """The picture says that the character lies on the ground and will get up by itself."""
    busy: str | None = None
    """What the skill bar says is in the way of a key press."""
    skills: SkillBarLook | None = None
    creature: ClientPoint | None = None
    """Where the target stands in the picture, looked for only while W could be used."""
    danger: tuple[Telegraph, ...] = ()
    """The areas that a skill is about to hit; the first one tells most."""
    chat: ChatLine = ChatLine.UNKNOWN
    shift: Shift | None = None
    errand: Errand | None = None
    clicked_ns: int | None = None
    """When the agent last clicked, on the same clock as the reading."""


class DefenceMode(StrEnum):
    GATHER = "gather"
    """Gathering's business."""
    HOLD = "hold"
    FIGHT = "fight"
    DOWN = "down"
    SETTLE = "settle"
    FINISHED = "finished"


@dataclass(frozen=True, slots=True)
class _LeftAlone:
    """No attack is begun around this place until then; None: for the rest of the run."""

    place: WorldPoint
    radius: float
    until_ns: int | None


@dataclass(slots=True)
class _Blow:
    """An attack that went out and has not shown yet."""

    key: FightKey
    at_ns: int
    target: Gauge | None
    energy: int | None


class Defence:
    """One step per new frame. Not thread safe: one loop owns it."""

    def __init__(self, params: DefenceParams | None = None) -> None:
        self.params = params or DefenceParams()
        self.fight = FightMachine(self.params.fight)
        rotation = self.params.fight.rotation
        self._armour = Armour(rotation.loadout, rotation.strength)
        self.fights = 0
        """Fights in this run, also those that ended before anything was struck; every further
        creature struck back at within one counts as another. Never goes back."""
        self._struck = False
        """Somebody was struck back at in this fight."""
        self._dodging_ns: int | None = None
        """Until when the character walks out of a skill's area."""
        self._dodges = 0
        """Places tried for the area that shows now."""
        self._dodge_ns = 0
        """When the last click of a dodge went out,"""
        self._dodge_way = 0.0
        """in which direction (radians in the picture),"""
        self._dodge_px = 0.0
        """how far the picture has moved since (ground pixels),"""
        self._dodge_far = 0.0
        """and how far it has to."""
        self._no_way: list[float] = []
        """Directions in which something is in the way here."""
        self._area_over_ns = 0
        """When the last area seen has hit, by its kind."""
        self.dodged = 0
        self._health: int | None = None
        """The player's, as last read,"""
        self._hurt_ns: int | None = None
        """and when it last fell."""
        self._shield_ns: int | None = None
        """When R or D was last decided on."""
        self._mode = DefenceMode.GATHER
        self._since_ns = 0
        """When the present mode began."""
        self._held_ns: int | None = None
        """When a target frame without a fight was first seen. A frame that blinks does not start
        it again: only a fight does, or gathering going on."""
        self._blocked_ns = 0
        """For how long keys were in vain. Only a key that goes out, or another fight, starts it
        again; a look without the glow or without the obstacle does not."""
        self._blocked_look: int | None = None
        """When the last look was, if something was in the way at it."""
        self._blows: list[_Blow] = []
        self._refused = 0
        """Key presses refused in a row, also over several fights: only one sent clears it."""
        self._still = 0
        """New frames at rest in a row; any movement, known or not, starts it again."""
        self._lying_ns = 0
        """The last look that showed the character on the ground or getting up."""
        self._up_ns: int | None = None
        """The first of the looks in a row that show the character standing after a fall."""
        self._no_health_ns: int | None = None
        """The first of the looks in a row that show no health at all."""
        self._attacked_ns: int | None = None
        """When the agent clicked on a creature, until the fight begins."""
        self._attacked_at: WorldPoint | None = None
        self._recovered_ns = 0
        """When it last waited for its health after a fight."""
        self._chosen: FightKey | None = None
        """What was pressed last about a creature the agent chose but does not fight (hunting)."""
        self._vain = 0
        """Clicks on creatures in a row that began no fight."""
        self._left_alone: list[_LeftAlone] = []
        self._skill_ns: int | None = None
        """When the last skill key went out."""
        self._aim_ns: int | None = None
        """The first of the looks in a row that show the game waiting for a target."""
        self._cancels = 0
        """How often Esc was pressed since the last skill key."""
        self.unfinished: WorldPoint | None = None
        """The node gathering was after when it was interrupted."""

    @property
    def mode(self) -> DefenceMode:
        return self._mode

    def key_sent(self, press: Press, sight: DefenceSight) -> None:
        """The last key press went out."""
        self._refused = 0
        reading = sight.reading
        if press.key is FightKey.CANCEL or self._mode is DefenceMode.HOLD:
            return
        self._clear_blocked()
        if press.key in ARMOUR_KEYS:
            return  # no attack: nothing is to show on the target
        self.fight.attacked()
        if press.key in SKILL_KEYS:
            self._skill_ns, self._cancels = reading.ts.monotonic_ns, 0
        target = None if reading.target is None else reading.target.hp
        energy = None if reading.mp is None else reading.mp.current
        self._blows.append(_Blow(press.key, reading.ts.monotonic_ns, target, energy))

    def key_refused(self, press: Press | None = None) -> None:
        """The input layer refused the last key press."""
        if press is not None and press.key is FightKey.CANCEL:
            return  # tried again, or the picture does not come to rest and that hands back
        if self._mode is DefenceMode.HOLD:
            return  # the creature is let go of next
        if press is not None and press.key in ARMOUR_KEYS:
            # Once more soon, but first an attack: that one shows whether keys go out at all.
            if self._shield_ns is not None:
                self._shield_ns -= round((self.params.shield_s - SHIELD_AGAIN_S) * 1e9)
            return
        # Something moved where a skill was to be clicked: it waits, and there are others (#231).
        self._refused += press is None or press.at is None
        self.fight.not_sent()

    # --- striking first ------------------------------------------------------------------------

    def may_start(self, sight: DefenceSight) -> str | None:
        """Why no attack may be begun on `sight`, or None."""
        why = self._forbids_start(sight)
        if why is not None:
            return why
        hp = sight.reading.hp
        if hp is None or hp.current is None or not hp.maximum:
            return "own health cannot be read"
        if hp.current / hp.maximum < self.params.start_health:
            return f"own health {hp.current}/{hp.maximum} is below {self.params.start_health:.0%}"
        return None

    def lacks_health(self, sight: DefenceSight) -> bool:
        """Only the player's health is missing to say whether an attack may be begun. It takes two
        looks that agree, so the first looks of a run never have it."""
        hp = sight.reading.hp
        unread = hp is None or hp.current is None or not hp.maximum
        return unread and self._forbids_start(sight) is None

    def _forbids_start(self, sight: DefenceSight) -> str | None:
        """What forbids an attack whatever the player's health is."""
        reading = sight.reading
        if self._mode is not DefenceMode.GATHER:
            return f"not gathering ({self._mode})"
        if self.fights >= self.params.max_fights:
            return f"{self.fights} fights in this run already"
        if self._vain >= self.params.vain_attacks:
            return f"the last {self._vain} attacks began no fight"
        if not sight.map_allowed:
            return "the user has not authorised fighting on this map now, or it is not known"
        if not sight.no_players:
            return "the user has not said that no player can be attacked on this map"
        if reading.situation is not Situation.NO_TARGET or reading.target is not None:
            return "a target or a fight already, or the bars cannot be read"
        hunts = self.params.hunt_px > 0
        if hunts and sight.skills is not None and not sight.skills.knows_weapon:
            return "no icon of a weapon skill is known yet, so only basic attacks could follow"
        return self._what_blocks(sight)

    def is_left_alone(self, place: WorldPoint, now: int) -> bool:
        self._left_alone = [
            left for left in self._left_alone if left.until_ns is None or now < left.until_ns
        ]
        return any(left.place.distance(place) <= left.radius for left in self._left_alone)

    def leave_alone(self, place: WorldPoint, now: int, seconds: float) -> None:
        self._left_alone.append(_LeftAlone(place, self.params.leave_px, now + round(seconds * 1e9)))

    def attack_begun(self, sight: DefenceSight, place: WorldPoint, node: WorldPoint | None) -> None:
        """The click on a creature at `place` went out; `node` comes next after the fight."""
        now = sight.reading.ts.monotonic_ns
        self.unfinished = node
        self._attacked_ns, self._attacked_at = now, place
        self._chosen = None
        self._held_ns = None
        self.fight.struck_first()
        self._enter(DefenceMode.HOLD, now)

    # --- one look ------------------------------------------------------------------------------

    def step(self, sight: DefenceSight) -> Turn:
        """Take in one new frame. Frames must come in order, and each only once."""
        turn = self._step(sight)
        cancel = self._cancel_aim(sight)
        if cancel is None or turn.finish or any(isinstance(d, Press) for d in turn.decisions):
            return turn
        self._cancels += 1
        return replace(turn, holds=True, decisions=(*turn.decisions, cancel))

    def _cancel_aim(self, sight: DefenceSight) -> Press | None:
        """A skill was pressed just as its target died, and the game waits for another one."""
        now = sight.reading.ts.monotonic_ns
        if not _aims(sight) or _no_esc(sight) is not None:
            self._aim_ns = None
            return None
        self._aim_ns = now if self._aim_ns is None else self._aim_ns
        since = self._skill_ns
        if since is None or (now - since) / 1e9 > self.params.aim_after_s:
            return None
        aimed_s = (now - self._aim_ns) / 1e9
        if self._cancels >= self.params.aim_tries or aimed_s < self.params.aim_s:
            return None
        self._aim_ns = None  # the next try only after another `aim_s`
        return Press(
            FightKey.CANCEL,
            "stop choosing a target",
            f"{DefenceRule.CANCEL_AIM}: the game waits for a target {(now - since) / 1e9:.1f} s "
            "after a skill",
            "the buttons are no longer faded",
        )

    def _step(self, sight: DefenceSight) -> Turn:
        if self._mode is DefenceMode.FINISHED:
            return Turn(holds=True, finish=True)
        now = sight.reading.ts.monotonic_ns
        fallen = self._fallen(sight, now)
        if fallen is not None:
            return fallen
        if self._mode is DefenceMode.DOWN:
            if sight.busy == CAST_BAR:
                self._lying_ns = now
            if (now - self._lying_ns) / 1e9 < self.params.upright_s:
                return self._get_up(sight, now)  # no key works yet, though it may be struck again
        # The bars may show the fight on a picture the tree does not know.
        engaged = ENGAGED in sight.snapshot.states or sight.reading.situation is Situation.FIGHTING
        if self._mode in (DefenceMode.GATHER, DefenceMode.DOWN, DefenceMode.SETTLE) and engaged:
            if self._mode is DefenceMode.GATHER:
                self.unfinished = None if sight.errand is None else sight.errand.target
            self._enter(DefenceMode.HOLD, now)
        blocked = self._what_blocks(sight)
        said = self.fight.step(
            FightSight(
                sight.reading,
                sight.target,
                sight.map_allowed,
                sight.no_players,
                blocked,
                sight.errand,
                sight.skills,
                aim_at(sight.creature) if sight.creature and sight.no_players else None,
                drop_on(sight.creature) if sight.creature and sight.no_players else None,
            )
        )
        if self._mode is DefenceMode.HOLD and self.fight.mode is not FightMode.IDLE:
            began = self._began(sight, now)
            self._enter(DefenceMode.FIGHT, now)
            self._held_ns = self._attacked_ns = None
            self._clear_blocked()
            self._struck = False
            self._vain = 0
            self.fights += 1
            turn = self._fight(sight, said, blocked, now)
            return replace(turn, decisions=(began, *turn.decisions))
        stop = next((note for note in said if note.stops), None)
        if stop is not None and self._mode is not DefenceMode.FIGHT:
            return self._hand_back(stop.rule, stop.why, sight)
        match self._mode:
            case DefenceMode.GATHER:
                return Turn()
            case DefenceMode.HOLD:
                return self._hold(sight, engaged, now)
            case DefenceMode.FIGHT:
                return self._fight(sight, said, blocked, now)
            case DefenceMode.DOWN:
                return self._get_up(sight, now)
            case DefenceMode.SETTLE:
                return self._settle(sight, now)

    def _fallen(self, sight: DefenceSight, now: int) -> Turn | None:
        """What a character on the ground, or without any health, leads to; None when it stands."""
        hp = sight.reading.hp
        if sight.down:
            self._lying_ns = now
            self._up_ns = self._no_health_ns = None
            if self._mode is DefenceMode.DOWN:
                down_s = (now - self._since_ns) / 1e9
                if down_s <= self.params.down_max_s:
                    return Turn(holds=True)
                return self._hand_back(
                    DefenceRule.STAYED_DOWN, f"on the ground for {down_s:.0f} s", sight
                )
            if self._mode is DefenceMode.GATHER:
                self.unfinished = None if sight.errand is None else sight.errand.target
            by = sight.target.name or "a creature the archive does not know"
            if sight.reading.target is None:
                by = "nobody in the target frame now"
            self.fight.knocked_down()
            self.fight.struck_first(False)
            self._blows.clear()
            self._held_ns = self._attacked_ns = None
            if sight.errand is not None:
                place = sight.errand.position
                self._left_alone.append(_LeftAlone(place, self.params.fall_px, None))
            self._enter(DefenceMode.DOWN, now)
            note = self._note(
                sight,
                "knocked down, wait to get up",
                f"{DefenceRule.KNOCKED_DOWN}: {by}; {self.fights} fights so far",
                "the character gets up by itself",
            )
            return Turn(holds=True, decisions=(note,), knocked_down=True)
        if hp is None or hp.current != 0:
            self._no_health_ns = None
            return None
        if self._no_health_ns is None:
            self._no_health_ns = now
        gone_s = (now - self._no_health_ns) / 1e9
        if gone_s < self.params.no_health_s:
            return Turn(holds=True)
        return self._hand_back(
            DefenceRule.NO_HEALTH,
            f"no health for {gone_s:.1f} s, and nothing says that the character gets up again",
            sight,
        )

    def _get_up(self, sight: DefenceSight, now: int) -> Turn:
        """The words are gone; wait for the cast bar of getting up to go as well."""
        down_s = (now - self._since_ns) / 1e9
        if OPERABLE not in sight.snapshot.states:
            self._up_ns = None
        elif self._up_ns is None:
            self._up_ns = now
        elif (now - self._up_ns) / 1e9 >= self.params.up_s:
            self._up_ns = None
            self._enter(DefenceMode.SETTLE, now)
            why = f"{DefenceRule.UP_AGAIN}: {down_s:.0f} s after the fall"
            return Turn(holds=True, decisions=(self._note(sight, "on its feet again", why),))
        if down_s <= self.params.down_max_s:
            return Turn(holds=True)
        return self._hand_back(
            DefenceRule.STAYED_DOWN, f"not on its feet {down_s:.0f} s after the fall", sight
        )

    def _enter(self, mode: DefenceMode, now: int) -> None:
        self._mode = mode
        self._since_ns = now
        self._still = 0

    def _clear_blocked(self) -> None:
        self._blocked_ns = 0
        self._blocked_look = None

    def _what_blocks(self, sight: DefenceSight) -> str | None:
        cause = transition_cause(sight.snapshot)
        if cause is not None:
            return f"the picture is {cause.value}"
        if sight.down:
            return "the character lies on the ground"
        target = sight.reading.target
        if target is not None and target.hp.maximum is None:
            return "the target's health is not read yet"  # nor whether it is another one
        if sight.busy is not None:
            return sight.busy
        if sight.chat is not ChatLine.CLOSED:
            return f"the chat line is not known to be closed ({sight.chat})"
        return None

    def _began(self, sight: DefenceSight, now: int) -> Note:
        """Whether the agent may have drawn the creature itself, for counting such fights later."""
        first_ns = now if self._held_ns is None else self._held_ns
        ago_s = None if sight.clicked_ns is None else (first_ns - sight.clicked_ns) / 1e9
        own = ago_s is not None and ago_s <= self.params.own_click_s
        when = "no click before" if ago_s is None else f"the last one {ago_s:.1f} s before"
        first = "; the agent struck first" if self._attacked_ns is not None else ""
        return self._note(
            sight,
            "a fight begins",
            f"{DefenceRule.FIGHT_BEGAN}: own click within {self.params.own_click_s:g} s before: "
            f"{'yes' if own else 'no'} ({when}){first}",
        )

    def still(self, press: Press, before: DefenceSight, now: DefenceSight) -> str | None:
        """Right before the key goes out: why `press`, decided on `before`, no longer holds on the
        newest look, or None. It changes nothing, so the rules see that look in their own turn."""
        reading = now.reading
        if self._mode is DefenceMode.HOLD:
            return self._still_chosen(press, before, now)
        if press.key is FightKey.CANCEL:
            return _no_esc(now) if _aims(now) else "the game waits for no target any more"
        blocked = self._what_blocks(now)
        if blocked is not None:
            return blocked
        if reading.situation is not Situation.FIGHTING or reading.target is None:
            return "no fight with a target any more"
        if not now.map_allowed:
            return "the user has not authorised fighting on this map now, or it is not known"
        guard = ARMOUR_KEYS.get(press.key)
        if guard is not None:  # for the character itself, whoever the target is
            state = SkillState.UNKNOWN if now.skills is None else now.skills.of(guard).state
            ready = state is SkillState.READY
            return None if ready else f"{guard.upper()} is not ready any more ({state})"
        hp, target = reading.hp, reading.target.hp
        if hp is None or hp.current is None or not hp.maximum:
            return "own health cannot be read"
        was = None if before.reading.target is None else before.reading.target
        # Where no player can be attacked, the archive may still be learning the name.
        known = now.no_players or (
            now.target.standing is TargetStanding.CONFIRMED
            and now.target.name == before.target.name
        )
        if (
            not known
            or was is None
            or target.maximum != was.hp.maximum
            or reading.target.level != was.level
        ):
            return "another target, or one that is not recognised"
        if not target.current:
            return "the target is dead"
        skill = SKILL_KEYS.get(press.key)
        if skill is not None:
            state = SkillState.UNKNOWN if now.skills is None else now.skills.of(skill).state
            if state is not SkillState.READY:
                return f"{skill.upper()} is not ready any more ({state})"
        if not now.no_players and (press.at is not None or self.fight.may_hit_others(press.key)):
            return f"{press.key.upper()} may hurt a player here"
        if press.at is not None:
            if before.creature is None or now.creature is None:
                return "where the target stands is not seen any more"
            if turned(before.creature, now.creature):
                return "the target stands another way now"
        return None

    def _still_chosen(self, press: Press, before: DefenceSight, now: DefenceSight) -> str | None:
        """As `still`, for a creature that the agent chose and nobody fights yet."""
        was, target = before.reading.target, now.reading.target
        if now.reading.situation is not Situation.SELECTED or target is None or was is None:
            return "no creature is merely chosen any more"
        if target.hp.maximum != was.hp.maximum or target.level != was.level:
            return "another target"
        if press.key is FightKey.CANCEL:
            return _no_esc(now)
        if not (now.map_allowed and now.no_players):
            return "no attack may be begun on this map now"
        return self._what_blocks(now)

    def _with_the_chosen(self, sight: DefenceSight, now: int) -> Turn | None:
        """A creature was clicked and is still the target, but no fight began, as with a marmot
        behind a tree (Issue #269): strike it with the space bar once, then let go of it."""
        if self.params.hunt_px <= 0 or self._attacked_at is None or sight.reading.target is None:
            return None
        if self._chosen is FightKey.CANCEL or not (sight.map_allowed and sight.no_players):
            return None
        self._held_ns = now
        if self._chosen is None:
            self._chosen = FightKey.SPACE
            why = f"{DefenceRule.STRIKE_CHOSEN}: it was clicked and is the target, but no fight"
            return Turn(
                holds=True,
                decisions=(Press(FightKey.SPACE, "strike with space", why, "a fight begins"),),
            )
        self._chosen = FightKey.CANCEL
        why = f"{DefenceRule.LET_GO}: the space bar began no fight either"
        return Turn(
            holds=True,
            decisions=(Press(FightKey.CANCEL, "let go of the target", why, "no target frame"),),
        )

    def _hold(self, sight: DefenceSight, engaged: bool, now: int) -> Turn:
        if self._attacked_ns is not None:
            waited_s = (now - self._attacked_ns) / 1e9
            if waited_s < self.params.start_s:
                return Turn(holds=True)
            self._attacked_ns = None
            self.fight.struck_first(False)
            self._vain += 1
            assert self._attacked_at is not None
            self.leave_alone(self._attacked_at, now, self.params.leave_s)
            why = f"{DefenceRule.ATTACK_NOT_BEGUN}: no fight {waited_s:.1f} s after the click"
            return Turn(holds=True, decisions=(self._note(sight, "the attack did not begin", why),))
        if self._held_ns is None:
            self._held_ns = now
        # A picture the tree does not know does not show that the target is gone.
        if not engaged and transition_cause(sight.snapshot) is None:
            self._enter(DefenceMode.SETTLE, now)
            return self._settle(sight, now)
        held_s = (now - self._held_ns) / 1e9
        if held_s < self.params.hold_s:
            return Turn(holds=True)
        chosen = self._with_the_chosen(sight, now)
        if chosen is not None:
            return chosen
        return self._hand_back(
            DefenceRule.SELECTED_ONLY,
            f"a target frame, on and off, for {held_s:.1f} s and no fight; "
            "the agent only strikes back",
            sight,
        )

    def _fight(
        self, sight: DefenceSight, said: tuple[FightNote, ...], blocked: str | None, now: int
    ) -> Turn:
        decisions: list[Note | Press | Dodge] = list(self._effects(sight, now))
        if self.fight.mode is FightMode.STOPPED and not any(note.stops for note in said):
            # Its stop was said before: whatever hid it, nobody else ends this fight.
            return self._hand_back(
                DefenceRule.FIGHT_BLOCKED, "the fight rules have stopped already", sight
            )
        for note in said:
            if note.rule is FightRule.FIGHT_START:
                self.fights += self._struck
                self._struck = True
        for note in said:
            if note.stops:
                stop = self._hand_back(note.rule, note.why, sight)
                return replace(stop, decisions=(*decisions, *stop.decisions))
            if note.rule is FightRule.FIGHT_OVER:
                self._blows.clear()
                self._enter(DefenceMode.SETTLE, now)
            if note.rule is not FightRule.WAIT_EFFECT:  # what came of it gets a note of its own
                decisions.append(self._decision(note, sight))
        decisions = self._out_of_the_way(decisions, sight, blocked, now)
        stop = self._stuck(sight, blocked, now)
        if stop is not None:
            notes = (d for d in decisions if isinstance(d, Note))  # handing back presses nothing
            return replace(stop, decisions=(*notes, *stop.decisions))
        return Turn(holds=True, decisions=tuple(decisions))

    def _out_of_the_way(
        self,
        decisions: list[Note | Press | Dodge],
        sight: DefenceSight,
        blocked: str | None,
        now: int,
    ) -> list[Note | Press | Dodge]:
        """`decisions`, or a walk out of a skill's area in the place of the key press."""
        params = self.params
        self._feel(sight, now)
        if self._mode is not DefenceMode.FIGHT:
            return decisions
        if not params.dodge:
            return self._shielded(decisions, sight, blocked, now)
        if now >= self._area_over_ns:
            self._dodges = 0
        if sight.shift is not None:
            self._dodge_px += math.hypot(sight.shift.dx, sight.shift.dy / SQUASH)
        if self._dodge_px >= MOVED_PX:
            self._no_way.clear()
        # Until it is out, by how far the picture has moved: a strike would stop it inside. Once the
        # skill has hit there is nothing left to walk away from.
        walking = (
            self._dodging_ns is not None
            and now < self._dodging_ns
            and self._dodge_px < self._dodge_far
            and now < self._area_over_ns - round(AREA_FADES_S * 1e9)
        )
        stuck = (now - self._dodge_ns) / 1e9 >= params.dodge_stuck_s and self._dodge_px < MOVED_PX
        if walking and stuck:
            self._no_way.append(self._dodge_way)
            self._dodging_ns, walking = None, False
            self.fight.walked()  # it may have begun to walk after all: strike on in any case
            self._dodges = min(len(self._no_way), params.dodge_tries)
        if self._dodging_ns is not None and not walking:
            self._dodging_ns = None
            self.fight.walked()  # walking ended its own strikes
        more = None if walking else self._dodge(sight, blocked, now)
        if more is None and not walking:
            return self._shielded(decisions, sight, blocked, now)
        if isinstance(more, Note):
            return [more, *decisions]
        kept: list[Note | Press | Dodge] = [d for d in decisions if isinstance(d, Note)]
        if len(kept) < len(decisions):
            self.fight.not_sent()
        # A panel or a transition forbids the click as well; a cast bar of the character's does not.
        free = blocked is None or blocked == sight.busy
        return [*kept, more] if more is not None and free else kept

    def _feel(self, sight: DefenceSight, now: int) -> None:
        """Was the player hurt since the last look?"""
        hp = sight.reading.hp
        if hp is None or hp.current is None:
            return
        if self._health is not None and hp.current < self._health:
            self._hurt_ns = now
        self._health = hp.current

    def _shielded(
        self,
        decisions: list[Note | Press | Dodge],
        sight: DefenceSight,
        blocked: str | None,
        now: int,
    ) -> list[Note | Press | Dodge]:
        """`decisions`, or R or D in the place of the key press while blows fall at low health."""
        params, hp = self.params, sight.reading.hp
        if (
            not params.armour
            or hp is None
            or hp.current is None
            or not hp.maximum
            or hp.current / hp.maximum >= params.low_health
            or self._hurt_ns is None
            or now - self._hurt_ns > params.hurt_s * 1e9
        ):
            return decisions
        # The next blow of those that fall now comes within a second or so.
        why = f"own health {hp.current}/{hp.maximum}, and it falls"
        press = self._shield(sight, blocked, 0.0, why, now)
        if press is None:
            return decisions
        kept: list[Note | Press | Dodge] = [d for d in decisions if isinstance(d, Note)]
        if len(kept) < len(decisions):
            self.fight.not_sent()
        return [*kept, press]

    def _shield(
        self, sight: DefenceSight, blocked: str | None, hit_in_s: float, why: str, now: int
    ) -> Press | None:
        last = self._shield_ns
        if blocked is not None or not sight.map_allowed or sight.reading.target is None:
            return None  # the key would be refused
        if last is not None and now - last < self.params.shield_s * 1e9:
            return None
        key = self._armour.shield(sight.skills, sight.reading.mp, hit_in_s)
        if key is None:
            return None
        self._shield_ns = now
        reason = f"{DefenceRule.SHIELD}: {why}; {key.upper()} is ready"
        return Press(key, f"shield the character with {key}", reason, "the next blow does less")

    def _dodge(
        self, sight: DefenceSight, blocked: str | None, now: int
    ) -> Note | Dodge | Press | None:
        params = self.params
        if not sight.danger or not sight.map_allowed:
            return None
        if all(area.depth(GROUND_FEET.x, GROUND_FEET.y) < 0 for area in sight.danger):
            return None
        danger = sight.danger[0]
        over_ns = now + round((max(danger.left_s, 0.0) + AREA_FADES_S) * 1e9)
        if over_ns > self._area_over_ns + NEXT_AREA_NS:
            self._dodges = 0  # that is the next one already
        self._area_over_ns = over_ns
        if self._dodges >= params.dodge_tries:
            return None
        places: list[tuple[ClientPoint, float]] = []
        for x, y, far in way_out(sight.danger, params.dodge_margin_px):
            on = max(1.0, params.dodge_click_px / far)
            x, y = (
                GROUND_FEET.x + (x - GROUND_FEET.x) * on,
                GROUND_FEET.y + (y - GROUND_FEET.y) * on,
            )
            way = math.atan2(y - GROUND_FEET.y, x - GROUND_FEET.x)
            tried = any(abs(math.remainder(way - no, math.tau)) < WAY_RAD for no in self._no_way)
            if clickable(x, y) and not tried:
                places.append((ClientPoint(x=round(x), y=round(y)), far))
        # After a refusal one that lies another way: what moved there may still be there.
        k = max(self._dodges - len(self._no_way), 0) * 2
        what = f"{danger.skill.name}, {danger.score:.2f} seen, hits in about {danger.left_s:.1f} s"
        if k >= len(places):
            return self._brace(sight, blocked, danger, f"{what}; no way out", now)
        at, far = places[k]
        takes_s = params.dodge_start_s + far / params.walk_px_s
        inside = far - params.dodge_margin_px
        key = None
        if params.dodge_start_s + inside / params.walk_px_s > danger.left_s:
            start_s = params.dodge_start_s + KEY_TO_CLICK_S
            sprint = self._armour.sprint(sight.skills) if params.armour else None
            if sprint is None or (
                start_s + inside / (params.walk_px_s * sprint[1]) > danger.left_s
            ):
                braced = self._brace(sight, blocked, danger, f"{what}; {far:.0f} px out", now)
                if braced is not None or self._dodges < params.dodge_tries:
                    return braced
                why = f"{DefenceRule.TOO_LATE_TO_DODGE}: {what}; {far:.0f} px out"
                return self._note(sight, "stand in the skill, no time to get out", why)
            key, faster = sprint
            takes_s = start_s + far / (params.walk_px_s * faster)
        self._dodges += 1
        return Dodge(
            at,
            "walk out of a skill's area",
            f"{DefenceRule.DODGE_SKILL}: {what}; {far:.0f} px out, to ({at.x}, {at.y})"
            + ("" if key is None else f", running with {key}"),
            "the character leaves the area before it hits",
            takes_s,
            far,
            key,
        )

    def _brace(
        self, sight: DefenceSight, blocked: str | None, danger: Telegraph, what: str, now: int
    ) -> Press | None:
        """R or D against an area that cannot be left. Without one this area is given up, unless it
        is only too early for one that makes immune."""
        left_s = danger.left_s
        if self.params.armour and left_s >= WORKS_S:
            press = self._shield(sight, blocked, left_s, what, now)
            if press is None and self._armour.too_early(sight.skills, left_s):
                return None
            if press is not None:
                self._dodges = self.params.dodge_tries
                return press
        self._dodges = self.params.dodge_tries
        return None

    def dodge_sent(self, dodge: Dodge, sight: DefenceSight) -> None:
        """The click of a dodge went out."""
        self.dodged += 1
        self._dodges = self.params.dodge_tries  # once for each area, if it does walk
        self._dodge_far = dodge.far_px
        self._dodge_ns, self._dodge_px = sight.reading.ts.monotonic_ns, 0.0
        self._dodge_way = math.atan2(dodge.at.y - GROUND_FEET.y, dodge.at.x - GROUND_FEET.x)
        self._dodging_ns = sight.reading.ts.monotonic_ns + round((dodge.takes_s + LATE_S) * 1e9)
        self._clear_blocked()

    def _stuck(self, sight: DefenceSight, blocked: str | None, now: int) -> Turn | None:
        if self._refused >= self.params.max_refused_keys:
            return self._hand_back(
                DefenceRule.KEYS_REFUSED,
                f"the input layer refused {self._refused} key presses in a row (see the audit log)",
                sight,
            )
        # While the character strikes by itself no key is wanted, so nothing is in the way of one.
        # A picture nobody knows counts all the same.
        wanted = self.fight.held_up or transition_cause(sight.snapshot) is not None
        if blocked is None or not wanted or sight.reading.situation is not Situation.FIGHTING:
            self._blocked_look = None
            return None
        # One wait for everything: what is in the way may change its name from look to look (a cast
        # bar, then the icons' flash).
        if self._blocked_look is not None:
            self._blocked_ns += now - self._blocked_look
        self._blocked_look = now
        lasted_s = self._blocked_ns / 1e9
        if lasted_s < self.params.blocked_s:
            return None
        return self._hand_back(
            DefenceRule.FIGHT_BLOCKED,
            f"in a fight and no key could be pressed for {lasted_s:.1f} s: {blocked}",
            sight,
        )

    def _effects(self, sight: DefenceSight, now: int) -> tuple[Note, ...]:
        """What the attacks that went out have done, one note each."""
        reading = sight.reading
        target = None if reading.target is None else reading.target.hp
        energy = None if reading.mp is None else reading.mp.current
        notes: list[Note] = []
        waiting: list[_Blow] = []
        for blow in self._blows:
            after_s = (now - blow.at_ns) / 1e9
            spent = f"energy {_number(blow.energy)} -> {_number(energy)}"
            lost = _lost(blow.target, target)
            if lost > 0 and not notes:  # the oldest gets it; the others wait for the next loss
                notes.append(
                    self._note(
                        sight,
                        "the attack took effect",
                        f"{DefenceRule.ATTACK_LANDED}: {blow.key} after {after_s:.1f} s: the "
                        f"target lost {lost}; {spent}",
                    )
                )
            elif after_s >= self.params.effect_s:
                notes.append(
                    self._note(
                        sight,
                        "no effect of the attack was seen",
                        f"{DefenceRule.ATTACK_UNSEEN}: {blow.key}: "
                        + ("no target frame" if target is None else "the target lost nothing")
                        + f" after {after_s:.1f} s; {spent}",
                    )
                )
            else:
                waiting.append(blow)
        if notes and target is not None and target.known:
            for blow in waiting:
                blow.target = target
        self._blows = waiting
        return tuple(notes)

    def _recovers(self, sight: DefenceSight) -> bool:
        hp = sight.reading.hp
        if hp is None or hp.current is None or not hp.maximum:
            return False
        return hp.current / hp.maximum < self.params.recover_health

    def _settle(self, sight: DefenceSight, now: int) -> Turn:
        snapshot, shift = sight.snapshot, sight.shift
        states = snapshot.states
        waited_s = (now - self._since_ns) / 1e9
        if self.fights > self.params.max_fights:
            # Not while it is being struck: to stop then is to stand there and be hit (Issue #238).
            return self._hand_back(
                DefenceRule.TOO_MANY_FIGHTS,
                f"{self.fights} fights in this run, more than {self.params.max_fights}, and the "
                "last one is over",
                sight,
            )
        if waited_s < self.params.recover_s and self._recovers(sight):
            # Walking on might bring it to the next creatures. The picture need not be at rest all
            # the while: how long it may take for that counts from the end of this (Issue #269).
            self._still, self._recovered_ns = 0, now
            return Turn(holds=True)
        settling_s = (now - max(self._since_ns, self._recovered_ns)) / 1e9
        if transition_cause(snapshot) is None and (OPERABLE in states or GATHERING in states):
            at_rest = (
                shift is not None and shift.length <= self.params.settle_px and not _aims(sight)
            )
            self._still = self._still + 1 if at_rest else 0
            if self._still < self.params.settle_looks:
                if settling_s < self.params.settle_timeout_s:
                    return Turn(holds=True)
                return self._hand_back(
                    DefenceRule.NOT_SETTLED,
                    f"the picture did not come to rest within {waited_s:.1f} s after the fight",
                    sight,
                )
            why = f"at rest for {self._still} frames"
        else:
            why = f"the picture is {states[-1] if states else 'unknown'}, which gathering handles"
        self._mode = DefenceMode.GATHER
        self._held_ns = None
        note = self._note(
            sight,
            "go back to gathering",
            f"{DefenceRule.RESUME_GATHERING}: {why}, {waited_s:.1f} s after the fight; "
            f"{self.fights} fights so far",
            "a node is detected afresh and clicked",
        )
        return Turn(decisions=(note,), resumes=True)

    # --- helpers -------------------------------------------------------------------------------

    def _decision(self, note: FightNote, sight: DefenceSight) -> Note | Press:
        if note.key is not None:
            return Press(
                note.key,
                f"strike back with {note.key}",
                note.reason,
                "the target loses health, and the character strikes until it is dead",
                note.at,
            )
        return self._note(sight, "in a fight, no key pressed", note.reason)

    @staticmethod
    def _note(sight: DefenceSight, decision: str, reason: str, expect: str | None = None) -> Note:
        frame = sight.snapshot.frame
        return Note(DecisionKind.WAIT, decision, reason, () if frame is None else (frame,), expect)

    def _hand_back(self, rule: StrEnum, why: str, sight: DefenceSight) -> Turn:
        self._mode = DefenceMode.FINISHED
        frame = sight.snapshot.frame
        note = Note(
            DecisionKind.HAND_BACK,
            "hand back to the user",
            f"{rule}: {why}",
            () if frame is None else (frame,),
            "the user takes over",
        )
        return Turn(holds=True, decisions=(note,), finish=True)


def _character() -> ClientPoint:
    x1, y1, x2, y2 = CHARACTER_AREA
    return ClientPoint(x=round((x1 + x2) / 2), y=round((y1 + y2) / 2))


def _aims(sight: DefenceSight) -> bool:
    """Whether the game waits for a target for a skill. A lost connection fades the buttons too, but
    the tree does not know that picture."""
    skills = sight.skills
    return skills is not None and skills.aiming and transition_cause(sight.snapshot) is None


def _no_esc(sight: DefenceSight) -> str | None:
    """Why Esc must not go out although the buttons look faded, or None. Where the game waits for no
    target it opens the menu, or closes the chat line the user writes in."""
    hp = sight.reading.hp
    if sight.down:
        return "the character lies on the ground"
    if hp is not None and hp.current == 0:
        return "the character has no health"
    return "the chat line is open" if sight.chat is ChatLine.OPEN else None


def _lost(before: Gauge | None, now: Gauge | None) -> int:
    """How much the same creature lost; 0 when it cannot be told."""
    if before is None or now is None or before.maximum != now.maximum:
        return 0
    if before.current is None or now.current is None:
        return 0
    return max(0, before.current - now.current)


def _number(value: int | None) -> str:
    return "unknown" if value is None else str(value)


class InterruptedGathering(GatherMachine):
    """The gathering rules, able to stand still for a fight and go on after it."""

    def __init__(
        self,
        started: Timestamp,
        params: GatherParams | None = None,
        *,
        run_s: float | None = None,
    ) -> None:
        super().__init__(started, params, run_s=run_s)
        self._unfinished: WorldPoint | None = None
        self._step_ns = 0
        self.clicked_ns: int | None = None
        """The time of the look the last click that went out was decided on."""

    def step(self, sight: Sight) -> Step:
        self._step_ns = sight.snapshot.ts.monotonic_ns
        return super().step(sight)

    def click_sent(self, at_ns: int | None = None) -> None:
        super().click_sent(at_ns)
        self.clicked_ns = self._step_ns

    @property
    def errand(self) -> Errand:
        """As in gathering; until it was looked for, the node from before the last interruption."""
        errand = super().errand
        return errand if errand.target is not None else replace(errand, target=self._unfinished)

    def stand_by(self, sight: Sight) -> None:
        """Take in a look without a step: the position and the watchdog go on counting."""
        self._watchdog.observe(sight.snapshot)
        if sight.new_frame and transition_cause(sight.snapshot) is None:
            self._odometer.add(sight.shift)

    def resume(self, unfinished: WorldPoint | None) -> None:
        """Look for nodes afresh; the one at `unfinished` comes first if it is seen there."""
        self._reset(Mode.SEEK)
        self._waiting = None
        self._unfinished = unfinished

    def _seek(self, sight: Sight, now: int) -> Step:
        place = self._unfinished
        if place is None or sight.nodes is None:
            return super()._seek(sight, now)
        self._unfinished = None
        node = self._rematch(sight.nodes, *self._odometer.to_client(place))
        if node is None or self._blacklist.blocks(self._odometer.to_world(node.box.center), now):
            return super()._seek(sight, now)
        # A list of that one node: what a click on a node sets up is the base class's business.
        only = replace(sight, nodes=sight.nodes.model_copy(update={"nodes": (node,)}))
        step = super()._seek(only, now)
        return Step(
            tuple(
                replace(
                    decision,
                    decision="click the unfinished node",
                    reason=f"{DefenceRule.CLICK_UNFINISHED_NODE}: a live node where the one from "
                    f"before the fight was; {decision.reason}",
                )
                for decision in step.decisions
            ),
            step.finish,
        )


class DefenceIO(AgentIO, Protocol):
    """What the workbench gives an agent that may defend itself."""

    def target(self, frame: Frame, reading: HudReading) -> TargetVerdict:
        """What the archive says about the target of `reading`, from memory."""
        ...

    def map_allowed(self) -> bool:
        """Whether the user has authorised fighting where the player is known to be, or the fight
        going on began while they had."""
        ...

    def no_players(self) -> bool:
        """Whether the user said that no player can be attacked on this map."""
        ...

    def fell(self) -> None:
        """The character was knocked down: count it for the authorisation."""
        ...

    def point_at(self, look: Look, at: ClientPoint, reason: str) -> Under:
        """Rest the pointer at `at` and say what lies there; unknown when it could not go there.
        Nothing is clicked."""
        ...

    def attack(
        self,
        look: Look,
        at: ClientPoint,
        decision: str,
        reason: str,
        expect: str,
        still: Callable[[Look], str | None],
    ) -> bool:
        """Click on the creature at `at`, only while the pointer shows a sword there and `still`
        says None about the newest look. True when the click was sent."""
        ...

    def press(
        self,
        look: Look,
        key: FightKey,
        decision: str,
        reason: str,
        expect: str,
        still: Callable[[Look], str | None],
        at: ClientPoint | None = None,
    ) -> bool:
        """With `at`, a click there follows as part of the same input.

        Record the decision, then press `key` briefly, based on the look's frame. Between the
        two `still` is asked about the newest look: it says why the key must not go out any more,
        or None. True when it was sent; False when it was refused."""
        ...

    def walk(
        self,
        look: Look,
        at: ClientPoint,
        decision: str,
        reason: str,
        expect: str,
        key: FightKey | None = None,
    ) -> bool:
        """Click on the ground at `at` in a fight, only while the pointer shows ground there. True
        when the click was sent. Quick: a skill is about to hit. `key` is pressed right before it,
        as part of the same input."""
        ...


class _SeesNoNodes:
    """A detector for a run that only fights: there is nothing to gather."""

    def __init__(self, detector: NodeDetector) -> None:
        self._detector = detector

    @property
    def model(self) -> str:
        return self._detector.model

    @property
    def model_version(self) -> str:
        return self._detector.model_version

    @property
    def names(self) -> Mapping[int, str]:
        return self._detector.names

    @property
    def min_confidence(self) -> float:
        return self._detector.min_confidence

    def detect(self, image: NDArray[np.uint8]) -> Sequence[RawDetection]:
        return ()


def fights_only(
    params: GatherParams | None = None, defence: DefenceParams | None = None
) -> tuple[GatherParams, DefenceParams]:
    """The settings of a run that looks for creatures instead of nodes (#241, user, 2027-01-01):
    it walks the round of the search, and that nothing is gathered does not end it."""
    return (
        replace(params or GatherParams(), empty_s=math.inf, search_again_s=20.0),
        replace(defence or DefenceParams(), hunt_px=HUNT_PX, leave_s=20.0, recover_health=0.8),
    )


class DefendingAgent:
    """Gathers like `GatherAgent`, strikes back when attacked, and strikes first at what is in the
    way or beside the next node."""

    def __init__(
        self,
        detector: NodeDetector,
        params: GatherParams | None = None,
        defence: DefenceParams | None = None,
        *,
        tick_s: float = TICK_S,
        fight_tick_s: float = FIGHT_TICK_S,
        run_s: float | None = None,
        chat: ChatCheck = chat_line,
        icons: Mapping[Skill, Pixels] | None = None,
        perf_ns: Callable[[], int] = time.perf_counter_ns,
        gathers: bool = True,
    ) -> None:
        """Without `gathers` it only fights (`fights_only`). `icons`: the skills at rest, if
        somebody has learned them; it takes 1.5 quiet seconds, and a run may begin in a fight."""
        if not gathers:
            detector = _SeesNoNodes(detector)
            params, defence = fights_only(params, defence)
        self._detector = detector
        self._gathers = gathers
        self.params = params or GatherParams()
        self.defence = Defence(defence)
        self._tick_s = tick_s
        self._run_s = run_s
        self._fight_tick_s = min(tick_s, fight_tick_s)
        self._chat = chat
        self._perf_ns = perf_ns
        self.machine: InterruptedGathering | None = None
        self.map: MapKeeper | None = None
        """The obstacle map while a run uses one, for the live page (Issue #183)."""
        self._use_terrain = use_terrain()
        self._tries = 0
        """Attacks beside a node refused in a row."""
        self._watch_ns: int | None = None
        """Since when a node waits to be clicked because it is not known what moves, or the
        player's health."""
        self._hud, self._bar = CombatWatcher("agent"), SkillBar(icons)
        self._areas, self._casts = TelegraphWatcher(), Casts()
        self._creatures: tuple[HealthBar, ...] = ()
        """Those in the fight, where they were seen last."""
        self._caster: ClientPoint | None = None
        """Where the target stood when its bar was last seen: a fire may cover that."""
        self._bar_s = -math.inf
        self._read: (
            tuple[FrameRef, HudReading, SkillBarLook, ClientPoint | None, tuple[Telegraph, ...]]
            | None
        ) = None
        """What the last frame showed: they take each frame once, and the look before a key may be
        the next turn's as well."""

    @property
    def mode(self) -> str | None:
        """For the status: the gathering rules' mode, or the defence's while it holds them."""
        if self.defence.mode is not DefenceMode.GATHER:
            return self.defence.mode.value
        return None if self.machine is None else self.machine.mode.value

    def run(self, io: DefenceIO) -> None:
        """Run until handed back; exceptions from `io` end the run."""
        io.take_input()
        look = io.look()
        if not self._gathers and look.frame is not None and mounted(look.frame):
            # Nothing can be attacked from a mount; gathering gets off by itself.
            why = "the character is on a mount, where it has no skills: get off (A) and start again"
            io.record(
                look,
                DecisionKind.HAND_BACK,
                "hand back to the user",
                f"{DefenceRule.ON_A_MOUNT}: {why}",
                (look.frame.meta.ref,),
                "the user takes over",
            )
            return
        machine = InterruptedGathering(look.snapshot.ts, self.params, run_s=self._run_s)
        self.machine = machine
        ways = Wayfinder() if self._use_terrain else None
        self.map = None if ways is None else ways.map
        try:
            self._gather(io, look, machine, ways)
        finally:
            self.map = None

    def _gather(
        self,
        io: DefenceIO,
        look: Look,
        machine: InterruptedGathering,
        ways: Wayfinder | None,
    ) -> None:
        view, movers = View(self._detector), MoverWatch()
        turn = Turn()
        sight: DefenceSight | None = None
        waits = False
        """Gathering stands still until the next new frame: a creature was clicked, or looked at."""
        while True:
            started = self._perf_ns()
            new_frame, shift = view.move(look)
            if look.frame is not None and new_frame:
                sight = self._see(io, look, look.frame, shift, machine)
                turn = self.defence.step(sight)
                self._carry_out(io, look, turn, sight)
                if turn.knocked_down:
                    io.fell()
                if turn.resumes:
                    machine.resume(self.defence.unfinished)
            if ways is not None and new_frame:
                ways.see(look, shift)  # after a key press: on a walk it takes up to 0.1 s
            # On a repeated frame the last turn still holds; without a picture gathering's own
            # rules wait, and the guard takes the lease within a second.
            if turn.holds:
                self._watch_ns = None
            if turn.holds or (waits and not new_frame):
                machine.stand_by(Sight(look.snapshot, None, new_frame, shift))
                finished = turn.finish
            else:
                nodes = view.nodes(io, look)
                if ways is not None and new_frame:
                    ways.note(nodes)
                seen = sight if new_frame and look.frame is not None else None
                moving = None
                if seen is not None and look.frame is not None:
                    at_s = look.frame.meta.ts.monotonic_ns / 1e9
                    moving = movers.see(look.frame.pixels, shift, at_s)
                waits = seen is not None and self._strike_near_node(io, look, seen, moving, nodes)
                if waits:
                    machine.stand_by(Sight(look.snapshot, None, new_frame, shift))
                    finished = False
                else:

                    def in_the_way(
                        click: Click, seen: DefenceSight | None = seen, look: Look = look
                    ) -> bool:
                        return seen is not None and self._strike_in_the_way(io, look, seen, click)

                    finished = gather_step(
                        io, look, machine, nodes, new_frame, shift, ways, in_the_way
                    ).finish
                    waits = self.defence.mode is DefenceMode.HOLD
            if finished:
                return
            tick_s = self._fight_tick_s if turn.holds else self._tick_s
            elapsed = (self._perf_ns() - started) / 1e9
            io.wait(max(0.0, tick_s - elapsed))
            look = io.look()

    # --- striking first ------------------------------------------------------------------------

    def _strike_in_the_way(
        self, io: DefenceIO, look: Look, sight: DefenceSight, click: Click
    ) -> bool:
        """Attack what the pointer showed where `click` was to go."""
        machine = self.machine
        assert machine is not None
        now, place = sight.reading.ts.monotonic_ns, machine.world(click.at)
        if self.defence.may_start(sight) is not None or self.defence.is_left_alone(place, now):
            return False
        reason = (
            f"{DefenceRule.STRIKE_IN_THE_WAY}: the pointer shows a sword where to click for "
            f"{click.reason.split(':')[0]}"
        )
        # The click may have been the first one for its node, which `sight` cannot know of yet.
        return self._attack(io, look, sight, click.at, place, machine.errand.target, reason)

    def _strike_near_node(
        self,
        io: DefenceIO,
        look: Look,
        sight: DefenceSight,
        moving: Movers | Unknown | None,
        nodes: NodeObservations | None,
    ) -> bool:
        """Before the next node is clicked: point at what moves beside it, and attack it if it can
        be. True when gathering has to wait for this look."""
        machine, params = self.machine, self.defence.params
        assert machine is not None
        if machine.mode is not Mode.SEEK or OPERABLE not in sight.snapshot.states:
            self._tries, self._watch_ns = 0, None
            return False
        unread = self.defence.lacks_health(sight)
        if nodes is None or (not unread and self.defence.may_start(sight) is not None):
            return False
        now = sight.reading.ts.monotonic_ns
        if machine.enough(now) is not None:
            return False
        wanted = machine.clickable_nodes(nodes, now)
        if not wanted and params.hunt_px <= 0:
            return False
        if unread or not isinstance(moving, Movers):
            self._watch_ns = now if self._watch_ns is None else self._watch_ns
            return now - self._watch_ns < params.watch_s * 1e9
        self._watch_ns = None
        centre = wanted[0].box.center if wanted else _character()
        reach = params.near_px if wanted else params.hunt_px
        beside: list[tuple[float, ClientPoint]] = []
        for mover in moving.found:
            at = mover.box.center
            away = math.hypot(at.x - centre.x, at.y - centre.y)
            if (
                mover.confidence >= params.near_confidence
                and away <= reach
                and clickable(at.x, at.y)
                and not self.defence.is_left_alone(machine.world(at), now)
            ):
                beside.append((away, at))
        if not beside:
            return False
        away, at = min(beside, key=lambda found: found[0])
        place = machine.world(at)
        if wanted:
            seen = f"something moves {away:.0f} px from the node to gather next"
            pointing, striking = DefenceRule.LOOK_NEAR_NODE, DefenceRule.STRIKE_NEAR_NODE
        else:
            seen = f"no node in view, and something moves {away:.0f} px from the character"
            pointing, striking = DefenceRule.LOOK_FOR_PREY, DefenceRule.STRIKE_PREY
        under = io.point_at(look, at, f"{pointing}: {seen}")
        if under is not Under.ENEMY:
            self.defence.leave_alone(place, now, params.look_again_s)
            return True  # the pointer moved: take a new look first
        reason = f"{striking}: {seen}, and the pointer shows a sword there"
        after = machine.world(centre) if wanted else None
        if self._attack(io, look, sight, at, place, after, reason):
            self._tries = 0
            return True
        self._tries += 1
        if self._tries >= params.tries:
            self._tries = 0
            self.defence.leave_alone(place, now, params.look_again_s)
        return True

    def _attack(
        self,
        io: DefenceIO,
        look: Look,
        sight: DefenceSight,
        at: ClientPoint,
        place: WorldPoint,
        node: WorldPoint | None,
        reason: str,
    ) -> bool:
        def still(newest: Look) -> str | None:
            if newest.frame is None:
                return "no picture"
            return self.defence.may_start(
                self._see(io, newest, newest.frame, None, self.machine, again=True)
            )

        if not io.attack(
            look,
            at,
            "attack the creature",
            reason,
            "the character strikes it until it is dead",
            still,
        ):
            return False
        self.defence.attack_begun(sight, place, node)
        return True

    def _see(
        self,
        io: DefenceIO,
        look: Look,
        frame: Frame,
        shift: Shift | None,
        machine: InterruptedGathering | None,
        again: bool = False,
        aims: bool = False,
    ) -> DefenceSight:
        """`again`: only to look once more right before an input. Areas are not searched for then:
        the time that takes would make the picture too old for the key. `aims`: it needs to know
        where the target stands."""
        if self._read is None or self._read[0] != frame.meta.ref:
            reading = self._hud.look(frame, datetime.datetime.now().astimezone()).reading
            skills = self._bar.look(frame, reading)
            # A search of the picture: right before an input only for a skill that needs a click.
            search = not again or aims
            placed = self.defence.fight.placed
            stands = target_stands(frame.pixels, reading, skills, placed) if search else None
            danger = () if again else self._danger(frame, reading, stands)
            self._read = (frame.meta.ref, reading, skills, stands, danger)
        _, reading, skills, stands, danger = self._read
        return DefenceSight(
            snapshot=look.snapshot,
            reading=reading,
            target=(io.target(frame, reading) if reading.target is not None else UNKNOWN_TARGET),
            map_allowed=io.map_allowed(),
            no_players=io.no_players(),
            down=knocked_down(frame),
            busy=skills.busy,
            skills=skills,
            creature=stands,
            danger=danger,
            chat=self._chat(frame),
            shift=shift,
            errand=None if machine is None else machine.errand,
            clicked_ns=None if machine is None else machine.clicked_ns,
        )

    def _danger(
        self, frame: Frame, reading: HudReading, stands: ClientPoint | None
    ) -> tuple[Telegraph, ...]:
        """The areas a skill is about to hit, by this frame. Looked for in a fight only."""
        if not self.defence.params.dodge or reading.situation is not Situation.FIGHTING:
            self._areas.reset()
            self._casts.reset()
            self._caster, self._creatures = None, ()
            return ()
        at_s = frame.meta.ts.monotonic_ns / 1e9
        if at_s - self._bar_s >= (
            BAR_EVERY_S if stands is None else SLOW_BAR_EVERY_S
        ):  # a search, about 25 ms
            self._bar_s = at_s
            found = health_bars(frame.pixels, *FIGHT_COLUMNS)
            self._creatures = found or self._creatures  # a fire may cover them
            chosen = [bar.feet for bar in found if bar.selected]
            if stands is None and len(chosen) == 1:
                stands = chosen[0]
        if stands is not None:
            self._caster = ClientPoint(x=stands.x, y=stands.y + MAN_PX)
        area = self._areas.see(frame.pixels, at_s, self._caster)
        casts = cast_bars(frame.pixels, self._creatures)
        return self._casts.see(casts, at_s, self._areas.shift, area)

    def _carry_out(self, io: DefenceIO, look: Look, turn: Turn, sight: DefenceSight) -> None:
        for decision in turn.decisions:
            match decision:
                case Press():

                    def still(newest: Look, press: Press = decision) -> str | None:
                        if newest.frame is None:
                            return "no picture"
                        aims = press.at is not None
                        now = self._see(
                            io, newest, newest.frame, None, self.machine, again=True, aims=aims
                        )
                        return self.defence.still(press, sight, now)

                    if io.press(
                        look,
                        decision.key,
                        decision.decision,
                        decision.reason,
                        decision.expect,
                        still,
                        decision.at,
                    ):
                        self.defence.key_sent(decision, sight)
                    else:
                        self.defence.key_refused(decision)
                case Dodge():
                    if io.walk(
                        look,
                        decision.at,
                        decision.decision,
                        decision.reason,
                        decision.expect,
                        decision.key,
                    ):
                        self.defence.dodge_sent(decision, sight)
                case Note():
                    record(io, look, decision)
                    if decision.kind is DecisionKind.HAND_BACK and self.machine is not None:
                        self.machine.ended = decision.reason
