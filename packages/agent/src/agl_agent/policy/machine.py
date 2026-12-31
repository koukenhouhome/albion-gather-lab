"""The rule agent's state machine: find a node, walk to it, gather it, tell it is used up, next
(Issue #89, option A; ADR 0001 decision 3: rules and state machines only).

    seek --click_nearest_node--> approach --gathering--> gather --node_done--> seek
    approach --stuck--> detour (one side, then the other) --> approach (click the target again)
    approach/detour --detour_failed / gather_never_started--> give_up --> seek
    seek: no clickable live node for `no_nodes_s` and `no_nodes_frames` --> one step aside, look
          again as long --> hand_back, finished; in a run with a time limit it waits there instead
    seek, in such a run: the time is up, the bag is full, or no node was used up for `empty_s`
          --> hand_back, finished
    seek: the game already gathering (after a wait, or on its own) --> gather, without a click

Checked before anything else: `max_refused_clicks` clicks in a row refused by the input layer
--> hand_back (`input_refused`), so a refusal that does not go away (the game stuck behind
another window) does not make the agent click four times a second for ever.

Checked first on every step, in this order, whatever the mode:

1. the transition watchdog (`agl_agent.watchdog`, 30 s, decision 1) --> hand_back;
2. the login or character select screen (the connection dropped) --> hand_back at once;
3. a transition (unknown, loading, no picture) --> wait, sending nothing, until it settles.
   While the agent holds the lease the workbench's guard still takes it away after about 1 s
   without a new frame (`guard_blind`, fail closed, ADR 0012 decision 3), so only transitions
   that keep delivering frames (the reconnect dim, loading, a black screen) are waited out; a
   minimized window or a stalled capture ends the run with a hand-back (#89 review);
4. `engaged` (a target plate) or `occluded` (a panel the agent did not open) --> hand_back;
5. `channeling` (a cast that is not gathering) --> wait, up to `channeling_timeout_s`.

Every decision is a `Click` (input) or a `Note` (wait, node_done, give_up, hand_back) whose
reason starts with the rule's name (ADR 0012 decision 6). A step yields decisions only when the
machine changes course, not on every frame.

"Stuck" (criterion 6) is judged across frames here, not in the single-frame state tree: after a
click the picture has not panned for `stuck_s` (the character is not walking), the target is not
yet within reach, and gathering has not started. Since the target is kept as a world place, "the
distance to the target did not shrink" is the same signal as "the picture did not pan".

Which side to go round first (Issue #113): the side that led round here before in this run; else
the one whose detour point looks more like the ground the character came over; else, when they look
about the same or cannot be judged, the left. It is an order only: each side is tried once. The
step aside before handing back is for nodes the character's own name plate hides.

At the end of a way of the obstacle map the character may stand right before its target and hide it
(Issue #184). The remembered place is not exact enough to click then: beside a rock the click lands
on the rock. So it steps off first, once for each way, and clicks the node where it is seen.
With the map it does the same when it stands still beside a target it clicked and does not see it
(Issue #188): waiting out `reach_grace_s` brings nothing. A target that is in sight but partly
behind the character is stepped off as well once a click on it was refused (Issue #218): what the
character carries moves in front of it, so the picture there never stands still. And
when the way ends with the target just outside the area it may click, it walks closer first instead
of giving up.
When the target is in sight close by before the way ends, it clicks the target at once (Issue #195):
the last places of the way often lie at its foot, where a click does not walk.

The way is worked out once, but the character does not stop exactly where it was meant to. When the
next place then shows on the character itself, or the click on it was refused, the way is worked out
anew from where the character stands (Issue #199). A click is mostly refused because something
moves there: the new way keeps off that place, as clicking an animal attacks it. An animal that
stands still is told by the pointer before the click (Issue #201), which then counts as refused; the
ways after that keep off every place refused on the way to this target.

A run with a time limit (Issue #218) gathers on the same spot until the limit. Used nodes come back
where they were, mostly within a few minutes, so with none in view it stands still and looks. After
`revisit_wait_s` it walks to where a node was used up a while ago and which it does not see clearly
from here, out of the picture or behind the character, the one not seen for the longest first; at
once to a live one that is in the picture where it may not click (Issue #222). It clicks no node
while it walks: the picture moves then, and the input layer refuses the click. The three ends are
checked only where a new node would be begun: the one under way is brought to its end first.
With no used node to go to either, it walks from place to place around where the run began, never
farther than `search_radius_px`, and stops after each stretch to look (Issue #227). Used nodes it
sees on the way are remembered too. A run with a time limit ends when the map has changed.

The machine is plain logic over the snapshots, node observations, picture shifts and ground
likenesses the caller passes in, with the snapshots' monotonic clock; it sends nothing
(`agl_agent.policy.loop` does, through the workbench). It does not look at pixels either:
`ground_query` says which places it wants judged, `agl_agent.policy.ground` judges them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

from agl_agent.click_area import CLICK_AREA, MINIMAP, clickable
from agl_agent.motion import Odometer, Shift, WorldPoint
from agl_agent.node_done import (
    LIVE_LABELS,
    NodeDone,
    NodeDoneParams,
    NodeDoneTracker,
    Phase,
    RoundEnded,
)
from agl_agent.policy.blacklist import Blacklist
from agl_agent.policy.fight import Errand
from agl_agent.policy.ground import GroundQuery, around
from agl_agent.policy.search import Lookout, Lookouts
from agl_agent.policy.used_nodes import UsedNode, UsedNodes
from agl_agent.state import (
    CHANNELING,
    CHARACTER_SELECT,
    CLIENT_LAYER,
    COMBAT_LAYER,
    ENGAGED,
    FIGHTING,
    GAME_LAYER,
    GATHERING,
    LOGIN,
    OCCLUDED,
    OPERABLE,
    SELECTED,
)
from agl_agent.state.screen import TARGET_PLATE
from agl_agent.terrain.relief import CHARACTER_AREA
from agl_agent.watchdog import DEFAULT_TIMEOUT_S, TransitionWatchdog, transition_cause
from agl_contracts import (
    ClientPoint,
    DecisionKind,
    DetectedNode,
    FrameRef,
    NodeObservations,
    StateSnapshot,
    Timestamp,
)


class Rule(StrEnum):
    """The rules' names, which the decision records carry as the start of their reason."""

    CLICK_NEAREST_NODE = "click_nearest_node"
    CONFIRM_NO_NODES = "confirm_no_nodes"
    STEP_ASIDE = "step_aside"
    NO_NODES_IN_VIEW = "no_nodes_in_view"
    WAIT_REGROWTH = "wait_regrowth"
    REVISIT_NODE = "revisit_node"
    SEARCH_NODES = "search_nodes"
    LEFT_MAP = "left_map"
    TIME_UP = "time_up"
    BAG_FULL = "bag_full"
    NOTHING_GATHERED = "nothing_gathered"
    WAIT_GATHERING = "wait_gathering"
    NODE_DONE = "node_done"
    DETOUR_LEFT = "detour_left"
    DETOUR_RIGHT = "detour_right"
    DETOUR_ROUTE = "detour_route"
    STEP_OFF_TARGET = "step_off_target"
    WALK_CLOSER = "walk_closer"
    CLICK_BESIDE_WAY = "click_beside_way"
    LOOK_FIRST = "look_first"
    """Written by whoever clicks for the machine, before a click on the ground (Issue #201)."""
    CLICK_AFTER_DETOUR = "click_after_detour"
    DETOUR_FAILED = "detour_failed"
    GATHER_NEVER_STARTED = "gather_never_started"
    TARGET_OFF_SCREEN = "target_off_screen"
    TOO_MANY_GIVE_UPS = "too_many_give_ups"
    GATHER_TOO_LONG = "gather_too_long"
    WAIT_TRANSITION = "wait_transition"
    WAIT_CHANNELING = "wait_channeling"
    CHANNELING_TOO_LONG = "channeling_too_long"
    DROPPED_TO_LOGIN = "dropped_to_login"
    ENGAGED = "engaged"
    OCCLUDED = "occluded"
    MOUNTED_BY_MISTAKE = "mounted_by_mistake"
    TRANSITION_WATCHDOG = "transition_watchdog"
    INPUT_REFUSED = "input_refused"


UNDERFOOT: Final = ((-100, 50), (0, 120), (100, 50))
"""Ground at the character's feet, as offsets from its client position: left, below and right,
clear of the character and of the name plate above it."""
ASIDE: Final = (("down", 90), ("down-left", 135), ("down-right", 45), ("left", 180), ("right", 0))
"""Ways to step aside (degrees, clockwise on screen from the right), the first being the default.
None goes up: the name plate is above the character, so what it hides is there, and walking up
would only put the character itself over it."""


IN_VIEW: Final = (60, 50, 1860, 930)
"""Where in the picture the detector finds a node: more than `CLICK_AREA`, less than all of it."""
TURNS: Final = (0.0, 45.0, -45.0)
"""Degrees off the straight way to a used node, one after the other: something stopped it before."""
SIDEWAYS: Final = (180.0, 0.0, 90.0)
"""And the ways off a used node behind the character: left, right, down."""


@dataclass(frozen=True, slots=True)
class GatherParams:
    """The rules' settings. Defaults are first guesses from #88's recordings, to be tuned by #91."""

    node_done: NodeDoneParams = field(default_factory=NodeDoneParams)
    """The node-done tracker's settings; its `player` is the character's client position."""
    min_node_confidence: float = 0.5
    """Live nodes below this are not picked as targets (the detector reports down to 0.25)."""
    no_nodes_s: float = 3.0
    no_nodes_frames: int = 3
    """No clickable live node for this long and this many frames: hand back (decision 3)."""
    empty_s: float = 300.0
    """In a run with a time limit: no node used up for this long, hand back (Issue #218)."""
    revisit_wait_s: float = 10.0
    """Waiting for nodes to come back: stand still this long, then go and look at a used one that
    is not in clear view (Issue #222)."""
    revisit_age_s: float = 60.0
    """But only this long after it was used up and last seen."""
    revisit_short_px: float = 300.0
    """Stop about this far before the place: it is then in clear view. In the game the character
    went on for up to 75 px more than the click was away, and with 200 it once stood on the node."""
    revisit_rest_s: float = 120.0
    """A place not reached after every one of `TURNS` is left alone for this long."""
    search_radius_px: float = 1500.0
    """With no used node to go to either, look for others at most this far from where the run began
    (user, 2026-12-31); 0: do not (Issue #227)."""
    search_step_px: float = 400.0
    """Walk about this far at a time, then stand still and look."""
    search_look_s: float = 1.0
    """For at least this long."""
    search_near_px: float = 250.0
    """This close to a place to look from, it has been looked from."""
    search_again_s: float = 180.0
    """Go to the same place again after this long: nodes come back within minutes."""
    map_left_s: float = 1.0
    """Another map's name read for this long: the character has left the one it began on."""
    used_radius_px: float = 100.0
    """Two used nodes this close are the same one, remembered a little differently."""
    full_weight: int = 100
    """In such a run: carrying this many per cent, begin no other node. Gathering went on up to 115
    once; what comes above that is not known."""
    weight_stale_s: float = 30.0
    """A weight read longer ago than this counts as unknown: a panel may cover it."""
    move_px: float = 2.0
    """A shift between two frames longer than this means the character is walking."""
    stuck_s: float = 1.5
    """No walking for this long after a click, gathering not started: stuck (criterion 6)."""
    reach_px: float = 140.0
    """A target this close to the character is within reach: gathered nodes sit 76-124 px from
    the character (docs/game/gathering.md)."""
    reach_grace_s: float = 4.0
    """Within reach, wait this long for the cast bar before calling it stuck."""
    detour_offset_px: float = 150.0
    """How far the detour point lies off the line from the character to the target (criterion
    7): at the line's middle, perpendicular to it."""
    detour_ahead_px: float = 200.0
    """The detour point lies at most this far along the way: the middle of a long way is so far off
    that the walk to it runs into the same obstacle (#171)."""
    detour_max_s: float = 6.0
    """The walk to a detour point takes at most this long, then the target is clicked again: with
    every try counted, that bounds the time spent on one target (#171)."""
    side_margin: float = 0.05
    """The two detour points' likenesses to the ground must differ by more than this to decide
    which side comes first; otherwise the left does (#113)."""
    came_from_px: float = 150.0
    """How far behind the character (away from the target) the ground is taken from to compare
    the detour points with: the character came over it. Not right at its feet, which touch the
    obstacle when it is stuck (docs/trials/2026-12-25-ground-likeness.md)."""
    feet_px: float = 30.0
    """How far the feet are below `player`."""
    way_round_px: float = 150.0
    """Stuck this close to where it was stuck before: the side that led round then comes first.
    The two detour points are twice this apart, so it cannot take one side for the other."""
    step_aside_px: float = 150.0
    """How far to step aside before handing back, and off a target the character hides: more than
    the name plate is wide or high."""
    detour_settle_s: float = 0.75
    """After walking towards a detour point, this long without walking means it got there (or
    as far as it could)."""
    rematch_px: float = 80.0
    """When clicking a target again, a live node this close to where it should be is taken as
    the target (correcting drift of the world position)."""
    rematch_far_px: float = 200.0
    """With none that close, the only live node this near is the target: after a long walk
    the remembered place was 113 px off with the node in plain view (#179)."""
    way_reach_px: float = 45.0
    """This close to a place of the way, go on to the next one."""
    way_short: float = 0.5
    """Stopped before this share of the walk to a place of the way: something is in the way there,
    ask for another one. A share, because far places are a third off on `Odometer`'s flat world."""
    way_still_s: float = 0.4
    """There, stand still this long before the next click."""
    way_beside_px: float = 160.0
    """Standing on the way with the target in sight this close, click it instead of the next place
    (#195): gathering starts 70-133 px from the node, and at 148 px the next place did not walk."""
    way_off_stuck_px: float = 80.0
    """But not this close to where it was first stuck: the target was clicked from there."""
    max_routes: int = 4
    """Ways from the obstacle map to try for one target before the two sides (#180). There are none
    unless the loop was started with the map."""
    hidden_s: float = 1.5
    """With the obstacle map: standing still this long beside the target without seeing it, the
    character hides it, and steps off it (#188)."""
    max_closer: int = 2
    """With the obstacle map: walk closer to a target outside `CLICK_AREA` this many times."""
    max_give_ups: int = 3
    """This many targets given up in a row: hand back (criterion 7)."""
    blacklist_ttl_s: float = 300.0
    blacklist_radius_px: float = 60.0
    watchdog_timeout_s: float = DEFAULT_TIMEOUT_S
    channeling_timeout_s: float = DEFAULT_TIMEOUT_S
    round_grace_s: float = 1.0
    """After a round ends on a node that is not used up, wait this long for the game to go on
    gathering by itself before clicking it again."""
    undecided_s: float = 3.0
    """The cast bar gone this long without the tracker saying anything (the picture moved and the
    gathered node cannot be told, #106): look for the next node instead of waiting on."""
    gather_timeout_s: float = 120.0
    occupied_s: float = 2.0
    """A node is left alone for this long when an animal stood where it was to be clicked (#203).
    Shorter than `no_nodes_s`, so that waiting for it is not taken for an empty view."""
    max_occupied: int = 5
    """After this many such clicks on a node it is given up."""
    max_refused_clicks: int = 3
    """This many clicks in a row refused by the input layer (the game behind, the picture
    changed, ...): hand back instead of trying again for ever."""
    """One node taking longer than this is not normal: hand back."""

    def __post_init__(self) -> None:
        positive = (
            self.no_nodes_s,
            self.empty_s,
            self.weight_stale_s,
            self.revisit_wait_s,
            self.revisit_age_s,
            self.revisit_short_px,
            self.revisit_rest_s,
            self.search_step_px,
            self.search_look_s,
            self.search_near_px,
            self.search_again_s,
            self.map_left_s,
            self.used_radius_px,
            self.stuck_s,
            self.reach_px,
            self.reach_grace_s,
            self.detour_offset_px,
            self.detour_ahead_px,
            self.detour_max_s,
            self.detour_settle_s,
            self.came_from_px,
            self.way_round_px,
            self.rematch_far_px,
            self.way_beside_px,
            self.way_off_stuck_px,
            self.step_aside_px,
            self.blacklist_ttl_s,
            self.blacklist_radius_px,
            self.watchdog_timeout_s,
            self.channeling_timeout_s,
            self.gather_timeout_s,
            self.undecided_s,
            self.hidden_s,
            self.occupied_s,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("times and distances must be positive")
        if self.search_radius_px < 0:
            raise ValueError("the search radius must not be negative")
        if self.side_margin < 0:
            raise ValueError("the side margin must not be negative")
        counts = (
            self.no_nodes_frames,
            self.full_weight,
            self.max_give_ups,
            self.max_refused_clicks,
            self.max_occupied,
        )
        if any(count < 1 for count in counts):
            raise ValueError("counts and the full weight must be at least 1")

    @property
    def player(self) -> ClientPoint:
        return self.node_done.player


@dataclass(frozen=True, slots=True)
class Click:
    """Send a left click at `at` (client pixels)."""

    at: ClientPoint
    decision: str
    reason: str
    expect: str
    ground: bool = True
    """Whether it is meant for the ground, to walk there, and not for a node."""
    bare: bool = False
    """Nothing to gather may lie there: a walk to look for tin is not one to cotton or wood."""


@dataclass(frozen=True, slots=True)
class Note:
    """A decision that sends no input."""

    kind: DecisionKind
    decision: str
    reason: str
    frames: tuple[FrameRef, ...] = ()
    expect: str | None = None


type Decision = Click | Note


@dataclass(frozen=True, slots=True)
class Step:
    """What one step decided: at most one click, always last; `finish` ends the run."""

    decisions: tuple[Decision, ...] = ()
    finish: bool = False


@dataclass(frozen=True, slots=True)
class Sight:
    """What the agent sees at one step."""

    snapshot: StateSnapshot
    nodes: NodeObservations | None
    """The nodes in the snapshot's frame; None without a picture."""
    new_frame: bool
    """Whether the snapshot's frame is newer than the last step's."""
    shift: Shift | None = None
    """How far the picture moved since the last frame with a picture; None if unknown."""
    ground: Mapping[ClientPoint, float] = field(default_factory=dict[ClientPoint, float])
    """How much the places `GatherMachine.ground_query` asked for look like ground (0 to 1); a
    place that could not be judged is not in it."""
    mounted: bool = False
    """Whether the skill bar shows the character on a mount."""
    route: tuple[ClientPoint, ...] = ()
    """The way round to `GatherMachine.route_query`'s goal by the obstacle map (#180), if any."""
    route_note: str = ""
    with_map: bool = False
    """Whether the run uses the obstacle map at all."""
    weight: int | None = None
    """The per cent of what the character can carry, as read on this frame."""
    zone: str | None = None
    """The name of the map the character is on; None when it is not known."""


@dataclass(frozen=True, slots=True)
class RouteQuery:
    """A way round that may be needed at this step (client pixels)."""

    goal: ClientPoint
    towards: ClientPoint | None
    """What the character walked towards when something stopped it, which the map should learn;
    None when it may just have arrived."""
    avoid: tuple[ClientPoint, ...] = ()
    """Where clicks were refused, most likely because something is there: keep off them."""


class Side(StrEnum):
    """A side of the way to the target, facing it."""

    LEFT = "left"
    RIGHT = "right"


class Mode(StrEnum):
    SEEK = "seek"
    APPROACH = "approach"
    DETOUR = "detour"
    GATHER = "gather"
    WAIT = "wait"
    FINISHED = "finished"


@dataclass(slots=True)
class _Target:
    place: WorldPoint
    detours: int = 0
    """Detours tried so far: 0, 1 or 2 (one a side)."""
    routes: int = 0
    """Ways of the obstacle map tried so far."""
    way: list[WorldPoint] = field(default_factory=list[WorldPoint])
    """The rest of the obstacle map's way after `waypoint`."""
    on_way: bool = False
    """Whether `waypoint` is a place of the obstacle map's way."""
    way_again: bool = False
    """After a refused click of the way, the way may be tried once more."""
    keep_off: list[WorldPoint] = field(default_factory=list[WorldPoint])
    """Places of the ways to this target whose click was refused, off the character."""
    renewed: int = 0
    """How often the way was worked out anew from where the character stood, without being stuck."""
    stepped_off: bool = False
    """Whether it stepped off the target at the end of this way, or before the first one."""
    beside: bool = False
    """Whether it was clicked from beside it before the way ended: only once for a target."""
    closer: int = 0
    """How often it walked closer because the target was outside the area to click."""
    order: tuple[Side, Side] | None = None
    """The sides in the order to try them; None until it is stuck for the first time."""
    order_why: str = ""
    stuck_at: WorldPoint | None = None
    """Where the character was stuck for the first time on the way to this target."""
    waypoint: WorldPoint | None = None
    """The last detour point clicked on the way to this target."""


@dataclass(frozen=True, slots=True)
class _WayRound:
    """A detour that led on to gathering, for the next time the character is stuck there. It keeps
    the detour point, not "left" or "right", which swap when coming from the other side."""

    stuck_at: WorldPoint
    waypoint: WorldPoint


@dataclass(slots=True)
class _Leg:
    """One walk after a click."""

    clicked_ns: int
    last_move_ns: int
    start: WorldPoint
    moved: bool = False
    refused: bool = False
    """The click was not sent, so not walking says nothing about what stands there."""


class GatherMachine:
    """The rules, one step per look at the game. Not thread safe: one loop owns it."""

    def __init__(
        self,
        started: Timestamp,
        params: GatherParams | None = None,
        *,
        run_s: float | None = None,
    ) -> None:
        """`run_s`: go on gathering here for this long (Issue #218); without it the run ends when
        no node is in view."""
        if run_s is not None and run_s <= 0:
            raise ValueError("a run's time must be positive")
        self.params = params or GatherParams()
        self._run_s = run_s
        self._started_ns = self._done_ns = self._now_ns = started.monotonic_ns
        """When the run began, when it last used up a node, and when it last looked."""
        self._regrowth = False
        """Whether it stands still until a node comes back."""
        self._used = UsedNodes(self.params.revisit_age_s, self.params.used_radius_px)
        self._going: UsedNode | None = None
        """The used node it walks to, to look at it."""
        self._going_away = 0.0
        """How far that was when the last walk to it began."""
        self._lookouts = Lookouts(
            WorldPoint(0.0, 0.0),
            self.params.search_radius_px,
            self.params.search_near_px,
            self.params.search_again_s,
        )
        self._searching = False
        """Whether it goes from place to place to find nodes."""
        self._lookout: Lookout | None = None
        """The place it walks to, to look from there."""
        self._lookout_away = 0.0
        """How far that was when the last walk to it began."""
        self._zone: str | None = None
        """The map the run began on."""
        self._elsewhere_ns: int | None = None
        """Since when another map's name is read."""
        self._moved_ns = self._rests_ns = started.monotonic_ns
        """When the picture last moved, and since when it waits without having walked."""
        self._stood_ns = started.monotonic_ns
        """When the picture was last seen at rest."""
        self._moving = False
        """Whether the picture moved at this very look."""
        self._compared = False
        """Whether there was a frame before: the first one says nothing about movement."""
        self._weight_read: int | None = None
        self._weight: tuple[int, int] | None = None
        """(per cent, when) of the last weight two looks in a row agreed on."""
        self.ended: str | None = None
        """The reason of the hand-back that ended the run."""
        self._watchdog = TransitionWatchdog(started, self.params.watchdog_timeout_s)
        self._odometer = Odometer(self.params.player)
        self._blacklist = Blacklist(self.params.blacklist_ttl_s, self.params.blacklist_radius_px)
        self._mode = Mode.SEEK
        self._target: _Target | None = None
        self._leg: _Leg | None = None
        self._tracker: NodeDoneTracker | None = None
        self._give_ups = 0
        self._empty: tuple[int, int] | None = None
        """(since, frames) of the current run without a clickable live node."""
        self._waiting: tuple[str, int] | None = None
        """(what, since) while waiting for a transition or a cast to end."""
        self._gather_ns: int | None = None
        self._round_ended_ns: int | None = None
        self._bar_gone_ns: int | None = None
        self.nodes_done = 0
        self._refused = 0
        """Clicks refused in a row by the input layer."""
        self._ways_round: list[_WayRound] = []
        """In this run, the oldest first."""
        self._stepped_aside = False
        """Whether the step aside was taken since the last node was clicked."""
        self._click_refused = False
        """The last click of a detour was refused: go on with the next try, not from the start."""
        self._place_taken = False
        """Whether that was because something stands there (#201)."""
        self._occupied: list[WorldPoint] = []
        """Nodes not clicked because something stood there, once for each time (#203)."""
        self._occupied_too_often = False
        """The target node is one of them, `max_occupied` times: give it up at the next step."""
        self._with_map = False
        """Whether the run uses the obstacle map, as the last look said."""
        self._detoured_on_foot = False
        """A detour was clicked on foot since the last gathering: being on a mount now means the
        click hit one."""

    @property
    def mode(self) -> Mode:
        return self._mode

    @property
    def waits_for_regrowth(self) -> bool:
        """It stands still until a node comes back: not while it looks for others."""
        return self._regrowth and not self._searching and self._mode is Mode.SEEK

    @property
    def weight(self) -> int | None:
        """The per cent of what the character can carry; None when it was not read lately."""
        if self._weight is None:
            return None
        weight, at = self._weight
        return weight if self._now_ns - at < self.params.weight_stale_s * 1e9 else None

    @property
    def position(self) -> WorldPoint:
        """The character's world position (`agl_agent.motion`)."""
        return self._odometer.position

    @property
    def errand(self) -> Errand:
        """Where the character is and which node it was after, for `agl_agent.policy.fight` (#139);
        still there after a hand-back."""
        return Errand(self.position, None if self._target is None else self._target.place)

    @property
    def blacklist(self) -> Blacklist:
        return self._blacklist

    def click_failed(self, *, taken: bool = False, node: bool = False) -> None:
        """The last click was refused: look again (`max_refused_clicks` times in a row). A first
        click is forgotten. Once a detour was tried the target stays, with the sides tried: starting
        afresh would try the same side again and again (#171).

        `taken`: the input layer works, but something stands there (#201). On the way round a target
        that does not count towards `max_refused_clicks`: the ways and sides to try are counted.

        `node`: the click was meant for the target node. When something stands there, the node is
        left alone for a moment and any other one is taken (#203)."""
        target = self._target
        if taken and node and target is not None and self._leg is not None:
            self._leave_for_now(target.place, self._leg.clicked_ns)
            return
        if target is None and self._going is not None:  # it was the walk to a used node
            self._going.rest_until_ns = self._now_ns + round(self.params.revisit_rest_s * 1e9)
            self._going.tries = 0
            self._going, self._rests_ns = None, self._now_ns
            self._refused += not taken
            return
        if target is None and self._lookout is not None:  # the next try goes another way
            self._rests_ns = self._now_ns
            self._refused += not taken
            return
        if (
            target is not None
            and (
                target.detours + target.routes > 0
                or target.stepped_off
                or self._stands_before(target)
            )
            and self._mode in (Mode.DETOUR, Mode.APPROACH)
        ):
            self._click_refused = True
            self._place_taken = taken
            if target.on_way and target.waypoint is not None and self._mode is Mode.DETOUR:
                # A step off the target was clicked elsewhere than at `waypoint`.
                if not target.stepped_off and not _on_character(self._client(target.waypoint)):
                    target.keep_off.append(target.waypoint)
                target.way_again = target.way_again or taken
            self._refused += not taken
            return
        self._refused += 1
        if self._target is None:  # it was the step aside: not taken after all
            self._stepped_aside = False
        if self._mode is not Mode.FINISHED:
            self._reset(Mode.SEEK)

    def _stands_before(self, target: _Target) -> bool:
        """With the obstacle map: whether the target it clicks shows on the character, and it has
        not stepped off it yet."""
        return (
            self._with_map
            and self._mode is Mode.APPROACH
            and not target.stepped_off
            and _on_character(self._client(target.place))
        )

    def _leave_for_now(self, place: WorldPoint, now: int) -> None:
        self._occupied.append(place)
        elsewhere = self._occupied_elsewhere(place)
        if len(self._occupied) - len(elsewhere) >= self.params.max_occupied:
            self._occupied = elsewhere  # counted afresh when its time on the blacklist is over
            self._occupied_too_often = True
            return
        self._blacklist.add(place, now, self.params.occupied_s)
        self._reset(Mode.SEEK)

    def _occupied_elsewhere(self, place: WorldPoint) -> list[WorldPoint]:
        radius = self.params.blacklist_radius_px
        return [other for other in self._occupied if other.distance(place) > radius]

    def click_sent(self, at_ns: int | None = None) -> None:
        """The last click went out, at `at_ns` on the monotonic clock. Working out a way takes about
        half a second, in which the character cannot have walked yet: the wait for it to walk starts
        only now (Issue #199)."""
        self._refused = 0
        if at_ns is not None and self._leg is not None:
            self._leg.clicked_ns = max(self._leg.clicked_ns, at_ns)
            self._leg.last_move_ns = max(self._leg.last_move_ns, at_ns)
        if self._target is not None and self._mode is Mode.DETOUR:
            self._target.way_again = True

    def ground_query(self, sight: Sight) -> GroundQuery | None:
        """The places whose likeness to the ground the step on `sight` may ask for, or None.
        Ask before that step, and pass the answers in with it (`Sight.ground`)."""
        odometer = self._odometer
        if sight.new_frame and transition_cause(sight.snapshot) is None:
            odometer = odometer.after(sight.shift)  # where the step will take the character to be
        player, target = self.params.player, self._target
        if self._hides_target(sight, odometer) or (
            self._click_refused and target is not None and self._stands_before(target)
        ):
            underfoot = tuple(ClientPoint(x=player.x + x, y=player.y + y) for x, y in UNDERFOOT)
            return GroundQuery(tuple(self._aside_points().values()), underfoot)
        if self._mode is Mode.APPROACH and target is not None and target.order is None:
            points = self._detour_points(odometer, target.place)
            places = tuple(point for point in points.values() if point is not None)
            return GroundQuery(places, self._came_over(odometer, target.place)) if places else None
        if self._mode is Mode.SEEK and self._empty is not None and not self._stepped_aside:
            underfoot = tuple(ClientPoint(x=player.x + x, y=player.y + y) for x, y in UNDERFOOT)
            return GroundQuery(tuple(self._aside_points().values()), underfoot)
        if self._mode is Mode.DETOUR and target is not None and self._may_step_off(target):
            underfoot = tuple(ClientPoint(x=player.x + x, y=player.y + y) for x, y in UNDERFOOT)
            return GroundQuery(tuple(self._aside_points().values()), underfoot)
        return None

    def route_query(self, sight: Sight) -> RouteQuery | None:
        """The way round that may be needed at this step, while the character stands still. Ask
        before it, and pass the answer in with it (`Sight.route`)."""
        target, leg, now = self._target, self._leg, sight.snapshot.ts.monotonic_ns
        if target is None or leg is None or target.routes >= self.params.max_routes:
            return None
        goal = self._client(target.place)
        keep_off = tuple(map(self._client, target.keep_off))
        if self._mode is Mode.APPROACH and now - leg.last_move_ns >= 1e9:
            there = self.position.distance(target.place) <= self.params.reach_px
            return RouteQuery(goal, None if there else goal, keep_off)
        if self._mode is not Mode.DETOUR or target.waypoint is None:
            return None
        if self._click_refused:
            if not target.on_way or target.stepped_off or not self._may_renew(target):
                return None
            return RouteQuery(goal, None, keep_off)
        if self._fell_short(target, leg, now):
            return RouteQuery(goal, self._client(target.waypoint), keep_off)
        if (
            target.way
            and self._ready_for_next(target, leg, now)
            and self._may_renew(target)
            and _on_character(self._client(target.way[0]))
        ):
            return RouteQuery(goal, None, keep_off)
        return None

    def _may_renew(self, target: _Target) -> bool:
        return target.way_again and target.renewed < self.params.max_routes

    def _client(self, place: WorldPoint) -> ClientPoint:
        x, y = self._odometer.to_client(place)
        return ClientPoint(x=round(x), y=round(y))

    def _fell_short(self, target: _Target, leg: _Leg, now: int) -> bool:
        """Whether something stopped the character early on its walk to a place of the way."""
        if not target.on_way or target.waypoint is None or leg.refused or target.stepped_off:
            return False
        if now - leg.last_move_ns < self.params.detour_settle_s * 1e9:
            return False
        if self.position.distance(target.waypoint) <= self.params.way_reach_px:
            return False
        walked = leg.start.distance(self.position)
        return walked < self.params.way_short * leg.start.distance(target.waypoint)

    # --- one step ----------------------------------------------------------------------------

    def step(self, sight: Sight) -> Step:
        if self._mode is Mode.FINISHED:
            return Step()
        snapshot = sight.snapshot
        now = self._now_ns = snapshot.ts.monotonic_ns
        self._with_map = sight.with_map
        if sight.new_frame:
            if sight.weight is not None and sight.weight == self._weight_read:
                self._weight = (sight.weight, now)
            self._weight_read = sight.weight
        if self._refused >= self.params.max_refused_clicks:
            return self._hand_back(
                Rule.INPUT_REFUSED,
                f"the input layer refused {self._refused} clicks in a row (see the audit log)",
                snapshot,
            )
        if sight.new_frame and transition_cause(snapshot) is None:
            self._odometer.add(sight.shift)
        expiry = self._watchdog.observe(snapshot)
        if expiry is not None:
            record = expiry.hand_back("unused", snapshot)
            return self._finish(
                Note(
                    DecisionKind.HAND_BACK,
                    record.decision,
                    record.reason,
                    record.frames,
                    record.expect,
                )
            )
        client, _ = _layer(snapshot, CLIENT_LAYER)
        if client in (LOGIN, CHARACTER_SELECT):
            return self._hand_back(
                Rule.DROPPED_TO_LOGIN,
                f"the client shows {client}: the connection dropped; logging in is the user's",
                snapshot,
            )
        cause = transition_cause(snapshot)
        if cause is not None:
            return self._wait(
                f"transition:{cause.value}",
                Rule.WAIT_TRANSITION,
                f"the picture is {cause.value}; sending nothing until it settles",
                now,
                snapshot,
            )
        if self._run_s is not None and self._left_map(sight.zone, now):
            return self._hand_back(
                Rule.LEFT_MAP,
                f"the character is on {sight.zone}, the run began on {self._zone}",
                snapshot,
            )
        game, _ = _layer(snapshot, GAME_LAYER)
        if game == ENGAGED:
            return self._hand_back(
                Rule.ENGAGED,
                f"{_engagement(snapshot)}; fighting is out of scope",
                snapshot,
            )
        if game == OCCLUDED:
            return self._hand_back(
                Rule.OCCLUDED, "a panel covers the game and the agent did not open it", snapshot
            )
        if self._detoured_on_foot and sight.mounted:
            return self._hand_back(
                Rule.MOUNTED_BY_MISTAKE,
                "on a mount after a detour that began on foot: the click hit a mount",
                snapshot,
            )
        if game == CHANNELING:
            waiting = self._waiting
            limit = self.params.channeling_timeout_s
            if waiting is not None and waiting[0] == CHANNELING and now - waiting[1] >= limit * 1e9:
                return self._hand_back(
                    Rule.CHANNELING_TOO_LONG,
                    f"a cast that is not gathering lasted {limit:g} s",
                    snapshot,
                )
            return self._wait(
                CHANNELING,
                Rule.WAIT_CHANNELING,
                "a cast that is not gathering is running; input would cut it short",
                now,
                snapshot,
            )
        if self._mode is Mode.WAIT:
            self._waiting = None
            self._reset(Mode.SEEK)  # positions may be stale: look afresh
        self._note_motion(sight, now)
        match self._mode:
            case Mode.SEEK:
                if game == GATHERING:  # after a wait, or the game went on by itself
                    return self._join_gathering(sight, now)
                return self._seek(sight, now)
            case Mode.APPROACH:
                return self._approach(sight, now)
            case Mode.DETOUR:
                if game == GATHERING and self._target is not None and self._target.on_way:
                    # The way led to the node, and its last place lay on it.
                    return self._join_gathering(sight, now)
                return self._detour(sight, now)
            case Mode.GATHER:
                return self._gather(sight, now, game)
            case Mode.WAIT:  # left above as soon as the picture settles
                return Step()

    # --- modes -------------------------------------------------------------------------------

    def world(self, at: ClientPoint) -> WorldPoint:
        """Where that place of the newest picture is."""
        return self._odometer.to_world(at)

    def clickable_nodes(self, nodes: NodeObservations, now: int) -> list[DetectedNode]:
        """The live nodes it would click, the nearest to the character first."""
        player = self.params.player
        return sorted(
            (
                node
                for node in nodes.nodes
                if node.label in LIVE_LABELS
                and node.confidence >= self.params.min_node_confidence
                and clickable(node.box.center.x, node.box.center.y)
                and not self._blacklist.blocks(self._odometer.to_world(node.box.center), now)
            ),
            key=lambda node: _distance(node.box.center, player),
        )

    def enough(self, now: int) -> tuple[Rule, str] | None:
        """Why a run with a time limit begins no other node, or None."""
        if self._run_s is None:
            return None
        lasted = (now - self._started_ns) / 1e9
        weight = self.weight
        if weight is not None and weight >= self.params.full_weight:
            return Rule.BAG_FULL, f"the character carries {weight}% of what it can"
        if lasted >= self._run_s:
            return Rule.TIME_UP, f"the {self._run_s / 60:g} minutes of this run are over"
        if now - self._done_ns >= self.params.empty_s * 1e9:
            return Rule.NOTHING_GATHERED, f"no node used up for {self.params.empty_s:g} s"
        return None

    def _seek(self, sight: Sight, now: int) -> Step:
        enough = self.enough(now)
        if enough is not None:
            return self._hand_back(*enough, sight.snapshot)
        if sight.nodes is None:
            return Step()
        if self._run_s is not None and self._stands(now):
            found = (self._odometer.to_world(node.box.center) for node in sight.nodes.nodes)
            self._used.look(self._in_clear_view, found, now)
            self._lookouts.at(self.position, now)
            if self._searching:
                self._remember(sight.nodes, now)
        if self._run_s is not None and self._walks(now):
            return Step()
        candidates = self.clickable_nodes(sight.nodes, now)
        if not candidates:
            return self._no_nodes(sight, now)
        self._empty = None
        self._stepped_aside = self._regrowth = self._searching = False
        self._going = self._lookout = None
        player = self.params.player
        node = candidates[0]
        centre = node.box.center
        self._target = _Target(self._odometer.to_world(centre))
        return self._click_target(
            centre,
            now,
            "click the nearest tin node",
            f"{Rule.CLICK_NEAREST_NODE}: {node.label} {node.confidence:.2f} at client "
            f"({centre.x}, {centre.y}), {_distance(centre, player):.0f} px from the character, "
            f"of {len(candidates)} clickable live nodes",
        )

    def _remember(self, nodes: NodeObservations, now: int) -> None:
        """The nodes a search sees, to go back to: others' used ones come back as well. Not one it
        has given up, nor one farther from the start than it may look."""
        for node in nodes.nodes:
            place = self._odometer.to_world(node.box.center)
            if (
                node.confidence >= self.params.min_node_confidence
                and self._lookouts.within(place)
                and not self._blacklist.blocks(place, now)
            ):
                self._used.at(place, now)

    def _join_gathering(self, sight: Sight, now: int) -> Step:
        """Gathering is already under way: follow it instead of clicking into it."""
        node = None
        tracker = NodeDoneTracker(now, self.params.node_done)
        if sight.nodes is not None:
            node = tracker.live_node_near(sight.nodes)
        place = self.position if node is None else self._odometer.to_world(node.box.center)
        self._target = _Target(place)
        self._tracker = tracker
        self._feed(sight)
        return self._start_gathering(self._target, now)

    def _no_nodes(self, sight: Sight, now: int) -> Step:
        if (
            self._run_s is not None
            and sight.nodes is not None
            and self._going is None
            and self._live_out_of_reach(sight.nodes) is not None
        ):  # before stepping aside, which may lose it again
            return self._revisit(sight.nodes, now)
        if self._empty is None:
            self._empty = (now, 1 if sight.new_frame else 0)
            return Step(
                (
                    Note(
                        DecisionKind.WAIT,
                        "wait: no clickable live node in view",
                        f"{Rule.CONFIRM_NO_NODES}: no live node at or above "
                        f"{self.params.min_node_confidence:g} outside the blacklist; "
                        f"confirming for {self.params.no_nodes_s:g} s",
                        expect="a node shows up, or the agent stops",
                    ),
                )
            )
        since, frames = self._empty
        if sight.new_frame:
            frames += 1
            self._empty = (since, frames)
        if (now - since) / 1e9 < self.params.no_nodes_s or frames < self.params.no_nodes_frames:
            return Step()
        why = f"no clickable live node for {(now - since) / 1e9:.1f} s and {frames} frames"
        if not self._stepped_aside:
            return self._step_aside(sight, now, why)
        if self._run_s is not None:
            if self._regrowth:
                return self._revisit(sight.nodes, now)
            self._regrowth, self._rests_ns = True, now
            return Step(
                (
                    Note(
                        DecisionKind.WAIT,
                        "wait for a node to come back",
                        f"{Rule.WAIT_REGROWTH}: {why} after stepping aside; standing still for at "
                        f"most {self.params.empty_s:g} s since the last node was used up",
                        expect="a used node comes back where it was",
                    ),
                )
            )
        return self._hand_back(
            Rule.NO_NODES_IN_VIEW,
            f"{why} after stepping aside; exploring is out of scope",
            sight.snapshot,
        )

    def _stands(self, now: int) -> bool:
        return now - self._moved_ns >= self.params.detour_settle_s * 1e9

    def _walks(self, now: int) -> bool:
        """Whether the picture moves right now. A shift that stays unknown for longer than a walk
        takes says nothing."""
        return self._moving and now - self._stood_ns < self.params.detour_max_s * 1e9

    def _in_clear_view(self, place: WorldPoint) -> bool:
        """Whether a node there would be seen, even if the place is a little off."""
        at = self._client(place)
        x1, y1, x2, y2 = IN_VIEW
        if not (x1 <= at.x <= x2 and y1 <= at.y <= y2) or _on_character(at):
            return False
        mx1, my1, mx2, my2 = MINIMAP
        return not (mx1 <= at.x <= mx2 and my1 <= at.y <= my2)

    def _live_out_of_reach(self, nodes: NodeObservations) -> UsedNode | None:
        """The nearest live node in the picture where the agent may not click."""
        player = self.params.player
        live = [
            node.box.center
            for node in nodes.nodes
            if node.label in LIVE_LABELS
            and node.confidence >= self.params.min_node_confidence
            and not clickable(node.box.center.x, node.box.center.y)
        ]
        due = [
            self._odometer.to_world(at) for at in sorted(live, key=lambda c: _distance(c, player))
        ]
        for place in due:
            if self._blacklist.blocks(place, self._now_ns):
                continue  # given up
            node = self._used.at(place, self._now_ns)
            if self._now_ns >= node.rest_until_ns:
                return node
        return None

    def _revisit(self, nodes: NodeObservations | None, now: int) -> Step:
        """While it waits: walk to where a used node may be back, unless one is in view."""
        if nodes is None or not self._stands(now):
            return Step()
        going, wait_s = self._going, self.params.revisit_wait_s
        beyond = None if going is not None else self._live_out_of_reach(nodes)
        if beyond is not None:
            wait_s = 0.0
        if going is not None:
            if going.seen_ns >= self._rests_ns:  # `UsedNodes.look` saw it from where it stands now
                self._going, self._rests_ns = None, now
                return Step()
            wait_s = self.params.stuck_s  # not there yet: go on
        elif beyond is None and self._searching:
            wait_s = self.params.search_look_s
            if now - self._moved_ns < wait_s * 1e9:
                return Step()
        if now - self._rests_ns < wait_s * 1e9:
            return Step()
        node = going or beyond or self._used.next(now)
        if node is None:
            return self._search(nodes, now)
        self._searching, self._lookout = False, None
        away = self.position.distance(node.place)
        if going is not None and away < self._going_away - self.params.used_radius_px:
            node.tries = 0  # it came nearer, so nothing is in the way: a long walk takes several
        point = self._towards(node, nodes)
        if point is None:
            node.rest_until_ns = now + round(self.params.revisit_rest_s * 1e9)
            node.tries = 0
            self._going, self._rests_ns = None, now
            return Step()
        node.tries += 1
        self._going, self._going_away, self._rests_ns = node, away, now
        return Step(
            (
                Click(
                    point,
                    "walk to where a node was used up",
                    f"{Rule.REVISIT_NODE}: no clickable live node; the one at {node.place}, "
                    f"{away:.0f} px away, was used up {(now - node.done_ns) / 1e9:.0f} s ago and "
                    f"not seen for {(now - node.seen_ns) / 1e9:.0f} s; walk {node.tries}",
                    "the place comes into view, with a live node or without",
                ),
            )
        )

    def _search(self, nodes: NodeObservations, now: int) -> Step:
        """No node to go to: walk on to where it has not looked yet."""
        here, player = self.position, self.params.player
        lookout = self._lookout
        if lookout is None or self._lookouts.is_at(lookout, here):
            lookout = self._lookouts.next(here, now)
        self._searching = lookout is not None
        if lookout is None:
            self._lookout = None
            return Step()
        away = here.distance(lookout.place)
        if lookout is self._lookout and away < self._lookout_away - self.params.used_radius_px:
            lookout.tries = 0  # it came nearer, so nothing is in the way
        at = self._client(lookout.place)
        there = [seen.box.center for seen in nodes.nodes]
        point = None
        while point is None and lookout.tries < len(TURNS):
            angle = math.atan2(at.y - player.y, at.x - player.x)
            angle += math.radians(TURNS[lookout.tries])
            length = min(away, self.params.search_step_px)
            point = self._open_ground(angle, length, there, within=True)
            lookout.tries += 1
        self._rests_ns = now
        if point is None:
            lookout.rest_until_ns = now + round(self.params.revisit_rest_s * 1e9)
            lookout.tries = 0
            self._lookout = None
            return Step()
        self._lookout, self._lookout_away = lookout, away
        return Step(
            (
                Click(
                    point,
                    "walk on to look for nodes",
                    f"{Rule.SEARCH_NODES}: no clickable live node and no used one to go to; "
                    f"towards {lookout.place}, {away:.0f} px away, from {here}; "
                    f"walk {lookout.tries}",
                    "a node comes into view, live or used up",
                    bare=True,
                ),
            )
        )

    def _open_ground(
        self, angle: float, length: float, there: list[ClientPoint], *, within: bool = False
    ) -> ClientPoint | None:
        """The farthest place that way, up to `length`, where a click walks and hits no node;
        `within`: and that is not too far from where the run began."""
        player = self.params.player
        while length >= self.params.step_aside_px:
            point = around((player.x, player.y), angle, length)
            if (
                clickable(point.x, point.y)
                and not _on_character(point)
                and all(_distance(point, other) > self.params.rematch_px for other in there)
                and (
                    not within
                    or self._lookouts.allowed(self._odometer.to_world(point), self.position)
                )
            ):
                return point
            length -= 50
        return None

    def _left_map(self, zone: str | None, now: int) -> bool:
        if zone is None:
            self._elsewhere_ns = None  # two wrong readings far apart are not one long one
            return False
        if self._zone is None:
            self._zone = zone
        if zone == self._zone:
            self._elsewhere_ns = None
            return False
        if self._elsewhere_ns is None:
            self._elsewhere_ns = now
        return now - self._elsewhere_ns >= self.params.map_left_s * 1e9

    def _towards(self, node: UsedNode, nodes: NodeObservations) -> ClientPoint | None:
        """Where to click to see `node`'s place clearly; None after every way was tried."""
        player, at = self.params.player, self._client(node.place)
        away = math.hypot(at.x - player.x, at.y - player.y)
        behind = away < self.params.step_aside_px  # the character itself is before it
        ways = SIDEWAYS if behind else TURNS
        there = [seen.box.center for seen in nodes.nodes]
        for turn in ways[node.tries :]:
            if behind:
                angle, length = math.radians(turn), self.params.step_aside_px
            else:
                angle = math.atan2(at.y - player.y, at.x - player.x) + math.radians(turn)
                length = max(away - self.params.revisit_short_px, self.params.step_aside_px)
            point = self._open_ground(angle, length, there)
            if point is not None:
                return point
            node.tries += 1  # nothing to click that way
        return None

    def _step_aside(self, sight: Sight, now: int, why: str) -> Step:
        """Walk a little, once, and look again: the name plate may hide a node (#113)."""
        self._stepped_aside = True
        self._empty = (now, 0)
        points = self._aside_points()
        way, seen = _most_like_ground(points, sight.ground)
        return Step(
            (
                Click(
                    points[way],
                    "step aside to look behind the name plate",
                    f"{Rule.STEP_ASIDE}: {why}; the character's name plate may hide one; "
                    f"{self.params.step_aside_px:g} px {way}; likeness to the ground at the "
                    f"feet: {seen}",
                    "a node the name plate hid shows up, or the agent stops",
                ),
            )
        )

    def _aside_points(self) -> dict[str, ClientPoint]:
        player, distance = self.params.player, self.params.step_aside_px
        at = (player.x, player.y)
        return {way: around(at, math.radians(degrees), distance) for way, degrees in ASIDE}

    def _approach(self, sight: Sight, now: int) -> Step:
        target, leg, tracker = self._target, self._leg, self._tracker
        assert target is not None
        assert leg is not None
        assert tracker is not None
        if self._occupied_too_often:
            return self._give_up(
                Rule.GATHER_NEVER_STARTED,
                f"{self.params.max_occupied} times the pointer showed something else than the node "
                "where it was to be clicked (see the audit log)",
                sight,
                now,
            )
        if self._click_refused:
            self._click_refused = False
            if sight.nodes is not None and self._stands_before(target):
                step = self._step_off(
                    target, sight, now, "the click on it was refused", "partly behind the character"
                )
                if step is not None:
                    return step
            return self._click_again(
                sight, now, f"{Rule.CLICK_AFTER_DETOUR}: the last click was refused"
            )
        self._feed(sight)
        if tracker.phase in (Phase.GATHERING, Phase.SETTLING):
            return self._start_gathering(target, now)
        if tracker.phase is Phase.GAVE_UP:
            return self._give_up(
                Rule.GATHER_NEVER_STARTED,
                f"gathering did not start within {tracker.params.start_timeout_s:g} s of the click",
                sight,
                now,
            )
        if self._hides_target(sight, self._odometer):
            step = self._step_off(
                target,
                sight,
                now,
                f"no walking for {(now - leg.last_move_ns) / 1e9:.1f} s and no cast bar",
            )
            if step is not None:
                return step
        distance = self._odometer.position.distance(target.place)
        grace = (
            self.params.reach_grace_s if distance <= self.params.reach_px else self.params.stuck_s
        )
        if now - leg.last_move_ns < grace * 1e9:
            return Step()
        why = (
            f"no walking for {(now - leg.last_move_ns) / 1e9:.1f} s, the target "
            f"{distance:.0f} px away, no cast bar"
        )
        return self._detour_or_give_up(sight, now, why)

    def _detour(self, sight: Sight, now: int) -> Step:
        target, leg = self._target, self._leg
        assert target is not None
        assert leg is not None
        if self._click_refused:  # that side is used up: the other one, or give up
            self._click_refused = False
            if target.on_way and target.stepped_off:
                return self._click_again(
                    sight, now, f"{Rule.CLICK_AFTER_DETOUR}: the step off the target was refused"
                )
            if target.waypoint is not None and target.way_again:
                target.way_again = False
                if sight.route:
                    return self._renew_way(target, sight, now, "the last click was refused")
                if not sight.route_note and not self._place_taken:
                    # The map was not asked: once more, with a newer picture.
                    leg.refused = True
                    target.way.insert(0, target.waypoint)
                    return self._along_the_way(target, leg, sight, now) or Step()
            target.way.clear()
            return self._detour_or_give_up(sight, now, "the click on the detour point was refused")
        step = self._click_beside_way(target, leg, sight, now)
        if step is not None:
            return step
        if self._fell_short(target, leg, now):
            walked = leg.start.distance(self.position)
            target.way.clear()
            return self._detour_or_give_up(
                sight, now, f"stopped after {walked:.0f} px of the walk to a place of the way"
            )
        step = self._along_the_way(target, leg, sight, now)
        if step is not None:
            return step
        idle_s = (now - leg.last_move_ns) / 1e9
        settled = idle_s >= (self.params.detour_settle_s if leg.moved else self.params.stuck_s)
        if not settled and now - leg.clicked_ns < self.params.detour_max_s * 1e9:
            return Step()
        step = self._step_off_target(target, sight, now)
        if step is not None:
            return step
        return self._click_again(
            sight,
            now,
            f"{Rule.CLICK_AFTER_DETOUR}: at the detour point "
            f"or as far as it got ({idle_s:.1f} s without walking); "
            f"detour {target.detours} of 2",
        )

    def _ready_for_next(self, target: _Target, leg: _Leg, now: int) -> bool:
        """Whether the character reached this place of the way, or stopped before it."""
        assert target.waypoint is not None
        # Never while the picture still moves: the input layer refuses such a click.
        near = self.position.distance(target.waypoint) <= self.params.way_reach_px
        settle_s = self.params.way_still_s if near else self.params.detour_settle_s
        return (
            now - leg.last_move_ns >= settle_s * 1e9
            or now - leg.clicked_ns >= self.params.detour_max_s * 1e9
        )

    def _renew_way(self, target: _Target, sight: Sight, now: int, why: str) -> Step:
        """Go on along a way worked out from where the character stands."""
        target.renewed += 1
        target.waypoint, *target.way = map(self._odometer.to_world, sight.route)
        self._leg = _Leg(now, now, self.position)
        return Step(
            (
                Click(
                    sight.route[0],
                    "walk a new way of the obstacle map",
                    f"{Rule.DETOUR_ROUTE}: {why}; {sight.route_note}; worked out anew "
                    f"{target.renewed} of {self.params.max_routes}",
                    "the character walks on round the obstacle",
                ),
            )
        )

    def _along_the_way(self, target: _Target, leg: _Leg, sight: Sight, now: int) -> Step | None:
        """The next click of the obstacle map's way, once this one is reached or walking stopped."""
        if not target.way or target.waypoint is None:
            return None
        if not self._ready_for_next(target, leg, now):
            return Step()
        if sight.route and _on_character(self._client(target.way[0])):
            return self._renew_way(
                target, sight, now, "the next place of the way shows on the character"
            )
        x, y = self._odometer.to_client(target.way[0])
        if not clickable(x, y):
            target.way.clear()
            return None
        target.waypoint = target.way.pop(0)
        self._leg = _Leg(now, now, self.position)
        return Step(
            (
                Click(
                    ClientPoint(x=round(x), y=round(y)),
                    "walk on along the way of the obstacle map",
                    f"{Rule.DETOUR_ROUTE}: next place of the way; {len(target.way)} more after it",
                    "the character walks on round the obstacle",
                ),
            )
        )

    def _click_beside_way(self, target: _Target, leg: _Leg, sight: Sight, now: int) -> Step | None:
        """Click the target from the obstacle map's way, once the character stands and sees it close
        by; None when there is nothing to click so."""
        if (
            not target.on_way
            or target.stepped_off
            or target.beside
            or target.stuck_at is None
            or not leg.moved
            or now - leg.last_move_ns < self.params.way_still_s * 1e9
            or self.position.distance(target.stuck_at) <= self.params.way_off_stuck_px
        ):
            return None
        node = self._rematch(sight.nodes, *self._odometer.to_client(target.place))
        if node is None:
            return None
        away = _distance(node.box.center, self.params.player)
        if away > self.params.way_beside_px:
            return None
        left = len(target.way)
        target.beside = True
        target.way.clear()
        return self._click_again(
            sight,
            now,
            f"{Rule.CLICK_BESIDE_WAY}: the target is in sight {away:.0f} px away, with {left} more "
            "places of the way to go",
        )

    def _may_step_off(self, target: _Target) -> bool:
        """Whether the character stands at the end of the obstacle map's way, close enough to the
        target to hide it, and has not stepped off yet."""
        return (
            target.on_way
            and not target.way
            and not target.stepped_off
            and self.position.distance(target.place) <= self.params.reach_px
        )

    def _hides_target(self, sight: Sight, odometer: Odometer) -> bool:
        """With the obstacle map: whether the character stands still beside the target it clicked
        and hides it, and has not stepped off it yet."""
        target, leg, now = self._target, self._leg, sight.snapshot.ts.monotonic_ns
        return (
            sight.with_map
            and self._mode is Mode.APPROACH
            and target is not None
            and leg is not None
            and sight.nodes is not None
            and not target.stepped_off
            and now - leg.last_move_ns >= self.params.hidden_s * 1e9
            and odometer.position.distance(target.place) <= self.params.reach_px
            and self._rematch(sight.nodes, *odometer.to_client(target.place)) is None
        )

    def _step_off_target(self, target: _Target, sight: Sight, now: int) -> Step | None:
        """`_step_off` at the end of the way; None when the character does not hide the target."""
        if sight.nodes is None or not self._may_step_off(target):
            return None
        if self._rematch(sight.nodes, *self._odometer.to_client(target.place)) is not None:
            return None
        return self._step_off(target, sight, now, "at the end of the way")

    def _step_off(
        self,
        target: _Target,
        sight: Sight,
        now: int,
        when: str,
        where: str = "not in sight",
    ) -> Step | None:
        """Walk a little, off a target the character hides; None when every way off leads onto
        another node."""
        assert sight.nodes is not None
        nodes = [node.box.center for node in sight.nodes.nodes]
        points = {
            way: point
            for way, point in self._aside_points().items()
            if all(_distance(point, node) > self.params.rematch_px for node in nodes)
        }
        if not points:
            return None
        way, seen = _most_like_ground(points, sight.ground)
        self._mode = Mode.DETOUR
        self._detoured_on_foot = not sight.mounted
        target.on_way = target.stepped_off = True
        self._leg = _Leg(now, now, self.position)
        return Step(
            (
                Click(
                    points[way],
                    "step off the target, which the character hides",
                    f"{Rule.STEP_OFF_TARGET}: {when}, the target "
                    f"{self.position.distance(target.place):.0f} px away but {where}; "
                    f"{self.params.step_aside_px:g} px {way}; likeness to the ground at the "
                    f"feet: {seen}",
                    "the target node shows up",
                ),
            )
        )

    def _gather(self, sight: Sight, now: int, game: str | None) -> Step:
        tracker = self._tracker
        assert tracker is not None
        assert self._gather_ns is not None
        event = self._feed(sight)
        if isinstance(event, NodeDone):
            self._give_ups = 0
            self.nodes_done += 1
            self._done_ns = now
            place = self._target.place if self._target is not None else self.position
            self._used.done(place, now)
            gone = f"no live node within {tracker.params.radius_px:g} px of the character"
            if event.neighbour is not None:
                at = event.neighbour.box.center
                gone = (
                    "the gathered node gone (the live node near the character at client "
                    f"({at.x}, {at.y}) was there before)"
                )
            self._reset(Mode.SEEK)
            return Step(
                (
                    Note(
                        DecisionKind.NODE_DONE,
                        "the tin node is used up",
                        f"{Rule.NODE_DONE}: cast bar gone and {gone} for "
                        f"{event.settled_s:.1f} s "
                        f"and {event.settled_frames} frames (operable confidence "
                        f"{event.confidence:.2f}); node at {place}",
                        event.frames,
                        "the agent looks for the next node",
                    ),
                )
            )
        if isinstance(event, RoundEnded):
            self._round_ended_ns = now
        if tracker.phase is Phase.GATHERING:
            self._round_ended_ns = None
            self._bar_gone_ns = None
        elif tracker.phase is Phase.SETTLING and self._bar_gone_ns is None:
            self._bar_gone_ns = now
        if now - self._gather_ns >= self.params.gather_timeout_s * 1e9:
            return self._hand_back(
                Rule.GATHER_TOO_LONG,
                f"one node took longer than {self.params.gather_timeout_s:g} s",
                sight.snapshot,
            )
        ended, gone = self._round_ended_ns, self._bar_gone_ns
        over = ended is not None and now - ended >= self.params.round_grace_s * 1e9
        undecided = gone is not None and now - gone >= self.params.undecided_s * 1e9
        if game == OPERABLE and (over or undecided):
            self._reset(Mode.SEEK)  # not used up, or it cannot be told: click what is live
            return self._seek(sight, now)
        return Step()

    # --- helpers -----------------------------------------------------------------------------

    def _click_target(self, at: ClientPoint, now: int, decision: str, reason: str) -> Step:
        self._mode = Mode.APPROACH
        self._leg = _Leg(now, now, self.position)
        self._tracker = NodeDoneTracker(now, self.params.node_done)
        return Step(
            (
                Click(
                    at,
                    decision,
                    reason,
                    "the character walks to the node and the gathering cast bar appears",
                    ground=False,
                ),
            )
        )

    def _start_gathering(self, target: _Target, now: int) -> Step:
        self._mode = Mode.GATHER
        self._detoured_on_foot = False
        self._occupied = self._occupied_elsewhere(target.place)
        self._gather_ns = now
        self._round_ended_ns = None
        self._bar_gone_ns = None
        if target.stuck_at is not None and target.waypoint is not None:
            self._ways_round.append(_WayRound(target.stuck_at, target.waypoint))
        return Step(
            (
                Note(
                    DecisionKind.WAIT,
                    "wait while gathering",
                    f"{Rule.WAIT_GATHERING}: the gathering cast bar is up for the node at "
                    f"{target.place}",
                    expect="the cast bar ends and the node is used up",
                ),
            )
        )

    def _detour_or_give_up(self, sight: Sight, now: int, why: str) -> Step:
        target = self._target
        assert target is not None
        if self._correct_place(sight):
            return Step()  # look again: the ways round were asked for with the wrong place
        if sight.route and target.routes < self.params.max_routes:
            target.routes += 1
            self._mode = Mode.DETOUR
            self._detoured_on_foot = not sight.mounted
            target.stuck_at = target.stuck_at or self.position
            target.on_way = target.way_again = True
            target.stepped_off = False
            target.waypoint, *target.way = map(self._odometer.to_world, sight.route)
            self._leg = _Leg(now, now, self.position)
            return Step(
                (
                    Click(
                        sight.route[0],
                        "walk the way of the obstacle map",
                        f"{Rule.DETOUR_ROUTE}: stuck ({why}); {sight.route_note}; try "
                        f"{target.routes} of {self.params.max_routes}",
                        "the character walks round the obstacle",
                    ),
                )
            )
        points = self._detour_points(self._odometer, target.place)
        if target.order is None:
            target.order, target.order_why = self._side_order(points, sight.ground)
            target.stuck_at = self.position
        note = f"; {sight.route_note}" if sight.route_note and not sight.route else ""
        while target.detours < 2:
            side = target.order[target.detours]
            target.detours += 1
            point = points[side]
            if point is None:
                continue
            rule = Rule.DETOUR_LEFT if side is Side.LEFT else Rule.DETOUR_RIGHT
            self._mode = Mode.DETOUR
            self._detoured_on_foot = not sight.mounted
            target.on_way = False
            target.waypoint = self._odometer.to_world(point)
            self._leg = _Leg(now, now, self.position)
            return Step(
                (
                    Click(
                        point,
                        f"walk round the {side} side",
                        f"{rule}: stuck ({why}); {target.order_why}; detour point "
                        f"{self.params.detour_offset_px:g} px off the way to the target{note}",
                        "the character walks to the detour point",
                    ),
                )
            )
        return self._give_up(Rule.DETOUR_FAILED, f"stuck ({why}) after both detours", sight, now)

    def _side_order(
        self, points: Mapping[Side, ClientPoint | None], ground: Mapping[ClientPoint, float]
    ) -> tuple[tuple[Side, Side], str]:
        """Which side to try first, and why (module docstring)."""
        left, right = (
            None if (point := points[side]) is None else ground.get(point) for side in Side
        )
        seen = f"likeness to the ground it came over: left {_shown(left)}, right {_shown(right)}"
        known = self._known_side(points)
        if known is not None:
            first, why = known, "it led round here before"
        elif left is None or right is None:
            first, why = Side.LEFT, "the sides cannot be compared"
        elif abs(left - right) <= self.params.side_margin:
            first, why = Side.LEFT, "the sides look about the same"
        else:
            first = Side.LEFT if left > right else Side.RIGHT
            why = "it looks more like ground"
        second = Side.RIGHT if first is Side.LEFT else Side.LEFT
        return (first, second), f"{first} side first: {why} ({seen})"

    def _known_side(self, points: Mapping[Side, ClientPoint | None]) -> Side | None:
        """The side that led round the last time the character was stuck near here."""
        reach = self.params.way_round_px
        for way in reversed(self._ways_round):
            if way.stuck_at.distance(self.position) > reach:
                continue
            near = {
                side: self._odometer.to_world(point).distance(way.waypoint)
                for side, point in points.items()
                if point is not None
            }
            side = min(near, key=lambda s: near[s], default=None)
            if side is not None and near[side] <= reach:
                return side
        return None

    def _came_over(self, odometer: Odometer, place: WorldPoint) -> tuple[ClientPoint, ...]:
        """Ground behind the character on its way to `place`: straight back and 45 degrees to
        either side."""
        tx, ty = odometer.to_client(place)
        player = self.params.player
        back = math.atan2(player.y - ty, player.x - tx)
        feet = (player.x, player.y + self.params.feet_px)
        return tuple(
            around(feet, back + math.radians(turn), self.params.came_from_px)
            for turn in (-45, 0, 45)
        )

    def _detour_points(
        self, odometer: Odometer, place: WorldPoint
    ) -> dict[Side, ClientPoint | None]:
        return {side: self._detour_point(odometer, place, left=side is Side.LEFT) for side in Side}

    def _detour_point(
        self, odometer: Odometer, place: WorldPoint, *, left: bool
    ) -> ClientPoint | None:
        tx, ty = odometer.to_client(place)
        player = self.params.player
        vx, vy = tx - player.x, ty - player.y
        length = math.hypot(vx, vy)
        if length < 1:
            return None
        # Client y points down: the left of the way (facing the target) is (vy, -vx).
        nx, ny = (vy / length, -vx / length) if left else (-vy / length, vx / length)
        ahead = min(0.5, self.params.detour_ahead_px / length)
        x = player.x + vx * ahead + nx * self.params.detour_offset_px
        y = player.y + vy * ahead + ny * self.params.detour_offset_px
        x1, y1, x2, y2 = CLICK_AREA
        x, y = min(max(x, x1), x2), min(max(y, y1), y2)
        return ClientPoint(x=round(x), y=round(y)) if clickable(x, y) else None

    def _click_again(self, sight: Sight, now: int, reason: str) -> Step:
        target = self._target
        assert target is not None
        tx, ty = self._odometer.to_client(target.place)
        node = self._rematch(sight.nodes, tx, ty)
        if node is not None:
            at = node.box.center
            target.place = self._odometer.to_world(at)
        elif clickable(tx, ty):
            at = ClientPoint(x=round(tx), y=round(ty))
        else:
            step = self._walk_closer(target, sight, now)
            if step is not None:
                return step
            return self._give_up(
                Rule.TARGET_OFF_SCREEN,
                f"the target at {target.place} is at "
                f"client ({tx:.0f}, {ty:.0f}), where the agent does not click",
                sight,
                now,
            )
        seen = "" if node is None else f" (matched a live node {node.confidence:.2f})"
        return self._click_target(
            at,
            now,
            "click the target node again",
            f"{reason}; target at client ({at.x}, {at.y}){seen}",
        )

    def _walk_closer(self, target: _Target, sight: Sight, now: int) -> Step | None:
        """After a way of the obstacle map: walk towards a target outside the area to click, until
        it is within reach; None when it did so often enough, or a node lies there."""
        if target.routes == 0 or target.closer >= self.params.max_closer:
            return None
        player = self.params.player
        tx, ty = self._odometer.to_client(target.place)
        length = math.hypot(tx - player.x, ty - player.y)
        x1, y1, x2, y2 = CLICK_AREA
        share = 1 - self.params.reach_px / max(length, 1.0)
        for at, to, low, high in ((player.x, tx, x1, x2), (player.y, ty, y1, y2)):
            if not low <= to <= high:
                share = min(share, ((low if to < low else high) - at) / (to - at))
        # Rounded towards the character, so that it stays inside the area.
        point = ClientPoint(
            x=player.x + math.trunc((tx - player.x) * share),
            y=player.y + math.trunc((ty - player.y) * share),
        )
        nodes = () if sight.nodes is None else sight.nodes.nodes
        if (
            share <= 0
            or not clickable(point.x, point.y)
            or any(_distance(point, n.box.center) <= self.params.rematch_px for n in nodes)
        ):
            return None
        target.closer += 1
        target.way.clear()
        target.waypoint = self._odometer.to_world(point)
        target.on_way, target.way_again = True, False
        self._mode = Mode.DETOUR
        self._detoured_on_foot = not sight.mounted
        self._leg = _Leg(now, now, self.position)
        return Step(
            (
                Click(
                    point,
                    "walk closer to the target, which is outside the area to click",
                    f"{Rule.WALK_CLOSER}: the target is at client ({tx:.0f}, {ty:.0f}); "
                    f"{length * share:.0f} px towards it; try {target.closer} of "
                    f"{self.params.max_closer}",
                    "the target comes into the area to click",
                ),
            )
        )

    def _rematch(self, nodes: NodeObservations | None, x: float, y: float) -> DetectedNode | None:
        if nodes is None:
            return None
        near = [
            node
            for node in nodes.nodes
            if node.label in LIVE_LABELS
            and node.confidence >= self.params.min_node_confidence
            and math.hypot(node.box.center.x - x, node.box.center.y - y) <= self.params.rematch_px
            and clickable(node.box.center.x, node.box.center.y)
        ]
        if near:
            return min(near, key=lambda n: math.hypot(n.box.center.x - x, n.box.center.y - y))
        far = [
            node
            for node in nodes.nodes
            if node.label in LIVE_LABELS
            and node.confidence >= self.params.min_node_confidence
            and math.hypot(node.box.center.x - x, node.box.center.y - y)
            <= self.params.rematch_far_px
            and clickable(node.box.center.x, node.box.center.y)
        ]
        return far[0] if len(far) == 1 else None

    def _correct_place(self, sight: Sight) -> bool:
        """Put the target where it is seen if the remembered place is far off; whether it was."""
        target = self._target
        assert target is not None
        x, y = self._odometer.to_client(target.place)
        node = self._rematch(sight.nodes, x, y)
        if node is None:
            return False
        at = node.box.center
        if math.hypot(at.x - x, at.y - y) <= self.params.rematch_px:
            return False
        target.place = self._odometer.to_world(at)
        return True

    def _give_up(self, rule: Rule, why: str, sight: Sight, now: int) -> Step:
        target = self._target
        assert target is not None
        self._blacklist.add(target.place, now)
        self._give_ups += 1
        self._reset(Mode.SEEK)
        frames = () if sight.snapshot.frame is None else (sight.snapshot.frame,)
        note = Note(
            DecisionKind.GIVE_UP,
            "give up this node",
            f"{rule}: {why}; left alone at {target.place} for "
            f"{self.params.blacklist_ttl_s:g} s ({self._give_ups} in a row)",
            frames,
            "the agent picks another node",
        )
        if self._give_ups >= self.params.max_give_ups:
            hand_back = self._hand_back(
                Rule.TOO_MANY_GIVE_UPS, f"{self._give_ups} nodes given up in a row", sight.snapshot
            )
            return Step((note, *hand_back.decisions), finish=True)
        return Step((note,))

    def _hand_back(self, rule: Rule, why: str, snapshot: StateSnapshot) -> Step:
        frames = () if snapshot.frame is None else (snapshot.frame,)
        return self._finish(
            Note(
                DecisionKind.HAND_BACK,
                "hand back to the user",
                f"{rule}: {why}",
                frames,
                "the user takes over",
            )
        )

    def _finish(self, note: Note) -> Step:
        self._mode = Mode.FINISHED
        self.ended = note.reason
        return Step((note,), finish=True)

    def _wait(self, what: str, rule: Rule, why: str, now: int, snapshot: StateSnapshot) -> Step:
        if self._mode is Mode.WAIT and self._waiting is not None and self._waiting[0] == what:
            return Step()
        if self._mode is not Mode.WAIT:
            self._reset(Mode.WAIT)
        self._waiting = (what, now)
        frames = () if snapshot.frame is None else (snapshot.frame,)
        return Step(
            (
                Note(
                    DecisionKind.WAIT,
                    "wait without input",
                    f"{rule}: {why}",
                    frames,
                    "the picture settles in game",
                ),
            )
        )

    def _reset(self, mode: Mode) -> None:
        self._mode = mode
        self._click_refused = False
        self._occupied_too_often = False
        self._target = None
        self._leg = None
        self._tracker = None
        self._empty = None
        self._gather_ns = None
        self._round_ended_ns = None
        self._bar_gone_ns = None

    def _note_motion(self, sight: Sight, now: int) -> None:
        leg = self._leg
        self._moving = False
        if sight.new_frame:
            if sight.shift is not None and sight.shift.length <= self.params.move_px:
                self._stood_ns = now
            elif sight.shift is not None or self._compared:
                self._moving, self._moved_ns = True, now
            self._compared = True
        if leg is None or not sight.new_frame:
            return
        # An unknown shift on a new frame counts as walking: fast walking is what makes the
        # patches disagree, and calling a walk "stuck" would turn the agent round for nothing.
        if sight.shift is None or sight.shift.length > self.params.move_px:
            leg.last_move_ns = now
            leg.moved = True

    def _feed(self, sight: Sight) -> NodeDone | RoundEnded | None:
        tracker, nodes, frame = self._tracker, sight.nodes, sight.snapshot.frame
        if tracker is None or nodes is None or frame is None or nodes.frame != frame:
            return None
        return tracker.update(sight.snapshot, nodes)


def _layer(snapshot: StateSnapshot, name: str) -> tuple[str | None, float | None]:
    for layer in snapshot.path:
        if layer.layer == name:
            return layer.state, layer.confidence
    return None, None


def _engagement(snapshot: StateSnapshot) -> str:
    """Which sign of a fight is up. The glow alone counts too: the target frame may be missing for a
    moment in the middle of a fight (#134)."""
    combat, _ = _layer(snapshot, COMBAT_LAYER)
    if combat == SELECTED:
        return "a target plate is up without the combat glow (a target is selected)"
    if combat != FIGHTING:
        return "a target plate or the combat glow is up"
    if _target_plate_up(snapshot):
        return "the combat glow and a target plate are up (in a fight)"
    return "the combat glow is up without a target plate (in a fight)"


def _target_plate_up(snapshot: StateSnapshot) -> bool:
    for element in snapshot.elements:
        if element.state == ENGAGED and isinstance(element.value, dict):
            value = element.value.get(TARGET_PLATE.name)
            if isinstance(value, int | float):
                return TARGET_PLATE.holds(value)
    return False


def _most_like_ground(
    points: Mapping[str, ClientPoint], ground: Mapping[ClientPoint, float]
) -> tuple[str, str]:
    """The way whose point looks most like ground, the first of equals; and how all of them do."""
    alike = {way: ground.get(point) for way, point in points.items()}
    way = max(points, key=lambda w: -1.0 if (a := alike[w]) is None else a)
    return way, ", ".join(f"{w} {_shown(a)}" for w, a in alike.items())


def _shown(likeness: float | None) -> str:
    return "unknown" if likeness is None else f"{likeness:.2f}"


def _on_character(place: ClientPoint) -> bool:
    """Whether a place shows on the character or its name plate."""
    x1, y1, x2, y2 = CHARACTER_AREA
    return x1 <= place.x <= x2 and y1 <= place.y <= y2


def _distance(point: ClientPoint, other: ClientPoint) -> float:
    return math.hypot(point.x - other.x, point.y - other.y)
