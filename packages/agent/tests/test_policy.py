"""The rule agent's state machine, motion and loop (Issue #89, criteria 4-9; Issue #113: which
side to go round first, the step aside before handing back).

Every transition of `GatherMachine` is driven here with hand-made snapshots, node observations and
picture shifts (criterion 5). The machine runs on the snapshots' clock, so time is whatever the
test says. The real recordings are in `test_policy_real.py` and `test_watchdog_real.py`.
"""

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pytest

from agl_agent.click_area import clickable
from agl_agent.nodes import RawDetection
from agl_agent.nodes.testing import FakeNodeDetector
from agl_agent.policy import (
    Blacklist,
    Click,
    Clicked,
    Errand,
    GatherAgent,
    GatherMachine,
    GatherParams,
    GroundQuery,
    Look,
    Mode,
    Note,
    Odometer,
    PanEstimator,
    Rule,
    Shift,
    Sight,
    Step,
    WorldPoint,
    likeness,
)
from agl_agent.policy.loop import TERRAIN_VAR, View
from agl_agent.policy.machine import RouteQuery
from agl_agent.state import (
    CHANNELING,
    CHARACTER_SELECT,
    CLIENT_LAYER,
    ENGAGED,
    GAME_LAYER,
    GATHERING,
    IN_GAME,
    LOADING,
    LOGIN,
    OCCLUDED,
    OPERABLE,
    VISIBLE,
    WINDOW_LAYER,
)
from agl_contracts import (
    ClientBox,
    ClientPoint,
    DecisionKind,
    DetectedNode,
    FrameRef,
    LayerResult,
    NodeObservations,
    SessionClock,
    StateSnapshot,
    Timestamp,
)
from agl_io.capture import Frame
from agl_io.testing import GEOMETRY, make_frame

LIVE = "ore_t3_tin_available"
STUMP = "ore_t3_tin_after"
T0 = 1_000_000_000_000
STILL = Shift(0.0, 0.0)

type Box = tuple[str, float, float, float]
"""(label, centre x, centre y, confidence)."""


def layer(name: str, state: str | None) -> LayerResult:
    if state is None:
        return LayerResult(layer=name, matched=(), state=None, confidence=None)
    return LayerResult(layer=name, matched=(state,), state=state, confidence=0.99)


def path(client: str | None = IN_GAME, game: str | None = OPERABLE) -> tuple[LayerResult, ...]:
    """window visible > client > game; the path stops at the first unknown layer."""
    layers = [layer(WINDOW_LAYER, VISIBLE), layer(CLIENT_LAYER, client)]
    if client == IN_GAME:
        layers.append(layer(GAME_LAYER, game))
    return tuple(layers)


def live(x: float, y: float, confidence: float = 0.9) -> Box:
    return (LIVE, x, y, confidence)


def observations(frame_id: int, t_ns: int, boxes: Sequence[Box]) -> NodeObservations:
    nodes = [
        DetectedNode(
            label=label,
            box=ClientBox(x1=x - 23, y1=y - 27, x2=x + 23, y2=y + 27),
            confidence=confidence,
        )
        for label, x, y, confidence in sorted(boxes, key=lambda b: -b[3])
    ]
    return NodeObservations(
        ts=Timestamp(monotonic_ns=t_ns, session_ns=t_ns - T0),
        frame=FrameRef(frame_id=frame_id),
        width=1920,
        height=1080,
        model="fake",
        model_version="1",
        min_confidence=0.25,
        inference_ms=1.0,
        nodes=tuple(nodes),
    )


@dataclass
class Driver:
    """Feeds the machine one frame at a time, `dt` seconds apart."""

    params: GatherParams = field(default_factory=GatherParams)
    run_s: float | None = None
    weight: int | None = None
    """What the top right corner shows."""
    t: float = 0.0
    frame_id: int = 0
    machine: GatherMachine = field(init=False)
    query: GroundQuery | None = None
    """What the machine wanted judged at the last look."""
    route_query: RouteQuery | None = None
    """The way round it asked for at the last look."""

    def __post_init__(self) -> None:
        self.machine = GatherMachine(
            Timestamp(monotonic_ns=T0, session_ns=0), self.params, run_s=self.run_s
        )

    def see(
        self,
        boxes: Sequence[Box] = (),
        *,
        game: str | None = OPERABLE,
        client: str | None = IN_GAME,
        shift: Shift | None = STILL,
        dt: float = 0.25,
        ground: Mapping[tuple[int, int], float] | None = None,
        mounted: bool = False,
        route: tuple[ClientPoint, ...] = (),
        route_note: str = "",
        with_map: bool = False,
    ) -> Step:
        self.t += dt
        self.frame_id += 1
        ns = T0 + round(self.t * 1e9)
        snapshot = StateSnapshot(
            snapshot_id=f"r/{self.frame_id}",
            run_id="r",
            ts=Timestamp(monotonic_ns=ns, session_ns=ns - T0),
            tree_version=8,
            frame=FrameRef(frame_id=self.frame_id),
            path=path(client, game),
            elements=(),
        )
        nodes = observations(self.frame_id, ns, boxes)
        sight = Sight(
            snapshot,
            nodes,
            new_frame=True,
            shift=shift,
            mounted=mounted,
            route=route,
            route_note=route_note,
            with_map=with_map or bool(route),
            weight=self.weight,
        )
        self.query = self.machine.ground_query(sight)
        self.route_query = self.machine.route_query(sight)
        if ground is not None and self.query is not None:
            answers = {ClientPoint(x=x, y=y): value for (x, y), value in ground.items()}
            sight = replace(
                sight, ground={at: v for at, v in answers.items() if at in self.query.places}
            )
        return self.machine.step(sight)

    def run(
        self,
        seconds: float,
        boxes: Sequence[Box] = (),
        *,
        game: str | None = OPERABLE,
        client: str | None = IN_GAME,
        shift: Shift | None = STILL,
        ground: Mapping[tuple[int, int], float] | None = None,
        with_map: bool = False,
    ) -> list[Step]:
        """See the same thing every 0.25 s for `seconds`; return the steps with decisions."""
        steps: list[Step] = []
        for _ in range(round(seconds / 0.25)):
            step = self.see(
                boxes, game=game, client=client, shift=shift, ground=ground, with_map=with_map
            )
            if step.decisions:
                steps.append(step)
        return steps


def only(step: Step) -> Click | Note:
    (decision,) = step.decisions
    return decision


def click(step: Step) -> Click:
    decision = only(step)
    assert isinstance(decision, Click), decision
    return decision


def note(step: Step, kind: DecisionKind, rule: Rule) -> Note:
    decision = step.decisions[-1]
    assert isinstance(decision, Note), decision
    assert decision.kind is kind
    assert decision.reason.startswith(f"{rule}: "), decision.reason
    return decision


# --- seek (criteria 4) -----------------------------------------------------------------------


def test_seek_clicks_the_nearest_clickable_live_node() -> None:
    d = Driver()
    step = d.see(
        [
            live(1300, 470),  # 340 px away
            live(900, 300),  # 180 px away: the one
            (STUMP, 980, 480, 0.95),  # used up
            live(1000, 470, 0.3),  # below the confidence floor
            live(960, 1000),  # behind the skill bar
        ]
    )
    chosen = click(step)
    assert chosen.at == ClientPoint(x=900, y=300)
    assert chosen.reason.startswith(f"{Rule.CLICK_NEAREST_NODE}: ")
    assert "of 2 clickable live nodes" in chosen.reason
    assert d.machine.mode is Mode.APPROACH


DOWN, DOWN_LEFT, DOWN_RIGHT, LEFT, RIGHT = (
    (960, 620),
    (854, 576),
    (1066, 576),
    (810, 470),
    (1110, 470),
)
"""Where a step aside may go: 150 px from the character at (960, 470), never up."""


def test_no_node_in_view_is_confirmed_then_a_step_aside_then_handed_back() -> None:
    d = Driver()
    note(d.see(), DecisionKind.WAIT, Rule.CONFIRM_NO_NODES)  # at 0.25 s
    assert d.run(2.75) == []  # up to 3.0 s: 2.75 s without a node
    aside = click(d.see())  # 3.25 s: 3 s and 13 frames
    assert aside.reason.startswith(f"{Rule.STEP_ASIDE}: no clickable live node for 3.0 s")
    assert (aside.at.x, aside.at.y) == DOWN  # nothing known about the ground: the default way
    assert "down unknown" in aside.reason
    assert d.run(1.5, shift=Shift(0, -25)) == []  # walking
    assert d.run(1.25) == []
    step = d.see()  # looked again for 3 s
    assert step.finish
    last = note(step, DecisionKind.HAND_BACK, Rule.NO_NODES_IN_VIEW)
    assert "after stepping aside" in last.reason
    assert d.machine.mode is Mode.FINISHED
    assert d.see([live(1200, 400)]) == Step()  # finished: nothing more


def test_the_confirmation_needs_frames_as_well_as_time() -> None:
    d = Driver(GatherParams(no_nodes_frames=20))
    note(d.see(), DecisionKind.WAIT, Rule.CONFIRM_NO_NODES)
    assert d.run(3.75) == []  # 3.75 s but 16 frames
    assert click(d.run(1.0)[-1]).reason.startswith(Rule.STEP_ASIDE)


def test_the_step_aside_goes_where_it_looks_most_like_ground() -> None:
    d = Driver()
    ground = {DOWN: 0.2, DOWN_LEFT: 0.1, DOWN_RIGHT: 0.7, LEFT: 0.6, RIGHT: 0.3}
    steps = d.run(3.25, ground=ground)
    aside = click(steps[-1])
    assert (aside.at.x, aside.at.y) == DOWN_RIGHT
    assert "down 0.20, down-left 0.10, down-right 0.70, left 0.60, right 0.30" in aside.reason
    assert d.query is not None
    assert {(at.x, at.y) for at in d.query.places} == set(ground)
    d.see()
    assert d.query is None  # one step aside: nothing more to judge


def test_a_node_the_name_plate_hid_is_gathered_after_the_step_aside() -> None:
    d = Driver()
    click(d.run(3.25)[-1])
    # Walking down, the node comes out above the name plate: hidden at (942, 339), then half
    # hidden (0.41, below the threshold), then in full view.
    assert d.run(0.5, shift=Shift(0, -25)) == []
    assert d.run(0.5, [live(942, 264, 0.41)], shift=Shift(0, -25)) == []
    found = click(d.see([live(942, 189, 0.9)], shift=Shift(0, -25)))
    assert found.reason.startswith(Rule.CLICK_NEAREST_NODE)
    note(d.see([live(942, 380)], game=GATHERING), DecisionKind.WAIT, Rule.WAIT_GATHERING)
    d.run(2.0, [live(942, 380)], game=GATHERING)
    steps = d.run(5.0, [(STUMP, 942, 394, 0.8)])
    # Used up; then nothing in view again: one more step aside before this hand-back.
    note(steps[0], DecisionKind.NODE_DONE, Rule.NODE_DONE)
    note(steps[1], DecisionKind.WAIT, Rule.CONFIRM_NO_NODES)
    assert click(steps[2]).reason.startswith(Rule.STEP_ASIDE)
    assert len(steps) == 3
    (last,) = d.run(3.0)
    note(last, DecisionKind.HAND_BACK, Rule.NO_NODES_IN_VIEW)


def test_a_refused_step_aside_is_tried_again() -> None:
    d = Driver()
    assert click(d.run(3.25)[-1]).reason.startswith(Rule.STEP_ASIDE)
    d.machine.click_failed()
    steps = d.run(3.25)
    note(steps[0], DecisionKind.WAIT, Rule.CONFIRM_NO_NODES)
    assert click(steps[1]).reason.startswith(Rule.STEP_ASIDE)
    d.machine.click_sent()
    assert d.run(3.0)[-1].finish


def test_a_node_showing_up_while_confirming_is_clicked() -> None:
    d = Driver()
    d.see()
    d.run(1.0)
    assert click(d.see([live(1200, 400)])).at == ClientPoint(x=1200, y=400)


# --- approach, gather, node done (criterion 5) ---------------------------------------------


def walk_and_gather(d: Driver) -> None:
    click(d.see([live(1200, 400)]))
    d.run(1.0, [live(1100, 430)], shift=Shift(-25, 8))  # walking
    note(d.see([live(1040, 450)], game=GATHERING), DecisionKind.WAIT, Rule.WAIT_GATHERING)
    assert d.machine.mode is Mode.GATHER
    assert d.run(3.0, [live(1040, 450)], game=GATHERING) == []


def test_gathering_until_the_node_is_used_up() -> None:
    d = Driver()
    walk_and_gather(d)
    steps = d.run(1.0, [(STUMP, 1040, 450, 0.8)])
    done = note(steps[0], DecisionKind.NODE_DONE, Rule.NODE_DONE)
    note(steps[1], DecisionKind.WAIT, Rule.CONFIRM_NO_NODES)  # then nothing left in view
    assert len(done.frames) == 3
    assert d.machine.nodes_done == 1
    assert d.machine.mode is Mode.SEEK
    assert click(d.see([live(700, 300)])).at == ClientPoint(x=700, y=300)  # a next one


# --- a run with a time limit (Issue #218) ----------------------------------------------------


def use_up(d: Driver) -> Step:
    """Walk to a node, gather it, and see its stump until it counts as used up."""
    walk_and_gather(d)
    for _ in range(12):
        step = d.see([(STUMP, 1040, 450, 0.8)])
        if step.decisions:
            note(step, DecisionKind.NODE_DONE, Rule.NODE_DONE)
            return step
    raise AssertionError("never used up")


def rules(steps: Sequence[Step]) -> list[str]:
    return [decision.reason.split(":")[0] for step in steps for decision in step.decisions]


def test_it_stands_still_until_a_used_node_comes_back() -> None:
    """Without looking for others (`test_revisit` has the runs that do)."""
    d = Driver(GatherParams(search_radius_px=0), run_s=3600)
    use_up(d)
    steps = d.run(120, [(STUMP, 1040, 450, 0.8)])
    assert rules(steps) == [Rule.CONFIRM_NO_NODES, Rule.STEP_ASIDE, Rule.WAIT_REGROWTH]
    assert not steps[-1].finish
    assert d.machine.waits_for_regrowth
    again = click(d.see([live(1040, 450)]))
    assert again.reason.startswith(Rule.CLICK_NEAREST_NODE)
    assert not d.machine.waits_for_regrowth


def test_five_minutes_without_a_used_up_node_end_it() -> None:
    d = Driver(run_s=3600)
    use_up(d)
    begun = d.t
    steps = d.run(310)
    assert steps[-1].finish
    assert rules(steps)[-1] == Rule.NOTHING_GATHERED
    assert d.machine.ended is not None
    assert d.machine.ended.startswith(Rule.NOTHING_GATHERED)
    assert d.t - begun >= 300
    d = Driver(run_s=3600)  # each node counts afresh
    for _ in range(3):
        d.run(200)
        use_up(d)
    assert d.machine.mode is not Mode.FINISHED


def test_when_the_time_is_up_the_node_under_way_is_brought_to_its_end() -> None:
    d = Driver(run_s=3.0)
    walk_and_gather(d)  # beyond the 3 s
    assert d.t > 3.0
    assert d.run(5.0, [live(1040, 450)], game=GATHERING) == []
    steps = d.run(2.0, [(STUMP, 1040, 450, 0.8), live(700, 300)])
    assert rules(steps) == [Rule.NODE_DONE, Rule.TIME_UP]
    assert steps[-1].finish
    assert d.machine.nodes_done == 1


def test_a_full_bag_begins_no_other_node() -> None:
    d = Driver(run_s=3600, weight=99)
    walk_and_gather(d)
    assert d.machine.weight == 99
    d.weight = 101
    assert d.run(1.0, [live(1040, 450)], game=GATHERING) == []
    steps = d.run(2.0, [(STUMP, 1040, 450, 0.8), live(700, 300)])
    assert rules(steps) == [Rule.NODE_DONE, Rule.BAG_FULL]
    assert "101%" in (d.machine.ended or "")


def test_a_weight_counts_once_two_looks_agree_and_not_for_ever() -> None:
    d = Driver(run_s=3600, weight=100)
    assert click(d.see([live(1200, 400)]))  # one look may be wrong
    d = Driver(run_s=3600, weight=80)
    d.run(1.0)
    d.weight = None  # a panel over it
    d.run(20)
    assert d.machine.weight == 80
    d.run(15)
    assert d.machine.weight is None
    assert d.machine.mode is not Mode.FINISHED


def test_a_run_without_a_time_limit_does_not_look_at_the_bag() -> None:
    d = Driver(weight=115)
    d.run(1.0)
    assert click(d.see([live(1200, 400)]))


@pytest.mark.parametrize("run_s", [0, -1])
def test_a_run_needs_a_time(run_s: float) -> None:
    with pytest.raises(ValueError, match="time"):
        Driver(run_s=run_s)


def test_a_used_up_node_with_a_live_neighbour_is_done_and_the_neighbour_is_next() -> None:
    d = Driver()
    walk_and_gather(d)
    d.see([live(1040, 450), live(880, 560)], game=GATHERING)
    steps = d.run(0.75, [(STUMP, 1040, 464, 0.8), live(880, 560)])
    done = note(steps[0], DecisionKind.NODE_DONE, Rule.NODE_DONE)
    assert "live node near the character at client (880, 560) was there before" in done.reason
    assert click(d.see([live(880, 560)])).at == ClientPoint(x=880, y=560)


def test_a_round_that_ends_on_a_live_node_clicks_it_again() -> None:
    d = Driver()
    walk_and_gather(d)
    # The cast bar goes away, the node is still live (confirmed at 0.75 s): first the game may
    # go on by itself...
    assert d.run(1.5, [live(1040, 450)]) == []
    # ...then, 1 s after the round ended, the agent clicks it again.
    (step,) = d.run(0.5, [live(1040, 450)])
    assert click(step).reason.startswith(Rule.CLICK_NEAREST_NODE)
    assert d.machine.nodes_done == 0


def test_a_gathering_whose_end_cannot_be_told_is_not_waited_for() -> None:
    # The gathered node is hidden and the picture moves: the tracker decides nothing (#106).
    d = Driver()
    walk_and_gather(d)
    d.see([live(1300, 200)], game=GATHERING)
    d.see([live(1300, 200)])
    assert d.run(2.5, [live(1220, 200)]) == []
    (step,) = d.run(1.0, [live(1220, 200)])
    assert click(step).at == ClientPoint(x=1220, y=200)
    assert d.machine.nodes_done == 0


def test_a_round_that_goes_on_by_itself_is_not_clicked() -> None:
    d = Driver()
    walk_and_gather(d)
    assert d.run(0.75, [live(1040, 450)]) == []
    assert d.run(3.0, [live(1040, 450)], game=GATHERING) == []
    assert d.machine.mode is Mode.GATHER


def test_one_node_taking_too_long_hands_back() -> None:
    d = Driver(GatherParams(gather_timeout_s=10))
    walk_and_gather(d)
    (step,) = d.run(8.0, [live(1040, 450)], game=GATHERING)
    note(step, DecisionKind.HAND_BACK, Rule.GATHER_TOO_LONG)


def test_gathering_that_never_starts_gives_up() -> None:
    d = Driver()
    click(d.see([live(1800, 200)]))
    # Walking all the while (no "stuck"), but the cast bar never comes: 15 s after the click.
    steps = d.run(16.0, [live(1800, 200)], shift=Shift(-3, 0))
    note(steps[0], DecisionKind.GIVE_UP, Rule.GATHER_NEVER_STARTED)


def test_gathering_already_under_way_is_followed_not_clicked() -> None:
    # #89 review: after a wait (or when the game goes on by itself) the cast bar is up in SEEK.
    d = Driver()
    note(d.see([live(1040, 450)], game=GATHERING), DecisionKind.WAIT, Rule.WAIT_GATHERING)
    assert d.machine.mode is Mode.GATHER
    assert d.run(2.0, [live(1040, 450)], game=GATHERING) == []
    steps = d.run(1.0, [(STUMP, 1040, 450, 0.8)])
    note(steps[0], DecisionKind.NODE_DONE, Rule.NODE_DONE)


def test_a_reconnect_mid_gather_does_not_click_into_the_cast() -> None:
    d = Driver()
    walk_and_gather(d)
    note(d.see(client=None, game=None), DecisionKind.WAIT, Rule.WAIT_TRANSITION)
    step = d.see([live(1040, 450)], game=GATHERING)
    assert not any(isinstance(x, Click) for x in step.decisions)
    assert d.machine.mode is Mode.GATHER


def test_clicks_refused_again_and_again_hand_back() -> None:
    d = Driver(GatherParams(max_refused_clicks=3))
    for _ in range(3):
        click(d.see([live(1200, 400)]))
        d.machine.click_failed()
    step = d.see([live(1200, 400)])
    assert step.finish
    note(step, DecisionKind.HAND_BACK, Rule.INPUT_REFUSED)


def test_a_click_that_goes_out_resets_the_refusals() -> None:
    d = Driver(GatherParams(max_refused_clicks=2))
    click(d.see([live(1200, 400)]))
    d.machine.click_failed()
    click(d.see([live(1200, 400)]))
    d.machine.click_sent()
    d.machine.click_failed()
    assert click(d.see([live(1200, 400)])).reason.startswith(Rule.CLICK_NEAREST_NODE)


def test_a_refused_click_is_forgotten() -> None:
    d = Driver()
    click(d.see([live(1200, 400)]))
    d.machine.click_failed()
    assert d.machine.mode is Mode.SEEK
    assert click(d.see([live(1200, 400)])).at == ClientPoint(x=1200, y=400)


# --- stuck, detours, giving up, the blacklist (criteria 6-8) -------------------------------


def test_stuck_means_no_walking_for_the_stuck_time() -> None:
    d = Driver()
    click(d.see([live(1300, 470)]))
    assert d.run(1.25, [live(1300, 470)]) == []
    step = d.see([live(1300, 470)])  # 1.5 s without walking
    detour = click(step)
    assert detour.reason.startswith(f"{Rule.DETOUR_LEFT}: stuck (no walking for 1.5 s")
    # The target is straight right; the left of the way is up: the middle, 150 px off.
    assert detour.at == ClientPoint(x=1130, y=320)
    assert d.machine.mode is Mode.DETOUR


def test_walking_is_not_stuck_and_an_unknown_shift_counts_as_walking() -> None:
    d = Driver()
    click(d.see([live(1800, 470)]))
    assert d.run(3.0, [live(1800, 470)], shift=Shift(-5, 0)) == []
    assert d.run(3.0, [live(1800, 470)], shift=None) == []


def test_a_target_within_reach_gets_longer_before_it_is_stuck() -> None:
    d = Driver()
    click(d.see([live(1060, 470)]))  # 100 px: within reach
    assert d.run(3.75, [live(1060, 470)]) == []
    assert click(d.see([live(1060, 470)])).reason.startswith(Rule.DETOUR_LEFT)


# The target straight right, at (1300, 470): the detour points are (1130, 320) and (1130, 620).
UP_SIDE, LOW_SIDE = (1130, 320), (1130, 620)


@pytest.mark.parametrize(
    ("ground", "rule", "why"),
    [
        ({UP_SIDE: 0.2, LOW_SIDE: 0.5}, Rule.DETOUR_RIGHT, "looks more like ground"),
        ({UP_SIDE: 0.5, LOW_SIDE: 0.2}, Rule.DETOUR_LEFT, "looks more like ground"),
        ({UP_SIDE: 0.4, LOW_SIDE: 0.45}, Rule.DETOUR_LEFT, "look about the same"),
        ({UP_SIDE: 0.2}, Rule.DETOUR_LEFT, "cannot be compared"),
        ({LOW_SIDE: 0.5}, Rule.DETOUR_LEFT, "cannot be compared"),
        ({}, Rule.DETOUR_LEFT, "cannot be compared"),
    ],
)
def test_the_side_that_looks_like_ground_comes_first(
    ground: dict[tuple[int, int], float], rule: Rule, why: str
) -> None:
    d = Driver()
    boxes = [live(1300, 470)]
    click(d.see(boxes))
    detour = click(d.run(1.5, boxes, ground=ground)[0])
    assert detour.reason.startswith(f"{rule}: stuck (")
    assert why in detour.reason
    left, right = (
        f"{ground[side]:.2f}" if side in ground else "unknown" for side in (UP_SIDE, LOW_SIDE)
    )
    assert f"left {left}, right {right}" in detour.reason
    # The other side is tried next, whatever it looks like, and after both the node is given up.
    click(d.run(1.5, boxes)[0])
    other = click(d.run(1.5, boxes)[0])
    assert {(c.at.x, c.at.y) for c in (detour, other)} == {UP_SIDE, LOW_SIDE}
    click(d.run(1.5, boxes)[0])
    note(d.run(1.5, boxes)[0], DecisionKind.GIVE_UP, Rule.DETOUR_FAILED)


def test_a_target_at_the_feet_has_no_way_round() -> None:
    d = Driver()
    click(d.see([live(960, 470)]))
    (step,) = d.run(4.0, [live(960, 470)])
    assert d.query is None
    note(step, DecisionKind.GIVE_UP, Rule.DETOUR_FAILED)


def test_the_places_are_asked_for_where_this_look_puts_them() -> None:
    # The picture panned on the same look the character got stuck: the answer must be for the
    # point the step clicks, not for the one a look earlier.
    d = Driver(GatherParams(move_px=50))
    click(d.see([live(1300, 470)]))
    steps = d.run(1.5, [live(1300, 470)], shift=Shift(-10, 3), ground={})
    asked = d.query
    assert asked is not None
    assert click(steps[0]).at in asked.places


def test_the_ground_compared_with_is_behind_the_character() -> None:
    d = Driver()
    click(d.see([live(1300, 470)]))  # to the right: it came from the left
    d.see([live(1300, 470)])
    assert d.query is not None
    behind = {(at.x, at.y) for at in d.query.ground}
    assert behind == {(854, 606), (810, 500), (854, 394)}


def go_round(d: Driver, target: Box, ground: Mapping[tuple[int, int], float]) -> Click:
    """Stuck, round `ground`'s better side, then gathers `target`. The detour's click."""
    click(d.see([target]))
    detour = click(d.run(4.0, [target], ground=ground)[0])  # within reach: stuck after 4 s
    click(d.run(1.5, [target])[0])
    note(d.see([target], game=GATHERING), DecisionKind.WAIT, Rule.WAIT_GATHERING)
    d.run(1.0, [target], game=GATHERING)
    note(
        d.run(1.0, [(STUMP, target[1], target[2], 0.8)])[0], DecisionKind.NODE_DONE, Rule.NODE_DONE
    )
    return detour


def test_the_side_that_led_round_comes_first_next_time() -> None:
    d = Driver()
    detour = go_round(d, live(1050, 470), {(1005, 320): 0.1, (1005, 620): 0.6})
    assert detour.reason.startswith(Rule.DETOUR_RIGHT)
    # The same place again: the right side first, though the left looks better now.
    click(d.see([live(1060, 480)]))
    again = click(d.run(4.0, [live(1060, 480)], ground={(1025, 326): 0.9, (995, 624): 0.1})[0])
    assert again.reason.startswith(f"{Rule.DETOUR_RIGHT}: stuck (")
    assert "it led round here before" in again.reason
    assert "left 0.90, right 0.10" in again.reason


def test_the_second_side_is_remembered_for_where_it_was_stuck_first() -> None:
    # The numbers of 2026-12-24 (docs/trials/2026-12-24-rule-agent-first-run.md): the left side
    # moved the character by (-76, -71) before the right one led round the boulder.
    d = Driver()
    first, second = live(1147, 341), live(1223, 412)
    click(d.see([first]))
    assert click(d.run(1.5, [first])[0]).reason.startswith(Rule.DETOUR_LEFT)
    d.see([second], shift=Shift(76, 71))
    click(d.run(0.75, [second])[0])
    right = click(d.run(1.5, [second])[0])
    assert (right.at.x, right.at.y) == (1124, 587)  # as in the decision log
    click(d.run(1.5, [second])[0])
    note(d.see([second], game=GATHERING), DecisionKind.WAIT, Rule.WAIT_GATHERING)
    note(d.run(3.5)[0], DecisionKind.NODE_DONE, Rule.NODE_DONE)
    # Grown back, and stuck at the first place again.
    d.see(shift=Shift(-76, -71))
    click(d.see([first]))
    again = click(d.run(1.5, [first])[0])
    assert again.reason.startswith(f"{Rule.DETOUR_RIGHT}: stuck (")
    assert "it led round here before" in again.reason


def test_a_detour_that_led_nowhere_is_not_remembered() -> None:
    d = Driver(GatherParams(blacklist_radius_px=5))
    give_up_after_both_detours(d)
    click(d.see([live(1300, 460)]))
    detour = click(d.run(1.5, [live(1300, 460)])[0])
    assert "cannot be compared" in detour.reason


def test_the_side_is_only_remembered_near_where_it_was_stuck() -> None:
    d = Driver()
    go_round(d, live(1050, 470), {(1005, 320): 0.1, (1005, 620): 0.6})
    d.see(shift=Shift(-180, 0))  # 180 px further on
    click(d.see([live(1300, 470)]))
    detour = click(d.run(1.5, [live(1300, 470)])[0])
    assert detour.reason.startswith(Rule.DETOUR_LEFT)
    assert "cannot be compared" in detour.reason


def test_the_remembered_side_is_a_place_not_left_or_right() -> None:
    # Round the lower side on the way right; then stuck at the same place on the way left, where
    # the lower side is on the left.
    d = Driver()
    go_round(d, live(1050, 470), {(1005, 320): 0.1, (1005, 620): 0.6})
    click(d.see([live(870, 470)]))
    detour = click(d.run(4.0, [live(870, 470)])[0])
    assert detour.at == ClientPoint(x=915, y=620)
    assert detour.reason.startswith(Rule.DETOUR_LEFT)
    assert "left side first: it led round here before" in detour.reason


def give_up_after_both_detours(d: Driver, x: float = 1300, y: float = 470) -> Step:
    click(d.see([live(x, y)]))
    left = d.run(1.5, [live(x, y)])
    assert click(left[0]).reason.startswith(Rule.DETOUR_LEFT)
    again = d.run(1.5, [live(x, y)])
    assert click(again[0]).reason.startswith(Rule.CLICK_AFTER_DETOUR)
    right = d.run(1.5, [live(x, y)])
    assert click(right[0]).reason.startswith(Rule.DETOUR_RIGHT)
    again = d.run(1.5, [live(x, y)])
    assert click(again[0]).reason.startswith(Rule.CLICK_AFTER_DETOUR)
    (gave_up,) = d.run(1.5, [live(x, y)])
    return gave_up


def test_both_detours_failing_gives_the_node_up_and_blacklists_it() -> None:
    d = Driver()
    step = give_up_after_both_detours(d)
    given_up = note(step, DecisionKind.GIVE_UP, Rule.DETOUR_FAILED)
    assert "world (340, 0)" in given_up.reason
    assert given_up.frames
    # The same node is no target any more: confirming "no nodes" instead.
    note(d.see([live(1300, 470)]), DecisionKind.WAIT, Rule.CONFIRM_NO_NODES)


def test_a_node_far_from_the_remembered_place_is_clicked_where_it_is_seen() -> None:
    # `recordings/i172/s29-05`: remembered about 110 px off, the node in plain view (#179).
    d = Driver()
    click(d.see([live(1300, 470)]))
    click(d.run(1.5, [live(1300, 470)])[0])  # detour
    seen = [live(1390, 535)]
    assert click(d.run(1.5, seen)[0]).at == ClientPoint(x=1390, y=535)


def test_two_nodes_that_far_are_not_guessed_between() -> None:
    d = Driver()
    click(d.see([live(1300, 470)]))
    click(d.run(1.5, [live(1300, 470)])[0])
    seen = [live(1390, 535), live(1200, 370)]
    assert click(d.run(1.5, seen)[0]).at == ClientPoint(x=1300, y=470)


def test_stuck_puts_the_target_right_before_going_round() -> None:
    d = Driver()
    click(d.see([live(1300, 470)]))
    seen = [live(1390, 535)]
    assert d.run(1.5, seen) == []  # only corrects the place
    assert click(d.see(seen)).reason.startswith(Rule.DETOUR_LEFT)


def test_the_way_of_the_obstacle_map_comes_before_the_sides() -> None:
    d = Driver(GatherParams(max_routes=2))
    target, way = [live(1300, 470)], (ClientPoint(x=960, y=620), ClientPoint(x=960, y=770))
    click(d.see(target))
    d.machine.click_sent()
    for _ in range(2):
        d.run(1.25, target)
        detour = click(d.see(target, route=way))
        assert (detour.reason.split(":")[0], detour.at) == (Rule.DETOUR_ROUTE, way[0])
        # It gets there (150 px down), so the next place shows where the first one did.
        d.run(0.75, target, shift=Shift(0, -50))
        assert click(d.run(0.5, target)[0]).at == way[0]
        d.run(0.75, target, shift=Shift(0, -50))
        d.run(0.75, target)
        # Back to where it was stuck, for the second round.
        d.run(1.0, target, shift=Shift(0, 75))
    d.run(1.25, target)
    assert click(d.see(target, route=way)).reason.startswith(Rule.DETOUR_LEFT)


def test_a_place_of_the_way_that_is_not_reached_asks_for_another_way() -> None:
    # In `recordings/i183/s31-01` it clicked on along the way without having moved (#183).
    d = Driver()
    target, way = [live(1300, 470)], (ClientPoint(x=960, y=620), ClientPoint(x=1300, y=620))
    click(d.see(target))
    d.run(1.25, target)
    click(d.see(target, route=way))
    d.machine.click_sent()
    assert d.see(target, shift=Shift(0, -20)) == Step()
    assert d.run(0.5, target) == []
    again = (ClientPoint(x=960, y=320), ClientPoint(x=1300, y=320))
    detour = click(d.see(target, route=again))
    assert detour.at == again[0]
    assert "stopped after 20 px" in detour.reason
    assert "try 2 of 4" in detour.reason


def test_gathering_that_starts_on_the_way_is_not_interrupted() -> None:
    # In `recordings/i183/s32-01` the last place of the way lay on the node itself (#183).
    d = Driver()
    target, way = [live(1300, 470)], (ClientPoint(x=960, y=620), ClientPoint(x=1300, y=620))
    click(d.see(target))
    d.run(1.25, target)
    click(d.see(target, route=way))
    note(d.see(target, game=GATHERING), DecisionKind.WAIT, Rule.WAIT_GATHERING)
    assert d.run(2.0, target, game=GATHERING) == []


WAY_BY_THE_TARGET = (
    ClientPoint(x=960, y=620),
    ClientPoint(x=1300, y=620),
    ClientPoint(x=1300, y=470),
)


def on_the_way(target: Box, shift: Shift) -> Driver:
    """Stuck on the way to the node at (1300, 470), it walked towards the first place of a way of
    three, by `shift` twice, and sees `target`. It has only just stopped."""
    d = Driver()
    click(d.see([live(1300, 470)]))
    d.machine.click_sent()
    d.run(1.25, [live(1300, 470)])
    click(d.see([live(1300, 470)], route=WAY_BY_THE_TARGET))
    d.machine.click_sent()
    for _ in range(2):
        assert d.see([target], shift=shift) == Step()
    return d


def test_a_target_close_by_is_clicked_before_the_way_ends() -> None:
    # `recordings/i193/s41-01` at 167.6 s: 148 px away, it clicked on along the way (#195).
    target = live(1080, 390)
    d = on_the_way(target, Shift(-110, -40))
    beside = click(d.run(0.5, [target])[0])
    assert beside.reason.startswith(f"{Rule.CLICK_BESIDE_WAY}: the target is in sight 144 px away")
    assert beside.at == ClientPoint(x=1080, y=390)
    note(d.see([target], game=GATHERING), DecisionKind.WAIT, Rule.WAIT_GATHERING)


@pytest.mark.parametrize(
    ("target", "shift"),
    [
        (live(1200, 390), Shift(-50, -40)),  # 253 px away
        (live(1080, 390, 0.3), Shift(-110, -40)),  # not sure that it is there
    ],
)
def test_a_target_far_off_or_not_in_sight_leaves_the_way_as_it_is(
    target: Box, shift: Shift
) -> None:
    d = on_the_way(target, shift)
    assert click(d.run(1.0, [target])[0]).reason.startswith(Rule.DETOUR_ROUTE)


def test_a_target_close_by_is_not_clicked_from_where_it_was_stuck() -> None:
    d = Driver()
    target = [live(1100, 470)]
    click(d.see(target))
    d.machine.click_sent()
    d.run(3.75, target)
    click(d.see(target, route=WAY_BY_THE_TARGET))
    d.machine.click_sent()
    d.see(target, shift=Shift(0, -20))
    again = click(d.run(1.0, target)[0])
    assert not again.reason.startswith(Rule.CLICK_BESIDE_WAY)


def test_a_target_close_by_is_clicked_from_the_way_only_once() -> None:
    target = live(1080, 390)
    d = on_the_way(target, Shift(-110, -40))
    assert click(d.run(0.5, [target])[0]).reason.startswith(Rule.CLICK_BESIDE_WAY)
    d.machine.click_sent()
    assert d.run(1.25, [target]) == []  # no walking, no cast bar: something stands between
    assert click(d.see([target], route=WAY_BY_THE_TARGET)).reason.startswith(Rule.DETOUR_ROUTE)
    d.machine.click_sent()
    d.see([target], shift=Shift(0, -60))
    d.see([target], shift=Shift(0, 60))
    assert not click(d.run(1.0, [target])[0]).reason.startswith(Rule.CLICK_BESIDE_WAY)


def at_the_end_of_the_way(boxes: Sequence[Box] = ()) -> tuple[Driver, Step]:
    """Stuck on the way to the node at (1080, 330), it walks a way that ends 95 px from it, where
    `boxes` are in view; the first step with a decision there."""
    d = Driver()
    target = [live(1080, 330)]
    click(d.see(target))
    d.machine.click_sent()
    d.run(1.25, target)
    click(d.see(target, route=(ClientPoint(x=1110, y=420),)))
    d.machine.click_sent()
    for _ in range(2):
        assert d.see(shift=Shift(-75, 25)) == Step()  # now it should show at (930, 380)
    return d, d.run(1.0, boxes)[0]


def test_a_target_the_character_hides_is_clicked_only_after_a_step_off_it() -> None:
    # `recordings/i183/s32-01` at 135.2 s: the click on the remembered place hit a rock (#184).
    d, step = at_the_end_of_the_way()
    off = click(step)
    assert off.reason.startswith(f"{Rule.STEP_OFF_TARGET}: at the end of the way, the target 95 px")
    assert off.at == ClientPoint(x=960, y=620)
    d.machine.click_sent()
    for _ in range(3):
        d.see([live(910, 260)], shift=Shift(0, -40))
    again = click(d.run(1.0, [live(910, 260)])[0])
    assert again.reason.startswith(Rule.CLICK_AFTER_DETOUR)
    assert again.at == ClientPoint(x=910, y=260)


def test_a_target_in_sight_is_clicked_without_a_step_off_it() -> None:
    _, step = at_the_end_of_the_way([live(935, 375)])
    at_once = click(step)
    assert at_once.reason.startswith(Rule.CLICK_BESIDE_WAY)
    assert at_once.at == ClientPoint(x=935, y=375)


def test_the_step_off_the_target_keeps_off_other_nodes() -> None:
    _, step = at_the_end_of_the_way([(STUMP, 965, 640, 0.8), (STUMP, 850, 590, 0.8)])
    assert click(step).at == ClientPoint(x=1066, y=576)


def test_it_steps_off_the_target_once_and_then_clicks_where_it_should_be() -> None:
    d, step = at_the_end_of_the_way()
    click(step)
    d.machine.click_sent()
    d.see(shift=Shift(0, -20))
    again = click(d.run(1.0)[0])  # stopped early: that says nothing about the way
    assert again.reason.startswith(Rule.CLICK_AFTER_DETOUR)
    assert again.at == ClientPoint(x=930, y=360)


def test_a_refused_step_off_the_target_clicks_it() -> None:
    d, step = at_the_end_of_the_way()
    click(step)
    d.machine.click_failed()
    assert "the step off the target was refused" in click(d.see()).reason


def test_gathering_that_starts_during_the_step_off_is_not_interrupted() -> None:
    d, step = at_the_end_of_the_way()
    click(step)
    note(d.see(game=GATHERING), DecisionKind.WAIT, Rule.WAIT_GATHERING)


@pytest.mark.parametrize("after_a_way", [True, False])
def test_a_refused_target_partly_behind_the_character_is_stepped_off_first(
    after_a_way: bool,
) -> None:
    """In the game (2026-12-29) what the character carries moved in front of the node: three clicks
    were refused in a row, and the run ended."""
    near = live(911, 410)
    if after_a_way:
        d, step = at_the_end_of_the_way([near])
    else:
        d = Driver()
        step = d.see([near], with_map=True)
    assert click(step).at == ClientPoint(x=911, y=410)
    d.machine.click_failed()
    aside = click(d.see([near], with_map=True))
    assert aside.reason.startswith(f"{Rule.STEP_OFF_TARGET}: the click on it was refused")
    assert "partly behind the character" in aside.reason
    d.machine.click_sent()
    d.see([live(911, 330)], shift=Shift(0, -80), with_map=True)
    d.see([live(911, 260)], shift=Shift(0, -70), with_map=True)
    (again,) = d.run(1.5, [live(911, 260)], with_map=True)
    assert click(again).at == ClientPoint(x=911, y=260)
    last = again
    for _ in range(3):  # only one step: after that refusals count as before
        d.machine.click_failed()
        last = d.see([live(911, 260)], with_map=True)
    assert last.finish
    note(last, DecisionKind.HAND_BACK, Rule.INPUT_REFUSED)


def test_a_refused_target_clear_of_the_character_is_clicked_again() -> None:
    d = Driver()
    click(d.see([live(1300, 470)], with_map=True))
    d.machine.click_failed()
    assert click(d.see([live(1300, 470)], with_map=True)).at == ClientPoint(x=1300, y=470)


def test_without_the_obstacle_map_it_never_steps_off_the_target() -> None:
    d = Driver()
    click(d.see([live(1080, 400)]))
    assert click(d.run(4.0, [live(1080, 400)])[0]).reason.startswith(Rule.DETOUR_LEFT)
    again = click(d.run(1.5)[0])  # the target is near and out of sight
    assert again.reason.startswith(Rule.CLICK_AFTER_DETOUR)


def beside_the_target() -> Driver:
    """It clicked the node at (1080, 400) and walked up to it."""
    d = Driver()
    click(d.see([live(1080, 400)], with_map=True))
    d.machine.click_sent()
    d.see([live(1005, 440)], shift=Shift(-75, 40), with_map=True)
    return d


def test_with_the_map_it_steps_off_a_clicked_target_it_hides_without_a_long_wait() -> None:
    # `recordings/i184/s34-01` at 398.5 s: it stood on the node for 4 s first (#188).
    d = beside_the_target()
    assert d.run(1.25, with_map=True) == []
    off = click(d.see(with_map=True))
    assert off.reason.startswith(f"{Rule.STEP_OFF_TARGET}: no walking for 1.5 s and no cast bar")
    assert d.query is not None
    assert off.at in d.query.places  # chosen by how much it looks like ground
    d.machine.click_sent()
    d.see([live(1005, 380)], shift=Shift(0, -60), with_map=True)
    again = click(d.run(1.0, [live(1005, 380)], with_map=True)[0])
    assert again.reason.startswith(Rule.CLICK_AFTER_DETOUR)
    assert again.at == ClientPoint(x=1005, y=380)
    # Once only: after that the usual wait for the cast bar, then a detour.
    d.machine.click_sent()
    assert d.run(2.5, with_map=True) == []


def test_a_target_in_sight_or_a_run_without_the_map_waits_for_the_cast_bar() -> None:
    d = beside_the_target()
    assert d.run(3.75, [live(1005, 440)], with_map=True) == []
    assert beside_the_target().run(3.75) == []


def off_the_top(d: Driver, boxes: Sequence[Box] = ()) -> Step:
    """Stuck, it walks a way that ends with the target at client (1080, 47)."""
    target = [live(1080, 330)]
    click(d.see(target))
    d.machine.click_sent()
    d.run(1.25, target)
    click(d.see(target, route=(ClientPoint(x=960, y=620),)))
    d.machine.click_sent()
    d.see(boxes, shift=Shift(0, -150), with_map=True)
    d.see(boxes, shift=Shift(0, -133), with_map=True)
    return d.run(1.0, boxes, with_map=True)[0]


def test_after_a_way_a_target_just_off_the_area_to_click_is_walked_to_first() -> None:
    # `recordings/i184/s36-01` at 2279.3 s: at y=47 with the limit at 90 it gave up (#188).
    d = Driver()
    closer = click(off_the_top(d))
    assert closer.reason.startswith(f"{Rule.WALK_CLOSER}: the target is at client (1080, 47)")
    assert closer.at == ClientPoint(x=1041, y=182)
    d.machine.click_sent()
    seen = [live(1000, 330)]
    d.see(seen, shift=Shift(-80, 283), with_map=True)
    again = click(d.run(1.0, seen, with_map=True)[0])
    assert again.reason.startswith(Rule.CLICK_AFTER_DETOUR)
    assert again.at == ClientPoint(x=1000, y=330)


def test_it_walks_closer_only_so_often_and_never_onto_another_node() -> None:
    d = Driver()
    click(off_the_top(d))
    d.machine.click_sent()
    d.see(shift=Shift(200, 0), with_map=True)  # it had to walk round something, and is no nearer
    assert click(d.run(1.0, with_map=True)[0]).reason.startswith(Rule.WALK_CLOSER)
    d.machine.click_sent()
    d.see(shift=Shift(-200, 0), with_map=True)
    note(d.run(1.0, with_map=True)[0], DecisionKind.GIVE_UP, Rule.TARGET_OFF_SCREEN)
    note(
        off_the_top(Driver(), [(STUMP, 1040, 190, 0.8)]),
        DecisionKind.GIVE_UP,
        Rule.TARGET_OFF_SCREEN,
    )


def test_a_cast_bar_on_a_side_detour_changes_nothing() -> None:
    d = Driver()  # without the obstacle map
    target = [live(1300, 470)]
    click(d.see(target))
    assert click(d.run(1.5, target)[0]).reason.startswith(Rule.DETOUR_LEFT)
    d.see(target, game=GATHERING)
    assert d.machine.mode is Mode.DETOUR


def test_a_refused_click_does_not_mean_something_stands_there() -> None:
    d = Driver()
    target, way = [live(1300, 470)], (ClientPoint(x=960, y=620), ClientPoint(x=1300, y=620))
    click(d.see(target))
    d.run(1.25, target)
    click(d.see(target, route=way))
    d.machine.click_failed()
    steps = d.run(1.0, target)
    assert d.route_query is None
    assert click(steps[0]).at == way[0]  # once more


def test_what_the_map_is_asked() -> None:
    d = Driver()
    target, way = [live(1300, 470)], (ClientPoint(x=960, y=620), ClientPoint(x=1300, y=620))
    click(d.see(target))
    d.run(0.5, target)
    assert d.route_query is None  # not still for long enough
    d.run(0.75, target)
    goal = ClientPoint(x=1300, y=470)
    assert d.route_query == RouteQuery(goal, goal)
    click(d.see(target, route=way))
    assert d.run(0.5, target) == []
    d.run(0.25, target)
    assert d.route_query == RouteQuery(goal, way[0])  # what stopped it stands on the way there


FAR_WAY = (ClientPoint(x=960, y=620), ClientPoint(x=960, y=700))
"""Its second place shows 80 px below the character once it is at the first one: on itself."""


def at_the_first_place(way: tuple[ClientPoint, ...]) -> Driver:
    """Stuck on the way to the node at (1500, 470), it walked to the first place of `way`."""
    d = Driver()
    click(d.see([live(1500, 470)]))
    d.machine.click_sent()
    d.run(1.25, [live(1500, 470)])
    click(d.see([live(1500, 470)], route=way))
    d.machine.click_sent()
    assert d.see(shift=Shift(0, -150)) == Step()
    assert d.see() == Step()
    assert d.route_query is None
    return d


def test_a_next_place_on_the_character_is_worked_out_anew() -> None:
    # `recordings/i197/s43-01` at 547 s: such a click is refused or does not walk (#199).
    d = at_the_first_place(FAR_WAY)
    anew = (ClientPoint(x=1200, y=600), ClientPoint(x=1400, y=470))
    step = d.see(route=anew)
    assert d.route_query == RouteQuery(ClientPoint(x=1500, y=320), None)
    assert click(step).at == anew[0]
    assert "worked out anew 1 of 4" in click(step).reason


def test_a_next_place_off_the_character_is_clicked_as_planned() -> None:
    d = at_the_first_place((ClientPoint(x=960, y=620), ClientPoint(x=1200, y=700)))
    step = d.see()
    assert d.route_query is None
    assert click(step).at == ClientPoint(x=1200, y=550)


def test_the_way_is_worked_out_anew_only_so_often() -> None:
    d = at_the_first_place(FAR_WAY)
    for _ in range(4):
        assert "worked out anew" in click(d.see(route=FAR_WAY)).reason
        d.machine.click_sent()
        assert d.see(shift=Shift(0, -150)) == Step()
        assert d.see() == Step()
    planned = click(d.see())
    assert d.route_query is None
    assert planned.reason.startswith(f"{Rule.DETOUR_ROUTE}: next place of the way")


def test_a_refused_place_of_the_way_is_kept_off() -> None:
    # In `recordings/i197/s43-01` at 743.6 s an animal walked there: the second click hit it (#199).
    d = at_the_first_place((ClientPoint(x=960, y=620), ClientPoint(x=1200, y=700)))
    refused = click(d.see()).at
    d.machine.click_failed()
    anew = (ClientPoint(x=1100, y=650), ClientPoint(x=1400, y=470))
    step = d.see(route=anew)
    assert d.route_query == RouteQuery(ClientPoint(x=1500, y=320), None, (refused,))
    assert click(step).at == anew[0]


def test_places_that_are_taken_are_all_kept_off_and_do_not_end_the_run() -> None:
    # Two moas stood on the way in `recordings/i199/s45-01` (#201).
    d = at_the_first_place((ClientPoint(x=960, y=620), ClientPoint(x=1200, y=700)))
    places = [click(d.see()).at]
    for n in range(4):
        d.machine.click_failed(taken=True)
        way = (ClientPoint(x=1100 + 40 * n, y=650), ClientPoint(x=1400, y=470))
        step = d.see(route=way)
        assert d.route_query == RouteQuery(ClientPoint(x=1500, y=320), None, tuple(places))
        assert click(step).at == way[0]
        places.append(way[0])
    # That was as often as it may; then the sides, and at last the node is given up.
    seen: list[str] = []
    for _ in range(5):
        d.machine.click_failed(taken=True)
        decision = only(d.see())
        seen.append(decision.reason.split(":")[0])
        if isinstance(decision, Note):
            break
    assert seen[-1] == Rule.DETOUR_FAILED


def test_a_way_after_being_stopped_keeps_off_the_places_taken_before() -> None:
    d = at_the_first_place((ClientPoint(x=960, y=620), ClientPoint(x=1200, y=700)))
    taken = click(d.see()).at
    d.machine.click_failed(taken=True)
    anew = (ClientPoint(x=1300, y=650), ClientPoint(x=1400, y=470))
    click(d.see(route=anew))
    d.machine.click_sent()
    d.run(0.75)  # it does not get anywhere
    assert d.route_query == RouteQuery(ClientPoint(x=1500, y=320), anew[0], (taken,))


def test_a_step_off_that_is_taken_says_nothing_about_the_place_it_stands_on() -> None:
    d, step = at_the_end_of_the_way()
    assert click(step).reason.startswith(Rule.STEP_OFF_TARGET)
    d.machine.click_failed(taken=True)
    click(d.see([live(930, 380)]))
    d.machine.click_sent()
    d.run(3.0, [live(930, 380)])
    assert d.route_query is not None
    assert d.route_query.avoid == ()


def test_a_step_off_that_is_taken_before_any_detour_keeps_the_target() -> None:
    d = Driver()
    click(d.see([live(1040, 420)], with_map=True))
    d.machine.click_sent()
    off = click(d.run(1.75, with_map=True)[0])  # beside the node, hiding it
    assert off.reason.startswith(Rule.STEP_OFF_TARGET)
    d.machine.click_failed(taken=True)
    again = click(d.see(with_map=True))
    assert again.reason.startswith(Rule.CLICK_AFTER_DETOUR)
    d.machine.click_sent()
    later = [only(s).reason.split(":")[0] for s in d.run(12.0, with_map=True)]
    assert later[0] in (Rule.DETOUR_LEFT, Rule.DETOUR_RIGHT)  # on to the counted tries
    assert Rule.CLICK_NEAREST_NODE not in later


def test_a_place_that_is_taken_counts_when_it_is_not_on_the_way_round() -> None:
    d = Driver()
    assert d.run(3.0) != []
    for _ in range(3):
        d.machine.click_failed(taken=True)
    note(d.see(), DecisionKind.HAND_BACK, Rule.INPUT_REFUSED)


def test_a_node_with_an_animal_at_it_is_left_alone_for_a_moment() -> None:
    d = Driver()  # as in `recordings/i201/s51-01` at 712.9 s (#203)
    both = [live(1100, 470), live(700, 300)]
    assert click(d.see(both)).at == ClientPoint(x=1100, y=470)
    d.machine.click_failed(taken=True, node=True)
    assert click(d.see(both)).at == ClientPoint(x=700, y=300)  # the other one meanwhile

    d = Driver()
    click(d.see(both[:1]))
    d.machine.click_failed(taken=True, node=True)
    again = [s for s in d.run(2.5, both[:1]) if isinstance(s.decisions[0], Click)]
    assert click(again[0]).at == ClientPoint(x=1100, y=470)  # and this one again


def test_a_node_an_animal_stays_at_is_given_up_without_ending_the_run() -> None:
    d = Driver()
    tries = 0
    given_up: list[str] = []
    for _ in range(200):
        for decision in d.see([live(1100, 470)]).decisions:
            if isinstance(decision, Click):
                if decision.ground:
                    d.machine.click_sent()
                    continue
                tries += 1
                d.machine.click_failed(taken=True, node=True)
            elif decision.kind is DecisionKind.GIVE_UP:
                given_up.append(decision.reason)
            elif decision.kind is DecisionKind.HAND_BACK:
                assert decision.reason.startswith(Rule.NO_NODES_IN_VIEW)
    assert tries == d.params.max_occupied
    (why,) = given_up
    assert "5 times the pointer showed something else than the node" in why
    assert d.machine.mode is Mode.FINISHED


def test_a_node_given_up_for_an_animal_is_counted_afresh_later() -> None:
    d = Driver(GatherParams(blacklist_ttl_s=5.0, no_nodes_s=60.0))
    tries: list[float] = []
    while len(tries) < 8:
        for decision in d.see([live(1100, 470)]).decisions:
            if isinstance(decision, Click):
                tries.append(d.t)
                d.machine.click_failed(taken=True, node=True)
    waits = [round(b - a) for a, b in itertools.pairwise(tries)]
    assert waits == [2, 2, 2, 2, 5, 2, 2]


def test_an_animal_at_a_node_after_a_detour_does_not_count_as_a_refusal() -> None:
    d = at_the_first_place((ClientPoint(x=960, y=620), ClientPoint(x=1200, y=700)))
    click(d.see())
    d.machine.click_failed(taken=True, node=True)
    assert d.machine.mode is Mode.SEEK


def test_only_clicks_on_a_node_are_not_meant_for_the_ground() -> None:
    d = Driver()
    assert not click(d.see([live(1300, 470)])).ground
    assert click(d.run(1.5, [live(1300, 470)])[0]).ground


def test_a_refused_place_with_no_way_past_it_is_not_clicked_again() -> None:
    d = at_the_first_place((ClientPoint(x=960, y=620), ClientPoint(x=1200, y=700)))
    refused = click(d.see()).at
    d.machine.click_failed()
    aside = click(d.see(route_note="the obstacle map has no way"))
    assert aside.reason.startswith((Rule.DETOUR_LEFT, Rule.DETOUR_RIGHT))
    assert aside.at != refused


def test_the_wait_for_walking_starts_when_the_click_goes_out() -> None:
    # `recordings/i199/s44-01` at 155.4 s: called stopped 0.3 s after the click (#199).
    d = Driver()
    target, way = [live(1300, 470)], (ClientPoint(x=960, y=620), ClientPoint(x=1300, y=620))
    click(d.see(target))
    d.run(1.25, target)
    click(d.see(target, route=way))
    d.machine.click_sent(T0 + round((d.t + 0.6) * 1e9))
    assert d.run(1.0, target) == []
    assert d.route_query is None
    d.run(0.5, target)
    assert d.route_query == RouteQuery(ClientPoint(x=1300, y=470), way[0])


def test_beside_the_target_nothing_stopped_the_character() -> None:
    d = Driver()
    click(d.see([live(1010, 470)]))
    d.run(1.25, [live(1010, 470)])
    assert d.route_query == RouteQuery(ClientPoint(x=1010, y=470), None)


def test_a_refused_detour_counts_as_tried_and_both_refused_give_up() -> None:
    # In `recordings/i142/s27-11` the point lay on a moving mount: the same side five times (#171).
    d = Driver()
    target = [live(1300, 470)]
    click(d.see(target))
    d.machine.click_sent()
    assert click(d.run(1.5, target)[0]).reason.startswith(Rule.DETOUR_LEFT)
    d.machine.click_failed()
    assert click(d.see(target)).reason.startswith(Rule.DETOUR_RIGHT)
    d.machine.click_failed()
    note(d.see(target), DecisionKind.GIVE_UP, Rule.DETOUR_FAILED)
    note(d.see(target), DecisionKind.WAIT, Rule.CONFIRM_NO_NODES)  # blacklisted


def test_a_refused_click_after_a_detour_keeps_the_sides_tried() -> None:
    d = Driver()
    target = [live(1300, 470)]
    click(d.see(target))
    click(d.run(1.5, target)[0])  # left
    d.machine.click_sent()
    click(d.run(1.5, target)[0])
    d.machine.click_failed()
    assert click(d.see(target)).reason.startswith(Rule.CLICK_AFTER_DETOUR)
    d.machine.click_sent()
    assert click(d.run(1.5, target)[0]).reason.startswith(Rule.DETOUR_RIGHT)


def test_the_walk_to_a_detour_point_has_a_limit() -> None:
    d = Driver()
    target = [live(1300, 470)]
    click(d.see(target))
    click(d.run(1.5, target)[0])
    assert d.run(5.75, target, shift=None) == []  # it never seems to stop
    assert click(d.see(target, shift=None)).reason.startswith(Rule.CLICK_AFTER_DETOUR)


def test_a_far_target_keeps_the_detour_point_near() -> None:
    d = Driver()
    click(d.see([live(1560, 470)]))  # 600 px: the middle would be 300 px along the way
    detour = click(d.run(1.5, [live(1560, 470)])[0])
    assert detour.at == ClientPoint(x=1160, y=320)


@pytest.mark.parametrize("already_mounted", [False, True])
def test_getting_on_a_mount_by_a_detour_hands_back(already_mounted: bool) -> None:
    d = Driver()
    target = [live(1300, 470)]
    click(d.see(target, mounted=already_mounted))
    d.run(1.25, target)
    click(d.see(target, mounted=already_mounted))
    step = d.see(target, mounted=True)
    assert step.finish is not already_mounted
    if not already_mounted:
        note(step, DecisionKind.HAND_BACK, Rule.MOUNTED_BY_MISTAKE)


def test_the_detour_points_lie_on_both_sides_of_the_way() -> None:
    d = Driver()
    click(d.see([live(1300, 470)]))
    left = click(d.run(1.5, [live(1300, 470)])[0])
    d.run(1.5, [live(1300, 470)])
    right = click(d.run(1.5, [live(1300, 470)])[0])
    assert (left.at, right.at) == (ClientPoint(x=1130, y=320), ClientPoint(x=1130, y=620))


def test_the_blacklist_is_by_world_position_not_screen_position() -> None:
    d = Driver()
    give_up_after_both_detours(d)  # the node at world (340, 0)
    # The character walks 100 px right: the picture pans 100 px left.
    d.see(shift=Shift(-100, 0))
    # The given-up node now shows at client x 1200; a new node shows where it used to be.
    step = d.see([live(1200, 470), live(1300, 470)])
    assert click(step).at == ClientPoint(x=1300, y=470)


def test_the_blacklist_expires() -> None:
    d = Driver(GatherParams(blacklist_ttl_s=10))
    give_up_after_both_detours(d)
    now = T0 + round(d.t * 1e9)
    place = WorldPoint(340, 0)
    assert d.machine.blacklist.blocks(place, now + 9 * 10**9)
    assert not d.machine.blacklist.blocks(place, now + 10 * 10**9)


def test_too_many_give_ups_in_a_row_hand_back() -> None:
    d = Driver(GatherParams(max_give_ups=2))
    give_up_after_both_detours(d, 1300, 470)
    step = give_up_after_both_detours(d, 700, 300)
    assert step.finish
    assert [n.kind for n in step.decisions if isinstance(n, Note)] == [
        DecisionKind.GIVE_UP,
        DecisionKind.HAND_BACK,
    ]
    note(step, DecisionKind.HAND_BACK, Rule.TOO_MANY_GIVE_UPS)


def test_a_target_out_of_view_after_a_detour_is_given_up() -> None:
    d = Driver()
    click(d.see([live(1300, 470)]))
    click(d.run(1.5, [live(1300, 470)])[0])  # detour left
    d.see(shift=Shift(1000, 0))  # walked far left: the target is now off the right edge
    steps = d.run(1.5)
    note(steps[0], DecisionKind.GIVE_UP, Rule.TARGET_OFF_SCREEN)


def test_clicking_again_snaps_to_the_detected_node() -> None:
    d = Driver()
    click(d.see([live(1300, 470)]))
    click(d.run(1.5, [live(1300, 470)])[0])
    # The estimate drifted: the node is detected 30 px from where it should be.
    (step,) = d.run(1.5, [live(1330, 450)])
    again = click(step)
    assert again.at == ClientPoint(x=1330, y=450)
    assert "matched a live node" in again.reason


# --- whatever the mode: transitions, the watchdog, the user's states (criterion 9) -----------


@pytest.mark.parametrize(
    ("client", "game", "rule"),
    [
        (IN_GAME, ENGAGED, Rule.ENGAGED),
        (IN_GAME, OCCLUDED, Rule.OCCLUDED),
        (LOGIN, None, Rule.DROPPED_TO_LOGIN),
        (CHARACTER_SELECT, None, Rule.DROPPED_TO_LOGIN),
    ],
)
def test_states_that_need_the_user_hand_back_at_once(
    client: str, game: str | None, rule: Rule
) -> None:
    d = Driver()
    walk_and_gather(d)
    step = d.see(game=game, client=client)
    assert step.finish
    note(step, DecisionKind.HAND_BACK, rule)


def test_the_errand_outlives_the_hand_back() -> None:
    """The fight rules remember where gathering stopped and at which node (#139)."""
    d = Driver()
    assert d.machine.errand == Errand(d.machine.position, None)
    walk_and_gather(d)
    before = d.machine.errand
    assert before.target is not None
    assert d.see(game=ENGAGED).finish
    assert d.machine.errand == before


@pytest.mark.parametrize(
    ("client", "game"),
    [(IN_GAME, None), (None, None), (LOADING, None)],
    ids=["game-unknown", "client-unknown", "loading"],
)
def test_a_transition_is_waited_out_without_input(client: str | None, game: str | None) -> None:
    d = Driver()
    click(d.see([live(1200, 400)]))
    note(d.see(client=client, game=game), DecisionKind.WAIT, Rule.WAIT_TRANSITION)
    assert d.run(20.0, [live(1200, 400)], client=client, game=game) == []  # once only
    # Settled again: looked at afresh (the old target is forgotten) and clicked.
    assert click(d.see([live(1200, 400)])).reason.startswith(Rule.CLICK_NEAREST_NODE)


def test_a_transition_longer_than_30_s_hands_back() -> None:
    d = Driver()
    d.see([live(1200, 400)])
    steps = d.run(30.5, client=None, game=None)  # unknown from 0.5 s: 30 s at 30.5 s
    assert len(steps) == 2  # the wait, then the watchdog
    note(steps[-1], DecisionKind.HAND_BACK, Rule.TRANSITION_WATCHDOG)
    assert steps[-1].finish
    assert d.params.watchdog_timeout_s == 30.0  # Issue #89, decision 1


def test_a_cast_that_is_not_gathering_is_waited_out_up_to_its_limit() -> None:
    d = Driver(GatherParams(channeling_timeout_s=5))
    d.see([live(1200, 400)])
    note(d.see(game=CHANNELING), DecisionKind.WAIT, Rule.WAIT_CHANNELING)
    assert d.run(4.5, game=CHANNELING) == []
    (step,) = d.run(0.5, game=CHANNELING)
    note(step, DecisionKind.HAND_BACK, Rule.CHANNELING_TOO_LONG)


def test_no_click_while_unsettled() -> None:
    d = Driver()
    for client, game in ((IN_GAME, None), (None, None), (LOADING, None), (IN_GAME, CHANNELING)):
        for step in d.run(2.0, [live(1200, 400)], client=client, game=game):
            assert not any(isinstance(x, Click) for x in step.decisions)


def test_bad_params_are_refused() -> None:
    with pytest.raises(ValueError, match="positive"):
        GatherParams(stuck_s=0)
    with pytest.raises(ValueError, match="at least 1"):
        GatherParams(max_give_ups=0)
    with pytest.raises(ValueError, match="at least 1"):
        GatherParams(max_refused_clicks=0)
    with pytest.raises(ValueError, match="margin"):
        GatherParams(side_margin=-0.1)


def test_the_click_area_leaves_out_the_hud_and_the_minimap() -> None:
    assert clickable(960, 470)
    assert not clickable(960, 50)  # name plates
    assert not clickable(960, 1000)  # skill bar
    assert not clickable(1700, 850)  # minimap


# --- motion and the blacklist ----------------------------------------------------------------


def texture(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, size=(270, 480), dtype=np.uint8)
    grey = np.kron(small, np.ones((4, 4), dtype=np.uint8))  # 1080 x 1920, blocky like ground
    return np.dstack([grey, grey, grey, np.full_like(grey, 255)])


def test_the_pan_estimator_finds_how_far_the_picture_moved() -> None:
    pan = PanEstimator()
    image = texture()
    assert pan.update(image) is None  # nothing to compare with yet
    moved = np.roll(image, shift=(-16, 24), axis=(0, 1))  # 24 px right, 16 px up
    shift = pan.update(moved)
    assert shift is not None
    assert shift.dx == pytest.approx(24, abs=1.5)
    assert shift.dy == pytest.approx(-16, abs=1.5)
    still = pan.update(moved)
    assert still is not None
    assert still.length < 0.5


def test_the_pan_estimator_needs_the_calibrated_size() -> None:
    pan = PanEstimator()
    small = texture()[:540, :960]
    assert pan.update(small) is None
    assert pan.update(small) is None


def test_the_pan_estimator_can_be_reset() -> None:
    pan = PanEstimator()
    pan.update(texture())
    pan.reset()
    assert pan.update(texture()) is None


def test_the_odometer_walks_against_the_picture() -> None:
    odometer = Odometer(ClientPoint(x=960, y=470))
    odometer.add(Shift(-30, 10))  # picture moved left and down: walked right and up
    odometer.add(None)
    assert odometer.position == WorldPoint(30, -10)
    assert odometer.gaps == 1
    place = odometer.to_world(ClientPoint(x=1000, y=500))
    assert place == WorldPoint(70, 20)
    assert odometer.to_client(place) == (1000, 500)


def test_the_blacklist_blocks_near_places_until_they_expire() -> None:
    blacklist = Blacklist(ttl_s=10, radius_px=60)
    blacklist.add(WorldPoint(100, 100), now_ns=0)
    assert blacklist.blocks(WorldPoint(140, 130), now_ns=0)
    assert not blacklist.blocks(WorldPoint(200, 100), now_ns=0)
    assert not blacklist.blocks(WorldPoint(100, 100), now_ns=10 * 10**9)
    assert blacklist.entries(now_ns=10 * 10**9) == ()
    with pytest.raises(ValueError, match="positive"):
        Blacklist(ttl_s=0, radius_px=1)


def test_the_odometer_can_look_ahead_without_moving() -> None:
    odometer = Odometer(ClientPoint(x=960, y=470))
    odometer.add(Shift(-30, 10))
    assert odometer.after(Shift(-10, 0)).position == WorldPoint(40, -10)
    assert odometer.after(None).gaps == 1
    assert odometer.position == WorldPoint(30, -10)
    assert odometer.gaps == 0


# --- the likeness to the ground (#113) ---------------------------------------------------------


SAND, ROCK = (60, 180, 230), (90, 110, 190)
"""BGR colours."""


def ground_picture() -> np.ndarray:
    """Sand on the left half, rock on the right half; a little noise."""
    image = np.zeros((1080, 1920, 4), dtype=np.uint8)
    image[:, :960, :3] = SAND
    image[:, 960:, :3] = ROCK
    noise = np.random.default_rng(3).integers(0, 6, size=(1080, 1920, 1), dtype=np.uint8)
    image[:, :, :3] += noise
    return image


def test_the_same_ground_is_alike_and_a_rock_is_not() -> None:
    sand, rock = ClientPoint(x=300, y=300), ClientPoint(x=1500, y=300)
    ground = tuple(ClientPoint(x=x, y=200) for x in (100, 500, 800))
    alike = likeness(ground_picture(), GroundQuery((sand, rock), ground))
    assert alike[sand] > 0.9
    assert alike[rock] < 0.1


def test_one_bad_ground_place_does_not_count() -> None:
    sand, rock = ClientPoint(x=300, y=300), ClientPoint(x=1500, y=300)
    ground = (ClientPoint(x=100, y=200), ClientPoint(x=1200, y=200), ClientPoint(x=500, y=200))
    alike = likeness(ground_picture(), GroundQuery((sand, rock), ground))
    assert alike[sand] > alike[rock]


def test_places_not_wholly_in_the_picture_are_left_out() -> None:
    inside, edge = ClientPoint(x=40, y=40), ClientPoint(x=39, y=500)
    picture = ground_picture()
    assert list(likeness(picture, GroundQuery((inside, edge), (inside,)))) == [inside]
    assert likeness(picture, GroundQuery((inside,), (edge,))) == {}


# --- the loop ---------------------------------------------------------------------------------


class FakeIO:
    """Looks return the next frame each time the agent waits; calls are recorded in order."""

    def __init__(self, detections: Sequence[RawDetection] = ()) -> None:
        self.now_ns = T0
        self.frame_id = 0
        self.calls: list[str] = []
        self.clicks: list[ClientPoint] = []
        self.notes: list[tuple[DecisionKind, str]] = []
        self.answer = Clicked.SENT
        self._clock = SessionClock(lambda: self.now_ns)

    @property
    def clock(self) -> SessionClock:
        return self._clock

    def zone(self) -> str | None:
        return None

    def take_input(self) -> None:
        self.calls.append("take_input")

    def look(self) -> Look:
        self.frame_id += 1
        frame: Frame = make_frame(self.frame_id, self.now_ns, GEOMETRY)
        snapshot = StateSnapshot(
            snapshot_id=f"r/{self.frame_id}",
            run_id="r",
            ts=Timestamp(monotonic_ns=self.now_ns, session_ns=self.now_ns - T0),
            tree_version=8,
            frame=frame.meta.ref,
            path=path(),
            elements=(),
        )
        return Look(snapshot, frame)

    def click(self, look: Look, click: Click) -> Clicked:
        self.calls.append("click")
        self.clicks.append(click.at)
        return self.answer

    def record(
        self,
        look: Look,
        kind: DecisionKind,
        decision: str,
        reason: str,
        frames: tuple[FrameRef, ...],
        expect: str | None,
    ) -> None:
        self.calls.append(f"record:{kind.value}")
        self.notes.append((kind, reason))

    def wait(self, seconds: float) -> None:
        self.now_ns += 500_000_000  # half a second a look, whatever the tick asks


def test_the_loop_takes_input_and_hands_back_when_nothing_is_in_view() -> None:
    io = FakeIO()
    agent = GatherAgent(FakeNodeDetector(), tick_s=0)
    agent.run(io)
    assert io.calls == ["take_input", "record:wait", "click", "record:hand_back"]
    assert io.notes[-1][1].startswith(Rule.NO_NODES_IN_VIEW)
    assert agent.machine is not None
    assert agent.machine.mode is Mode.FINISHED


@pytest.mark.parametrize(("setting", "used"), [(None, True), ("1", True), ("0", False)])
def test_the_obstacle_map_is_used_unless_switched_off(
    monkeypatch: pytest.MonkeyPatch, setting: str | None, used: bool
) -> None:
    """On by default since Issue #205; `1` still works for older start commands."""
    monkeypatch.delenv(TERRAIN_VAR, raising=False)
    if setting is not None:
        monkeypatch.setenv(TERRAIN_VAR, setting)
    io = FakeIO()
    agent = GatherAgent(FakeNodeDetector(), tick_s=0)
    seen: set[bool] = set()

    def look_at_the_map(seconds: float) -> None:
        seen.add(agent.map is not None)
        FakeIO.wait(io, seconds)

    monkeypatch.setattr(io, "wait", look_at_the_map)
    agent.run(io)
    assert seen == {used}


def test_the_loop_clicks_what_the_detector_finds_and_retries_a_refused_click() -> None:
    io = FakeIO()
    io.answer = Clicked.REFUSED
    node = RawDetection(class_id=0, confidence=0.9, x1=1177, y1=373, x2=1223, y2=427)
    agent = GatherAgent(FakeNodeDetector(detections=[node]), tick_s=0)

    def stop_after_two_clicks(look: Look, click: Click) -> Clicked:
        io.clicks.append(click.at)
        if len(io.clicks) == 2:
            raise RuntimeError("enough")
        return Clicked.REFUSED

    io.click = stop_after_two_clicks
    with pytest.raises(RuntimeError, match="enough"):
        agent.run(io)
    assert io.clicks == [ClientPoint(x=1200, y=400)] * 2


def test_the_same_frame_after_the_picture_was_gone_gives_no_nodes() -> None:
    """E.g. a window minimized for a moment (#168, criterion 2): wait for a new frame, as before
    the loop was split (#140)."""
    io = FakeIO()
    node = RawDetection(class_id=0, confidence=0.9, x1=1177, y1=373, x2=1223, y2=427)
    detector = FakeNodeDetector(detections=[node])
    view = View(detector)
    first = io.look()
    seen = view.nodes(io, first)
    assert seen is not None
    assert view.nodes(io, first) is seen  # a repeat keeps its result

    assert view.nodes(io, Look(first.snapshot, None)) is None
    assert view.nodes(io, first) is None
    assert len(detector.seen) == 1
    assert view.nodes(io, io.look()) is not None
    assert len(detector.seen) == 2
