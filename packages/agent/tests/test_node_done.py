"""The node-done tracker, its labels, scoring and command (Issue #88).

These run in CI on hand-made snapshots and node observations; the run on the real clips is in
`test_node_done_real.py`.
"""

from collections.abc import Sequence
from pathlib import Path

import pytest

import agl_agent.node_done.__main__ as cli
from agl_agent.node_done import NodeDone, NodeDoneParams, NodeDoneTracker, Phase, RoundEnded
from agl_agent.node_done.labels import (
    CLIPS_FILE,
    EPISODES_FILE,
    INTERVALS_FILE,
    Episode,
    Interval,
    IntervalKind,
    LabelError,
    Outcome,
    load_labels,
)
from agl_agent.node_done.observe import Observed, read_cache, write_cache
from agl_agent.node_done.score import (
    Criteria,
    FalseKind,
    Verdict,
    format_results,
    format_summary,
    run_episode,
    summarise,
)
from agl_agent.state import (
    CLIENT_LAYER,
    GAME_LAYER,
    GATHERING,
    IN_GAME,
    OCCLUDED,
    OPERABLE,
    VISIBLE,
    WINDOW_LAYER,
)
from agl_contracts import (
    ClientBox,
    DetectedNode,
    FrameRef,
    LayerResult,
    NodeObservations,
    StateSnapshot,
    Timestamp,
)

LIVE = "ore_t3_tin_available"
STUMP = "ore_t3_tin_after"
T0 = 1_000_000_000_000  # monotonic ns of the click

type Box = tuple[str, float, float, float]
"""(label, centre x, centre y, confidence); boxes are 46x54 px like a tin node."""


def snapshot(
    frame_id: int, t_s: float, state: str | None, confidence: float = 0.99
) -> StateSnapshot:
    """A snapshot whose game layer reads `state` (None: the game layer is unknown)."""
    game = (
        LayerResult(layer=GAME_LAYER, matched=(), state=None, confidence=None)
        if state is None
        else LayerResult(layer=GAME_LAYER, matched=(state,), state=state, confidence=confidence)
    )
    ns = T0 + round(t_s * 1e9)
    return StateSnapshot(
        snapshot_id=f"c1/{frame_id}",
        run_id="c1",
        ts=Timestamp(monotonic_ns=ns, session_ns=ns - T0),
        tree_version=8,
        frame=FrameRef(frame_id=frame_id),
        path=(
            LayerResult(layer=WINDOW_LAYER, matched=(VISIBLE,), state=VISIBLE, confidence=1.0),
            LayerResult(layer=CLIENT_LAYER, matched=(IN_GAME,), state=IN_GAME, confidence=1.0),
            game,
        ),
        elements=(),
    )


def observations(frame_id: int, boxes: Sequence[Box] = ()) -> NodeObservations:
    nodes = [
        DetectedNode(
            label=label,
            box=ClientBox(x1=x - 23, y1=y - 27, x2=x + 23, y2=y + 27),
            confidence=confidence,
        )
        for label, x, y, confidence in boxes
    ]
    nodes.sort(key=lambda n: n.confidence, reverse=True)
    return NodeObservations(
        ts=Timestamp(monotonic_ns=T0, session_ns=0),
        frame=FrameRef(frame_id=frame_id),
        width=1920,
        height=1080,
        model="tin_ore_v2",
        model_version="sha256:b6952cec960e",
        min_confidence=0.25,
        inference_ms=10.0,
        nodes=tuple(nodes),
    )


type Step = tuple[int, float, str | None, Sequence[Box]]
"""(frame id, seconds after the click, game state, nodes)."""

NEAR: Box = (LIVE, 868, 502, 0.86)
"""The gathered node of #41 node 3: 102 px from the character."""
FAR: Box = (LIVE, 1197, 375, 0.93)
"""Another live node in the same picture: 252 px away."""


def feed(tracker: NodeDoneTracker, steps: Sequence[Step]) -> list[tuple[int, object]]:
    events: list[tuple[int, object]] = []
    for frame_id, t_s, state, boxes in steps:
        event = tracker.update(snapshot(frame_id, t_s, state), observations(frame_id, boxes))
        if event is not None:
            events.append((frame_id, event))
    return events


# --- the tracker --------------------------------------------------------------------------


def test_done_after_the_bar_goes_and_no_live_node_is_near_for_long_enough() -> None:
    tracker = NodeDoneTracker(T0)
    events = feed(
        tracker,
        [
            (1, 0.5, OPERABLE, [NEAR]),
            (2, 1.0, GATHERING, [NEAR]),
            (3, 1.5, GATHERING, [NEAR]),
            (4, 2.0, OPERABLE, [(STUMP, 870, 519, 0.8)]),
            (5, 2.25, OPERABLE, []),
            (6, 2.5, OPERABLE, [FAR]),
            (7, 2.75, OPERABLE, []),
        ],
    )
    assert [frame for frame, _ in events] == [6]
    done = events[0][1]
    assert isinstance(done, NodeDone)
    assert [f.frame_id for f in done.frames] == [3, 4, 6]
    assert done.settled_frames == 3
    assert done.settled_s == pytest.approx(0.5)
    assert done.confidence == pytest.approx(0.99)
    assert tracker.phase is Phase.DONE
    assert tracker.done is done


def test_waits_for_both_the_time_and_the_frame_count() -> None:
    slow = NodeDoneTracker(T0, NodeDoneParams(confirm_s=0.5, confirm_frames=3))
    steps: list[Step] = [
        (1, 1.0, GATHERING, [NEAR]),
        (2, 2.0, OPERABLE, []),
        (3, 3.0, OPERABLE, []),
    ]
    assert feed(slow, steps) == []  # 1 s, but only two frames
    assert [f for f, _ in feed(slow, [(4, 4.0, OPERABLE, [])])] == [4]

    quick = NodeDoneTracker(T0, NodeDoneParams(confirm_s=0.5, confirm_frames=2))
    steps = [(1, 1.0, GATHERING, [NEAR]), (2, 2.0, OPERABLE, []), (3, 2.1, OPERABLE, [])]
    assert feed(quick, steps) == []  # two frames, but 0.1 s
    assert [f for f, _ in feed(quick, [(4, 2.5, OPERABLE, [])])] == [4]


def test_a_short_pause_in_gathering_is_not_done() -> None:
    tracker = NodeDoneTracker(T0)
    events = feed(
        tracker,
        [
            (1, 1.0, GATHERING, [NEAR]),
            (2, 1.25, OPERABLE, []),  # e.g. the detector missed the node for a frame
            (3, 1.5, GATHERING, [NEAR]),
            (4, 1.75, OPERABLE, []),
            (5, 2.0, OPERABLE, [NEAR]),  # the node is back: the run starts over
            (6, 2.25, OPERABLE, []),
            (7, 2.5, OPERABLE, []),
        ],
    )
    assert events == []
    assert tracker.phase is Phase.SETTLING


def test_a_pause_with_the_node_still_live_is_one_round_ended() -> None:
    tracker = NodeDoneTracker(T0)
    events = feed(
        tracker,
        [
            (1, 1.0, GATHERING, [NEAR, FAR]),
            (2, 1.5, OPERABLE, [NEAR, FAR]),
            (3, 2.0, OPERABLE, [NEAR, FAR]),
            (4, 2.5, OPERABLE, [NEAR, FAR]),
        ],
    )
    assert len(events) == 1
    frame, event = events[0]
    assert frame == 3
    assert isinstance(event, RoundEnded)
    assert event.node.confidence == pytest.approx(
        0.86
    )  # the near one, not the more confident far one
    assert tracker.phase is Phase.SETTLING


def test_other_states_neither_confirm_nor_reset_a_run() -> None:
    tracker = NodeDoneTracker(T0)
    events = feed(
        tracker,
        [
            (1, 1.0, GATHERING, [NEAR]),
            (2, 1.25, OPERABLE, []),
            (3, 1.5, OCCLUDED, [NEAR]),
            (4, 1.6, None, []),
            (5, 1.75, OPERABLE, []),
        ],
    )
    assert [f for f, _ in events] == [5]
    done = events[0][1]
    assert isinstance(done, NodeDone)
    assert done.settled_frames == 2


def test_the_lowest_operable_confidence_of_the_run_is_the_events() -> None:
    tracker = NodeDoneTracker(T0)
    tracker.update(snapshot(1, 1.0, GATHERING), observations(1, [NEAR]))
    tracker.update(snapshot(2, 1.5, OPERABLE, 0.7), observations(2))
    event = tracker.update(snapshot(3, 2.0, OPERABLE, 0.9), observations(3))
    assert isinstance(event, NodeDone)
    assert event.confidence == pytest.approx(0.7)


def test_used_up_nodes_and_weak_or_distant_live_nodes_do_not_count() -> None:
    tracker = NodeDoneTracker(T0)
    assert tracker.live_node_near(observations(1, [(STUMP, 960, 470, 0.9)])) is None
    picky = NodeDoneTracker(T0, NodeDoneParams(min_node_confidence=0.5))
    assert picky.live_node_near(observations(1, [(LIVE, 960, 470, 0.4)])) is None
    assert tracker.live_node_near(observations(1, [(LIVE, 960 + 181, 470, 0.9)])) is None
    assert tracker.live_node_near(observations(1, [(LIVE, 960 + 179, 470, 0.9)])) is not None


def test_gives_up_when_gathering_never_starts() -> None:
    tracker = NodeDoneTracker(T0)
    assert feed(tracker, [(1, 5.0, OPERABLE, []), (2, 16.0, OPERABLE, [])]) == []
    assert tracker.phase is Phase.GAVE_UP
    assert feed(tracker, [(3, 17.0, GATHERING, [NEAR]), (4, 18.0, OPERABLE, [])]) == []


def test_nothing_happens_after_done() -> None:
    tracker = NodeDoneTracker(T0)
    feed(tracker, [(1, 1.0, GATHERING, []), (2, 1.5, OPERABLE, []), (3, 2.0, OPERABLE, [])])
    assert tracker.phase is Phase.DONE
    assert (
        feed(tracker, [(4, 3.0, GATHERING, []), (5, 4.0, OPERABLE, []), (6, 5.0, OPERABLE, [])])
        == []
    )


def test_a_second_snapshot_of_the_same_frame_is_not_another_frame() -> None:
    tracker = NodeDoneTracker(T0)
    tracker.update(snapshot(1, 1.0, GATHERING), observations(1, [NEAR]))
    assert tracker.update(snapshot(2, 1.5, OPERABLE), observations(2)) is None
    # the same frame 2 again, stamped later: it must not complete the 2-frame run
    assert tracker.update(snapshot(2, 2.0, OPERABLE), observations(2)) is None
    assert tracker.phase is Phase.SETTLING
    event = tracker.update(snapshot(3, 2.1, OPERABLE), observations(3))
    assert isinstance(event, NodeDone)
    assert event.settled_frames == 2


def test_the_snapshot_and_the_nodes_must_be_of_one_frame() -> None:
    tracker = NodeDoneTracker(T0)
    with pytest.raises(ValueError, match="same frame"):
        tracker.update(snapshot(1, 1.0, GATHERING), observations(2))


def test_params_are_checked() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        NodeDoneParams(radius_px=0)
    with pytest.raises(ValueError, match="must be positive"):
        NodeDoneParams(same_place_px=0)
    with pytest.raises(ValueError, match="must be positive"):
        NodeDoneParams(max_pan_px_s=0)
    with pytest.raises(ValueError, match="at least 1"):
        NodeDoneParams(confirm_frames=0)


# The game state and the nodes near the character, frame by frame, of the #41 node 3 clip
# (workbench run 20261223-082120-3d84, decision-00b68b7a4def, 2 fps JPEG), as the state tree
# (version 8) and tin_ore_v2 read them on 2026-12-23. The clip's JPEG makes the tree miss the
# cast bar between rounds (frames 9607-9670, 9763-9857, 9951-10014: the bar is on screen).
NODE_3: list[Step] = [
    (9356, 0.00, OPERABLE, [(LIVE, 555, 673, 0.79)]),
    (9387, 0.52, OPERABLE, [(LIVE, 555, 673, 0.80)]),
    (9419, 1.05, OPERABLE, [(LIVE, 586, 660, 0.82)]),
    (9450, 1.57, OPERABLE, [(LIVE, 700, 608, 0.92)]),
    (9481, 2.08, OPERABLE, [(LIVE, 809, 541, 0.95)]),
    (9512, 2.60, GATHERING, [NEAR]),
    (9544, 3.14, GATHERING, [FAR, NEAR]),
    (9576, 3.67, GATHERING, [FAR, NEAR]),
    (9607, 4.19, OPERABLE, [FAR, NEAR]),
    (9638, 4.70, OPERABLE, [FAR, NEAR]),
    (9670, 5.24, OPERABLE, [FAR, NEAR]),
    (9701, 5.75, GATHERING, [FAR, NEAR]),
    (9732, 6.27, GATHERING, [FAR, NEAR]),
    (9763, 6.79, OPERABLE, [FAR, NEAR]),
    (9795, 7.32, OPERABLE, [FAR, NEAR]),
    (9826, 7.84, OPERABLE, [FAR, NEAR]),
    (9857, 8.36, OPERABLE, [FAR, NEAR]),
    (9888, 8.88, GATHERING, [FAR, NEAR]),
    (9920, 9.41, GATHERING, [FAR, NEAR]),  # the node panel is not drawn
    (9951, 9.93, OPERABLE, [FAR, NEAR]),
    (9982, 10.44, OPERABLE, [FAR, NEAR]),
    (10014, 10.98, OPERABLE, [FAR, NEAR]),
    (10045, 11.49, OPERABLE, [FAR, (STUMP, 870, 519, 0.81)]),  # the panel reads 0/9
    (10076, 12.01, OPERABLE, [FAR, (STUMP, 870, 519, 0.80)]),
    (10107, 12.53, OPERABLE, [FAR, (STUMP, 870, 519, 0.83)]),
]


def with_neighbour(steps: Sequence[Step], neighbour: Box) -> list[Step]:
    """The steps with a made-up live node added from the first gathering frame on, where the
    camera stands still."""
    first = next(i for i, step in enumerate(steps) if step[2] == GATHERING)
    return [
        (f, t, state, [*boxes, neighbour] if i >= first else boxes)
        for i, (f, t, state, boxes) in enumerate(steps)
    ]


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (1010, 584),  # 124 px from the character, like the neighbour node_done missed (#106)
        (960, 550),  # 80 px: closer than the gathered node (97 px)
    ],
)
def test_node_3_with_a_live_neighbour_is_judged_at_the_same_frame(x: int, y: int) -> None:
    tracker = NodeDoneTracker(T0)
    events = feed(tracker, with_neighbour(NODE_3, (LIVE, x, y, 0.95)))
    assert [frame for frame, event in events if isinstance(event, RoundEnded)] == [9638, 9795, 9982]
    done = tracker.done
    assert done is not None
    assert [f.frame_id for f in done.frames] == [9920, 10045, 10076]
    assert done.neighbour is not None
    assert (done.neighbour.box.center.x, done.neighbour.box.center.y) == (x, y)


NEIGHBOUR: Box = (LIVE, 1010, 584, 0.95)


def test_a_node_hidden_before_the_bar_goes_is_judged_by_the_radius() -> None:
    # A name plate hides the gathered node while it is gathered; the neighbour stays live.
    tracker = NodeDoneTracker(T0)
    events = feed(
        tracker,
        [
            (1, 1.0, GATHERING, [NEAR, NEIGHBOUR]),
            (2, 1.5, GATHERING, [NEIGHBOUR]),
            (3, 2.0, OPERABLE, [NEIGHBOUR]),
            (4, 2.5, OPERABLE, [NEIGHBOUR]),
            (5, 3.0, OPERABLE, [NEIGHBOUR]),
        ],
    )
    assert [type(event) for _, event in events] == [RoundEnded]
    assert tracker.done is None
    # With no neighbour nothing tells hidden from used up: done, as before #106.
    alone = NodeDoneTracker(T0)
    feed(alone, [(1, 1.0, GATHERING, []), (2, 1.5, OPERABLE, []), (3, 2.0, OPERABLE, [])])
    assert alone.done is not None
    assert alone.done.neighbour is None


def test_walking_off_from_a_live_node_with_a_neighbour_is_not_done() -> None:
    # The picture moves 60 px a frame: no node is where it stood, and both are still live.
    def shifted(box: Box, dx: float) -> Box:
        return (box[0], box[1] + dx, box[2], box[3])

    tracker = NodeDoneTracker(T0)
    events = feed(
        tracker,
        [
            (1, 1.0, GATHERING, [NEAR, NEIGHBOUR]),
            (2, 1.5, OPERABLE, [shifted(NEAR, 60), shifted(NEIGHBOUR, 60)]),
            (3, 2.0, OPERABLE, [shifted(NEAR, 120), shifted(NEIGHBOUR, 120)]),
        ],
    )
    assert [type(event) for _, event in events] == [RoundEnded]


def test_a_live_node_panning_over_the_place_of_a_stump_is_not_done() -> None:
    # Gathering is cancelled and the character walks off at 100 px/s: the node, still live,
    # crosses the place where a stump stood.
    x, y = NEAR[1], NEAR[2]
    steps: list[Step] = [(1, 1.0, GATHERING, [NEAR, (STUMP, x + 90, y, 0.8)])]
    for i in range(1, 7):
        dx = 25 * i
        boxes: list[Box] = [(LIVE, x + dx, y, 0.86), (STUMP, x + 90 + dx, y, 0.8)]
        steps.append((1 + i, 1.0 + 0.25 * i, OPERABLE, boxes))
    tracker = NodeDoneTracker(T0)
    feed(tracker, steps)
    assert tracker.done is None


def test_a_neighbour_jittering_out_of_the_radius_has_not_vanished() -> None:
    tracker = NodeDoneTracker(T0)
    events = feed(
        tracker,
        [
            (1, 1.0, GATHERING, [NEAR, (LIVE, 960 + 179, 470, 0.9)]),
            (2, 1.5, OPERABLE, [NEAR, (LIVE, 960 + 182, 470, 0.9)]),
            (3, 2.0, OPERABLE, [NEAR, (LIVE, 960 + 182, 470, 0.9)]),
        ],
    )
    assert [type(event) for _, event in events] == [RoundEnded]


def test_a_neighbour_that_grew_back_from_a_stump_is_known() -> None:
    tracker = NodeDoneTracker(T0)
    feed(
        tracker,
        [
            (1, 1.0, GATHERING, [NEAR, (STUMP, 1010, 598, 0.8)]),
            (2, 1.5, OPERABLE, [(STUMP, 870, 519, 0.8), NEIGHBOUR]),
            (3, 2.0, OPERABLE, [(STUMP, 870, 519, 0.8), NEIGHBOUR]),
        ],
    )
    assert tracker.done is not None


def test_a_new_stump_tells_that_a_hidden_node_is_used_up() -> None:
    # The hover tooltip hides the gathered node (node_done_holdout_v2, s21-01).
    tracker = NodeDoneTracker(T0)
    feed(
        tracker,
        [
            (1, 1.0, GATHERING, [NEIGHBOUR]),
            (2, 1.5, OPERABLE, [NEIGHBOUR, (STUMP, 870, 519, 0.38)]),
            (3, 2.0, OPERABLE, [NEIGHBOUR, (STUMP, 870, 519, 0.44)]),
        ],
    )
    done = tracker.done
    assert done is not None
    assert [f.frame_id for f in done.frames] == [1, 2, 3]
    assert done.neighbour is not None


@pytest.mark.parametrize(
    "stump",
    [
        (STUMP, 870, 519, 0.8),  # seen while gathering, missed in the last gathering frame
        (STUMP, 960 + 181, 470, 0.8),  # not near the character
    ],
)
def test_an_old_or_distant_stump_does_not_tell_that_a_hidden_node_is_used_up(stump: Box) -> None:
    old = [NEIGHBOUR, (STUMP, 870, 519, 0.8)]
    tracker = NodeDoneTracker(T0)
    events = feed(
        tracker,
        [
            (1, 1.0, GATHERING, old),
            (2, 1.5, GATHERING, [NEIGHBOUR]),
            (3, 2.0, OPERABLE, [NEIGHBOUR, stump]),
            (4, 2.5, OPERABLE, [NEIGHBOUR, stump]),
        ],
    )
    assert [type(event) for _, event in events] == [RoundEnded]


def panned(box: Box, dx: float) -> Box:
    return (box[0], box[1] + dx, box[2], box[3])


@pytest.mark.parametrize("others", [[], [(STUMP, 600, 300, 0.8)]])
def test_walking_off_until_the_live_node_is_far_is_not_done(others: list[Box]) -> None:
    # Gathering is broken off; the node is still live but leaves the radius (s21-10 of v2).
    before = [NEAR, *others]
    tracker = NodeDoneTracker(T0)
    events = feed(
        tracker,
        [
            (1, 1.0, GATHERING, before),
            (2, 1.5, OPERABLE, [panned(b, -100) for b in before]),
            (3, 2.0, OPERABLE, [panned(b, -140) for b in before]),
            (4, 2.5, OPERABLE, [panned(b, -140) for b in before]),
        ],
    )
    assert [type(event) for _, event in events] == [RoundEnded]
    assert tracker.done is None


def test_walking_off_past_the_place_of_another_node_is_followed() -> None:
    # Halfway one live node stands where the other stood; the shift must not be lost there.
    before: list[Box] = [(LIVE, 900, 520, 0.9), (LIVE, 1010, 520, 0.9), (STUMP, 700, 300, 0.8)]
    tracker = NodeDoneTracker(T0)
    steps: list[Step] = [(1, 1.0, GATHERING, before)]
    steps += [
        (1 + i, 1.0 + 0.25 * i, OPERABLE, [panned(b, 50 * i) for b in before]) for i in range(1, 8)
    ]
    feed(tracker, steps)
    assert tracker.done is None


def test_losing_every_node_while_walking_off_decides_nothing() -> None:
    tracker = NodeDoneTracker(T0)
    events = feed(
        tracker,
        [
            (1, 1.0, GATHERING, [NEAR]),
            (2, 1.25, OPERABLE, [panned(NEAR, -60)]),
            (3, 1.5, OPERABLE, []),
            (4, 2.0, OPERABLE, []),
            (5, 2.5, OPERABLE, []),
        ],
    )
    assert events == []


def test_a_live_node_that_leaves_the_picture_while_walking_off_is_not_done() -> None:
    before: list[Box] = [NEAR, (STUMP, 1300, 300, 0.8), (LIVE, 1500, 500, 0.9)]
    tracker = NodeDoneTracker(T0)
    steps: list[Step] = [(1, 1.0, GATHERING, before)]
    for i in range(1, 16):
        boxes = [panned(b, -100 * i) for b in before]
        steps.append((1 + i, 1.0 + 0.5 * i, OPERABLE, [b for b in boxes if b[1] > 20]))
    events = feed(tracker, steps)
    assert [type(event) for _, event in events] == [RoundEnded]


def test_a_node_missed_in_the_last_gathering_frame_is_not_the_gathered_one_moving() -> None:
    other: Box = (LIVE, NEAR[1] - 200, NEAR[2], 0.4)
    tracker = NodeDoneTracker(T0)
    feed(
        tracker,
        [
            (1, 1.0, GATHERING, [NEAR, other]),
            (2, 1.5, GATHERING, [NEAR]),
            (3, 2.0, OPERABLE, [other]),
            (4, 2.5, OPERABLE, [other]),
        ],
    )
    assert tracker.done is not None


def test_walking_on_from_a_used_up_node_is_done() -> None:
    # As above, but the node turned into a stump: walking on at once must not hide it.
    stump: Box = (STUMP, NEAR[1], NEAR[2] + 14, 0.8)
    tracker = NodeDoneTracker(T0)
    feed(
        tracker,
        [
            (1, 1.0, GATHERING, [NEAR, FAR, NEIGHBOUR]),
            (2, 1.5, OPERABLE, [panned(b, -60) for b in (stump, FAR, NEIGHBOUR)]),
            (3, 2.0, OPERABLE, [panned(b, -120) for b in (stump, FAR, NEIGHBOUR)]),
        ],
    )
    assert tracker.done is not None


def test_a_hidden_node_is_not_judged_once_the_picture_moved() -> None:
    far: Box = (LIVE, 1300, 200, 0.9)
    tracker = NodeDoneTracker(T0)
    events = feed(
        tracker,
        [
            (1, 1.0, GATHERING, [far]),
            (2, 1.5, OPERABLE, [far]),  # one settled frame, then the character walks
            (3, 2.0, OPERABLE, [panned(far, -80)]),
            (4, 2.5, OPERABLE, [panned(far, -160)]),
        ],
    )
    assert events == []
    assert tracker.done is None


def test_node_3_of_the_v01_demo() -> None:
    tracker = NodeDoneTracker(T0)
    events = feed(tracker, NODE_3)
    rounds = [frame for frame, event in events if isinstance(event, RoundEnded)]
    done = [event for _, event in events if isinstance(event, NodeDone)]
    assert rounds == [9638, 9795, 9982]
    assert len(done) == 1
    assert [f.frame_id for f in done[0].frames] == [9920, 10045, 10076]


# --- labels -------------------------------------------------------------------------------


def write_dataset(
    directory: Path,
    frames: Sequence[int],
    episodes: str,
    intervals: str = "",
) -> None:
    (directory / "c1").mkdir(parents=True)
    rows = "".join(f"f{i}.png,{i},{T0 + i * 250_000_000},{i * 250_000_000}\n" for i in frames)
    (directory / "c1" / "frames.csv").write_text(
        "file,frame_id,monotonic_ns,session_ns\n" + rows, encoding="utf-8"
    )
    (directory / CLIPS_FILE).write_text(
        "clip,session,source,first_file,last_file,frames,note\nc1,s1,x,f0.png,f9.png,10,\n",
        encoding="utf-8",
    )
    (directory / EPISODES_FILE).write_text(
        "episode,clip,start_frame,end_frame,outcome,done_frame,note\n" + episodes,
        encoding="utf-8",
    )
    (directory / INTERVALS_FILE).write_text(
        "clip,kind,start_frame,end_frame,note\n" + intervals, encoding="utf-8"
    )


def test_labels_load(tmp_path: Path) -> None:
    write_dataset(
        tmp_path,
        range(10),
        "e1,c1,0,5,done,3,\ne2,c1,6,9,not_done,,\n",
        "c1,panel_hidden,2,2,\n",
    )
    labels = load_labels(tmp_path)
    assert labels.clips["c1"].session == "s1"
    assert len(labels.clips["c1"].frames) == 10
    assert [e.outcome for e in labels.episodes] == [Outcome.DONE, Outcome.NOT_DONE]
    assert labels.episodes[0].done_frame == 3
    assert labels.intervals[0].covers("c1", 2)


@pytest.mark.parametrize(
    ("episodes", "intervals", "message"),
    [
        ("e1,c1,0,5,done,7,\n", "", "between start_frame and end_frame"),
        ("e1,c1,0,5,done,,\n", "", "not a whole number"),
        ("e1,c1,0,5,not_done,3,\n", "", "has no done_frame"),
        ("e1,c1,0,5,maybe,3,\n", "", "not done or not_done"),
        ("e1,c2,0,5,done,3,\n", "", "not in clips.csv"),
        ("e1,c1,0,50,done,3,\n", "", "end_frame 50 is not a frame of c1"),
        ("e1,c1,0,5,done,3,\ne2,c1,5,9,done,7,\n", "", "overlap"),
        ("e1,c1,0,5,done,3,\ne1,c1,6,9,done,7,\n", "", "repeated"),
        ("e1,c1,0,5,done,3,\n", "c1,flicker,2,2,\n", "kind 'flicker' is unknown"),
        ("e1,c1,0,5,done,3,\n", "c1,panel_hidden,4,2,\n", "end_frame is before start_frame"),
    ],
)
def test_bad_labels_are_reported(
    tmp_path: Path, episodes: str, intervals: str, message: str
) -> None:
    write_dataset(tmp_path, range(10), episodes, intervals)
    with pytest.raises(LabelError, match=message):
        load_labels(tmp_path)


def test_wrong_columns_and_frames_out_of_order_are_reported(tmp_path: Path) -> None:
    write_dataset(tmp_path, [0, 2, 1], "e1,c1,0,1,done,2,\n")
    with pytest.raises(LabelError, match="out of order"):
        load_labels(tmp_path)
    (tmp_path / EPISODES_FILE).write_text("episode,clip\n", encoding="utf-8")
    with pytest.raises(LabelError, match="columns are episode,clip"):
        load_labels(tmp_path)


# --- scoring ------------------------------------------------------------------------------


def observed(steps: Sequence[Step]) -> list[Observed]:
    return [
        Observed(clip="c1", snapshot=snapshot(f, t, s), nodes=observations(f, boxes))
        for f, t, s, boxes in steps
    ]


GATHERED: list[Step] = [
    (0, 0.0, OPERABLE, [NEAR]),
    (1, 0.5, GATHERING, [NEAR]),
    (2, 1.0, GATHERING, [NEAR]),
    (3, 1.5, OPERABLE, []),
    (4, 2.0, OPERABLE, []),
    (5, 2.5, OPERABLE, []),
]


def episode(outcome: Outcome = Outcome.DONE, done: int | None = 3, end: int = 5) -> Episode:
    return Episode(
        episode="e1", clip="c1", start_frame=0, end_frame=end, outcome=outcome, done_frame=done
    )


def test_an_event_soon_after_done_frame_is_right() -> None:
    result = run_episode(episode(), "s1", observed(GATHERED), (), NodeDoneParams())
    assert result.verdict is Verdict.RIGHT
    assert result.delay_s == pytest.approx(0.5)
    assert result.right


def test_an_event_before_done_frame_is_early_and_its_kind_is_told() -> None:
    params = NodeDoneParams()
    late_label = episode(done=5)
    result = run_episode(late_label, "s1", observed(GATHERED), (), params)
    assert result.verdict is Verdict.EARLY
    assert result.false_kind is FalseKind.NOT_EMPTY
    hidden = Interval(clip="c1", kind=IntervalKind.PANEL_HIDDEN, start_frame=3, end_frame=3)
    result = run_episode(late_label, "s1", observed(GATHERED), (hidden,), params)
    assert result.false_kind is FalseKind.PANEL_HIDDEN


def test_late_missed_false_and_quiet() -> None:
    params = NodeDoneParams()
    result = run_episode(episode(done=1), "s1", observed(GATHERED), (), params, tolerance_s=0.5)
    assert result.verdict is Verdict.LATE
    result = run_episode(episode(end=3), "s1", observed(GATHERED), (), params)
    assert result.verdict is Verdict.MISSED
    result = run_episode(episode(Outcome.NOT_DONE, None), "s1", observed(GATHERED), (), params)
    assert result.verdict is Verdict.FALSE
    assert result.false_kind is FalseKind.NOT_EMPTY
    quiet = run_episode(episode(Outcome.NOT_DONE, None, 3), "s1", observed(GATHERED), (), params)
    assert quiet.verdict is Verdict.QUIET
    assert quiet.right


def test_an_episode_without_frames_cannot_be_scored() -> None:
    with pytest.raises(ValueError, match="no observed frames"):
        run_episode(episode(), "s1", [], (), NodeDoneParams())


def test_an_episode_that_starts_long_before_the_gathering_is_a_label_error() -> None:
    # node_done_holdout_v2: the tracker gave up before the bar appeared, and was scored "quiet".
    steps: list[Step] = [
        (1, 0.0, OPERABLE, [NEAR]),
        (2, 16.0, OPERABLE, [NEAR]),
        (3, 17.0, GATHERING, [NEAR]),
        (4, 18.0, OPERABLE, [NEAR]),
    ]
    frames = [
        Observed(clip="c1", snapshot=snapshot(f, t, s), nodes=observations(f, boxes))
        for f, t, s, boxes in steps
    ]
    episode = Episode("e1", "c1", 1, 4, Outcome.NOT_DONE, None)
    with pytest.raises(LabelError, match="must be the click on this node"):
        run_episode(episode, "s1", frames, [], NodeDoneParams())
    # Never gathered at all (stuck on the way): giving up is right.
    idle = Episode("e2", "c1", 1, 2, Outcome.NOT_DONE, None)
    assert run_episode(idle, "s1", frames, [], NodeDoneParams()).verdict is Verdict.QUIET


def test_summary_and_criteria() -> None:
    params = NodeDoneParams()
    right = run_episode(episode(), "s1", observed(GATHERED), (), params)
    early = run_episode(episode(done=5), "s2", observed(GATHERED), (), params)
    summary = summarise([right] * 21 + [early])
    assert summary.episodes == 22
    assert summary.sessions == 2
    assert summary.accuracy == pytest.approx(21 / 22)
    assert summary.false_not_empty == 1
    assert summary.shortfalls(Criteria()) == ["1 false positives with the node not empty"]
    assert summarise([right] * 20).shortfalls(Criteria()) == ["1 sessions < 2"]
    assert "right 21/22" in format_summary(summary)
    assert "(not_empty)" in format_results([early])


def test_the_cache_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "x.jsonl"
    pairs = observed(GATHERED)
    write_cache(path, pairs)
    assert read_cache(path) == pairs
    assert not path.with_name("x.jsonl.partial").exists()


# --- the command --------------------------------------------------------------------------

MANIFEST = """schema_version = 1

[[assets]]
id = "tin_ore_v2"
kind = "model"
description = "test"
path = "models/tin_ore_v2/best.pt"
size = 1
sha256 = "{sha}"
model_card = "docs/models/tin_ore_v2.md"

[[assets]]
id = "nd"
kind = "dataset"
description = "test"
purpose = "{purpose}"
path = "datasets/nd"
files = 1
size = 1
sha256 = "{sha}"
file_list = "assets/datasets/nd.files.tsv"
"""


class OkReport:
    ok = True
    asset_id = "x"


def command_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, purpose: str, episodes: str
) -> list[str]:
    """A data root with one node_done dataset; the hash check and the detector are faked."""
    data_root = tmp_path / "data"
    write_dataset(data_root / "datasets" / "nd", range(6), episodes)
    manifest = tmp_path / "repo" / "assets" / "manifest.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(MANIFEST.format(purpose=purpose, sha="0" * 64), encoding="utf-8")

    def fake_verify(*args: object, **kwargs: object) -> list[OkReport]:
        return [OkReport()]

    def fake_observe(*args: object, **kwargs: object) -> list[Observed]:
        return observed(GATHERED)

    monkeypatch.setattr(cli, "verify_manifest", fake_verify)
    monkeypatch.setattr(cli, "observe_dataset", fake_observe)
    return ["--data-root", str(data_root), "--manifest", str(manifest), "--dataset", "nd"]


def test_command_scores_and_exits_1_below_twenty_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = command_setup(tmp_path, monkeypatch, "holdout_test", "e1,c1,0,5,done,3,\n")
    assert cli.main(args) == cli.EXIT_FALLS_SHORT
    out = capsys.readouterr().out
    assert "holdout test set" in out
    assert "e1" in out
    assert "right" in out
    assert "FALLS SHORT  1 nodes used up < 20; 1 sessions < 2" in out


def test_command_refuses_tuning_on_a_holdout_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = command_setup(tmp_path, monkeypatch, "holdout_test", "e1,c1,0,5,done,3,\n")
    assert cli.main([*args, "--radius", "100"]) == cli.EXIT_UNUSABLE
    assert "defaults only" in capsys.readouterr().err


def test_command_takes_overrides_on_a_tune_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = command_setup(tmp_path, monkeypatch, "training", "e1,c1,0,5,done,3,\n")
    assert cli.main([*args, "--confirm-frames", "3", "--no-cache"]) == cli.EXIT_FALLS_SHORT
    out = capsys.readouterr().out
    assert "TUNE SET" in out
    assert "3 frames" in out
    assert "cache: off" in out


def test_command_exits_2_on_bad_labels_or_no_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = command_setup(tmp_path, monkeypatch, "holdout_test", "e1,c1,0,5,done,9,\n")
    assert cli.main(args) == cli.EXIT_UNUSABLE
    assert "bad labels" in capsys.readouterr().err
    assert (
        cli.main(["--dataset", "x", "--data-root", str(tmp_path / "nowhere")]) == cli.EXIT_UNUSABLE
    )
