"""Going back to used nodes while a long run waits (Issue #222).

`Ground` is a small world without obstacles: the character walks where it is clicked, gathers what
it reaches, and used nodes come back after a while. The rules see it only as the picture shows it.
"""

import itertools
import math
from dataclasses import dataclass, field

import pytest

from agl_agent.motion import WorldPoint
from agl_agent.policy import Click, GatherMachine, GatherParams, Note, Rule, Shift, Sight, Step
from agl_agent.policy.used_nodes import UsedNodes
from agl_agent.state import (
    CLIENT_LAYER,
    GAME_LAYER,
    GATHERING,
    IN_GAME,
    OPERABLE,
    VISIBLE,
    WINDOW_LAYER,
)
from agl_contracts import (
    ClientBox,
    ClientPoint,
    DetectedNode,
    FrameRef,
    LayerResult,
    NodeObservations,
    StateSnapshot,
    Timestamp,
)

PLAYER = ClientPoint(x=960, y=470)
DT = 0.25
SPEED = 100.0
"""Pixels a look, 400 a second."""


@dataclass
class Ore:
    x: float
    y: float
    live_at: float = 0.0


@dataclass
class Ground:
    ores: list[Ore]
    regrow_s: float = 90.0
    run_s: float | None = 3600.0
    params: GatherParams = field(default_factory=GatherParams)
    stuck: bool = False
    """The character does not walk, whatever is clicked."""
    unknown_shift: bool = False
    """How far the picture moved is never known."""
    refuse: str | None = None
    """What becomes of clicks on the ground: "taken" or "refused"."""
    t: float = 0.0
    x: float = 0.0
    y: float = 0.0
    goal: tuple[float, float] | None = None
    ore: Ore | None = None
    gathers_until: float | None = None
    log: list[tuple[float, str]] = field(default_factory=list[tuple[float, str]])
    clicks: list[ClientPoint] = field(default_factory=list[ClientPoint])
    """On the ground, to go back to a used node."""
    gathered: list[Ore] = field(default_factory=list[Ore])
    finished: bool = False

    def __post_init__(self) -> None:
        self.machine = GatherMachine(
            Timestamp(monotonic_ns=0, session_ns=0), self.params, run_s=self.run_s
        )

    def _box(self, ore: Ore) -> DetectedNode | None:
        x, y = round(960 + ore.x - self.x), round(470 + ore.y - self.y)
        if not (30 < x < 1890 and 30 < y < 1050):
            return None
        if abs(x - 960) < 40 and abs(y - 470) < 60:
            return None  # behind the character
        label = "ore_t3_tin_available" if self.t >= ore.live_at else "ore_t3_tin_after"
        box = ClientBox(x1=x - 20, y1=y - 25, x2=x + 20, y2=y + 25)
        return DetectedNode(label=label, confidence=0.9, box=box)

    def look(self) -> Step:
        self.t += DT
        walked = self._walk()
        shift = None if self.unknown_shift else walked
        ns, frame = round(self.t * 1e9), FrameRef(frame_id=round(self.t / DT))
        stamp = Timestamp(monotonic_ns=ns, session_ns=ns)
        states = {
            WINDOW_LAYER: VISIBLE,
            CLIENT_LAYER: IN_GAME,
            GAME_LAYER: OPERABLE if self.gathers_until is None else GATHERING,
        }
        snapshot = StateSnapshot(
            snapshot_id=f"r/{frame.frame_id}",
            run_id="r",
            ts=stamp,
            tree_version=12,
            frame=frame,
            path=tuple(
                LayerResult(layer=name, matched=(state,), state=state, confidence=1.0)
                for name, state in states.items()
            ),
            elements=(),
        )
        nodes = NodeObservations(
            ts=stamp,
            frame=frame,
            width=1920,
            height=1080,
            model="fake",
            model_version="1",
            min_confidence=0.25,
            inference_ms=1.0,
            nodes=tuple(box for ore in self.ores if (box := self._box(ore)) is not None),
        )
        step = self.machine.step(Sight(snapshot, nodes, new_frame=True, shift=shift))
        for decision in step.decisions:
            self.log.append((self.t, decision.reason.split(":")[0]))
            if isinstance(decision, Click):
                self._click(decision)
            else:
                assert isinstance(decision, Note)
        self.finished = step.finish
        return step

    def _click(self, click: Click) -> None:
        if click.reason.startswith(Rule.REVISIT_NODE):
            self.clicks.append(click.at)
            if self.refuse is not None:
                self.machine.click_failed(taken=self.refuse == "taken")
                return
        self.machine.click_sent()
        self.goal = (self.x + click.at.x - 960, self.y + click.at.y - 470)
        self.ore = None
        if not click.ground:
            self.ore = min(
                self.ores,
                key=lambda o: math.hypot(o.x - self.goal[0], o.y - self.goal[1]),  # type: ignore[index]
            )

    def _walk(self) -> Shift:
        if self.gathers_until is not None:
            if self.t >= self.gathers_until:
                assert self.ore is not None
                self.ore.live_at = self.t + self.regrow_s
                self.gathered.append(self.ore)
                self.gathers_until = self.ore = None
            return Shift(0, 0)
        if self.goal is None or self.stuck:
            return Shift(0, 0)
        dx, dy = self.goal[0] - self.x, self.goal[1] - self.y
        away = math.hypot(dx, dy)
        if self.ore is not None and away <= 110:
            self.goal, self.gathers_until = None, self.t + 2.0
            return Shift(0, 0)
        share = min(1.0, SPEED / away) if away > 0 else 1.0
        if share == 1.0:
            self.goal = None
        self.x, self.y = self.x + dx * share, self.y + dy * share
        return Shift(-dx * share, -dy * share)

    def run(self, seconds: float) -> None:
        end = self.t + seconds
        while self.t < end and not self.finished:
            self.look()

    @property
    def rules(self) -> list[str]:
        return [rule for _, rule in self.log]


def two_ores(**options: object) -> Ground:
    """One ore is used up first, then one so far away that the first leaves the picture."""
    return Ground([Ore(-300, 0), Ore(500, 0), Ore(1300, 0)], **options)  # type: ignore[arg-type]


def test_it_goes_back_to_a_node_out_of_the_picture() -> None:
    ground = two_ores()
    ground.run(60)
    assert len(ground.gathered) == 3
    assert ground.clicks == []  # none was used up long enough ago
    ground.run(200)
    assert ground.clicks
    first = ground.ores[0]
    assert ground.gathered.count(first) >= 2  # never seen again by standing still


def test_without_going_back_it_would_wait_for_what_is_in_view() -> None:
    still = GatherParams(revisit_wait_s=10_000)
    waiting, going = two_ores(params=still), two_ores()
    waiting.run(1200)
    going.run(1200)
    assert len(going.gathered) > len(waiting.gathered)


def test_nothing_is_walked_to_while_a_live_node_is_in_view() -> None:
    ground = two_ores(regrow_s=1.0)
    ground.run(300)
    assert ground.clicks == []


def test_a_place_seen_without_a_live_node_is_left_for_a_minute() -> None:
    ground = two_ores(regrow_s=10_000.0)
    ground.run(290)
    times = [t for t, rule in ground.log if rule == Rule.REVISIT_NODE]
    assert times
    assert len(times) <= 2 * 290 / 60  # two places at most are out of view, each once a minute
    assert min((b - a for a, b in itertools.pairwise(times)), default=60) >= 10


def test_no_node_is_clicked_while_the_picture_moves() -> None:
    """In the game three clicks on the way back were refused in a row, and the run ended."""
    ground = two_ores()
    while ground.t < 400 and not ground.finished:
        at = (ground.x, ground.y)
        before = len(ground.log)
        ground.look()
        if any(rule == Rule.CLICK_NEAREST_NODE for _, rule in ground.log[before:]):
            assert (ground.x, ground.y) == at
    assert ground.clicks


def test_an_unknown_shift_does_not_keep_it_from_clicking_for_ever() -> None:
    ground = Ground([Ore(300, 0)], unknown_shift=True)
    ground.run(8)
    assert Rule.CLICK_NEAREST_NODE in ground.rules


def test_a_live_node_it_may_not_click_is_walked_to_at_once() -> None:
    """In the picture, but too near its upper edge to be clicked."""
    ground = Ground([Ore(0, -410)])
    ground.run(20)
    assert ground.clicks
    assert ground.clicks[0].y < 470
    assert len(ground.gathered) == 1
    first = next(t for t, rule in ground.log if rule == Rule.REVISIT_NODE)
    assert first < 10  # right after the wait began


def test_five_minutes_without_a_node_still_end_the_run() -> None:
    ground = two_ores(regrow_s=10_000.0)
    ground.run(600)
    assert ground.finished
    assert ground.rules[-1] == Rule.NOTHING_GATHERED


def test_no_walk_is_begun_once_the_time_is_up() -> None:
    ground = two_ores(run_s=70.0)
    ground.run(300)
    assert ground.finished
    assert ground.rules[-1] == Rule.TIME_UP
    assert ground.t < 72


def test_a_run_without_a_time_limit_never_goes_back() -> None:
    ground = two_ores(run_s=None)
    ground.run(300)
    assert ground.finished
    assert Rule.REVISIT_NODE not in ground.rules


def test_a_place_it_cannot_reach_is_tried_three_ways_and_then_left() -> None:
    ground = two_ores(regrow_s=10_000.0)
    ground.run(60)
    ground.stuck = True
    ground.run(60)
    assert len(ground.clicks) == 3
    turns = {round(math.degrees(math.atan2(at.y - 470, at.x - 960))) for at in ground.clicks}
    assert len(turns) == 3
    assert not ground.finished


def test_a_long_walk_goes_straight_on() -> None:
    """Farther than one click reaches: the second walk is no way round."""
    ground = two_ores(regrow_s=10_000.0)
    ground.run(50)
    ground.x += 1500  # carried off, as by a longer walk; the rules see the picture move
    ground.machine._odometer.add(Shift(-1500, 0))  # pyright: ignore[reportPrivateUsage]
    ground.run(60)
    assert len(ground.clicks) >= 2
    assert all(at.x < 960 and at.y == pytest.approx(470, abs=60) for at in ground.clicks[:2]), (
        ground.clicks
    )


@pytest.mark.parametrize("refuse", ["taken", "refused"])
def test_a_refused_walk_leaves_the_place_and_goes_on(refuse: str) -> None:
    """A creature where to click, or a picture that changed: not a reason to end the run."""
    ground = two_ores(regrow_s=10_000.0, refuse=refuse)
    ground.run(120)
    assert 1 <= len(ground.clicks) <= 2
    assert not ground.finished


def test_a_node_behind_the_character_is_uncovered() -> None:
    """The longest wait in the game, 194 s, ended with a node 37 px from the character."""
    ground = Ground([Ore(300, 0)], regrow_s=70.0)
    ground.run(15)
    assert len(ground.gathered) == 1
    ground.x, ground.y = 290.0, -5.0  # as after a step aside that led nowhere
    ground.machine._odometer.add(Shift(ground.machine.position.x - 290, 0))  # pyright: ignore[reportPrivateUsage]
    ground.run(100)
    assert Rule.REVISIT_NODE in ground.rules
    assert len(ground.gathered) == 2


def test_the_click_keeps_off_the_character_and_the_nodes() -> None:
    ground = two_ores()
    seen: list[tuple[ClientPoint, list[tuple[float, float]]]] = []
    while ground.t < 400 and not ground.finished:
        before = len(ground.clicks)
        ground.look()
        if len(ground.clicks) > before:
            at = [(960 + o.x - ground.x, 470 + o.y - ground.y) for o in ground.ores]
            seen.append((ground.clicks[-1], at))
    assert seen
    for click, ores in seen:
        assert not (880 <= click.x <= 1040 and 315 <= click.y <= 560)
        assert all(math.hypot(click.x - x, click.y - y) > 79 for x, y in ores)


# --- the memory -----------------------------------------------------------------------------------

S = 10**9


def test_the_place_not_seen_for_the_longest_comes_first() -> None:
    used = UsedNodes(60, 100)
    used.done(WorldPoint(0, 0), 0)
    used.done(WorldPoint(500, 0), 10 * S)
    assert used.next(59 * S) is None
    first = used.next(75 * S)
    assert first is not None
    assert first.place == WorldPoint(0, 0)
    used.look(lambda place: place.x < 100, [WorldPoint(10, 0)], 80 * S)
    second = used.next(81 * S)
    assert second is not None
    assert second.place == WorldPoint(500, 0)


def test_a_node_used_up_again_is_remembered_once() -> None:
    used = UsedNodes(60, 100)
    used.done(WorldPoint(0, 0), 0)
    used.done(WorldPoint(60, 0), 100 * S)  # the same, a little off
    assert len(used) == 1
    assert used.next(120 * S) is None


def test_a_place_without_any_node_is_forgotten_after_two_looks() -> None:
    used = UsedNodes(60, 100)
    used.done(WorldPoint(0, 0), 0)
    used.look(lambda _: True, [], 70 * S)
    used.look(lambda _: True, [], 71 * S)  # the same look going on
    assert len(used) == 1
    used.look(lambda _: True, [], 140 * S)
    assert len(used) == 0


def test_the_first_frame_of_a_run_says_nothing_about_walking() -> None:
    """There is none before it to compare with, so the node in view is clicked at once."""
    step = Ground([Ore(300, 0)], unknown_shift=True).look()
    assert [d.reason.split(":")[0] for d in step.decisions if isinstance(d, Click)] == [
        Rule.CLICK_NEAREST_NODE
    ]
