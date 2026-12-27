"""Striking back inside a gathering run (Issue #140): hold, fight, settle, go on gathering.

`Defence` is driven with hand-made readings; the last part runs `DefendingAgent` on drawn frames.
Nothing here can send input: the agent only talks to a fake `DefenceIO`.
"""

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import pytest

from agl_agent.nodes import RawDetection
from agl_agent.nodes.testing import FakeNodeDetector
from agl_agent.policy import (
    Click,
    Clicked,
    Defence,
    DefenceMode,
    DefenceParams,
    DefenceRule,
    DefendingAgent,
    Errand,
    FightRule,
    FightSight,
    Look,
    Note,
    Rule,
    Shift,
    TargetVerdict,
    WorldPoint,
)
from agl_agent.policy.defence import DefenceSight, InterruptedGathering, Press, Turn
from agl_agent.state import GAME_TREE, Scene
from agl_agent.state.chat import ChatLine, chat_line
from agl_agent.state.combat.testing import Skills, draw_hud
from agl_contracts import (
    ClientPoint,
    DecisionKind,
    FightKey,
    FrameRef,
    Gauge,
    GaugeProblem,
    HudReading,
    LayerResult,
    SessionClock,
    Situation,
    StateSnapshot,
    TargetReading,
    TargetStanding,
    Timestamp,
)
from agl_io.capture import Frame, Pixels
from agl_io.testing import GEOMETRY, make_frame
from agl_io.window import GameProbe, GameWindow

LOOK_S = 0.1
POACHER = TargetVerdict(TargetStanding.CONFIRMED, "偷猎者")
NODE = WorldPoint(100, 0)


def gauge(current: int | None, maximum: int) -> Gauge:
    if current is None:
        return Gauge(confidence=0.0, problem=GaugeProblem.NOT_READ)
    return Gauge(current=current, maximum=maximum, confidence=0.95)


@dataclass
class Game:
    """What the screen shows; `look` gives the rules one more frame 0.1 s later. Key presses are
    accepted unless `accepts` says no."""

    defence: Defence = field(default_factory=Defence)
    now: float = 100.0
    frame: int = 0
    glow: bool = False
    hud: bool = True
    known: bool = True
    """Whether the state tree knows the picture."""
    layer: str = "operable"
    hp: int | None = 2307
    mp: int = 352
    target: tuple[int | None, int] | None = None
    archive: TargetVerdict = POACHER
    map_allowed: bool = True
    no_players: bool = False
    down: bool = False
    busy: str | None = None
    chat: ChatLine = ChatLine.CLOSED
    shift: Shift | None = field(default_factory=lambda: Shift(0, 0))
    errand: Errand | None = field(default_factory=lambda: Errand(WorldPoint(0, 0), NODE))
    accepts: bool = True
    clicked_ns: int | None = None
    pressed: list[tuple[float, FightKey]] = field(default_factory=list[tuple[float, FightKey]])
    notes: list[Note] = field(default_factory=list[Note])

    def sight(self) -> DefenceSight:
        ns = round(self.now * 1e9)
        ts = Timestamp(monotonic_ns=ns, session_ns=ns)
        ref = FrameRef(frame_id=self.frame)
        engaged = self.glow or self.target is not None
        states = ["visible", "in_game", "engaged" if engaged else self.layer]
        path = [
            LayerResult(layer=name, matched=(state,), state=state, confidence=0.99)
            for name, state in zip(("window", "client", "game"), states, strict=True)
        ]
        if not self.known:
            path[1:] = [LayerResult(layer="client", matched=(), state=None, confidence=None)]
        target = self.target if self.hud else None
        quiet = Situation.NO_TARGET if target is None else Situation.SELECTED
        situation = (Situation.FIGHTING if self.glow else quiet) if self.hud else None
        return DefenceSight(
            snapshot=StateSnapshot(
                snapshot_id=f"r/{self.frame}",
                run_id="r",
                ts=ts,
                tree_version=1,
                frame=ref,
                path=tuple(path),
                elements=(),
            ),
            reading=HudReading(
                ts=ts,
                frame=ref,
                detector="combat_hud",
                version="1",
                situation=situation,
                glow_at=ts if self.glow and self.hud else None,
                hp=gauge(self.hp, 2307) if self.hud else None,
                mp=gauge(self.mp, 352) if self.hud else None,
                target=None
                if target is None
                else TargetReading(
                    hp=gauge(*target),
                    mp=gauge(138, 138),
                    level=3,
                    level_confidence=1.0,
                ),
            ),
            target=self.archive,
            map_allowed=self.map_allowed,
            no_players=self.no_players,
            down=self.down,
            busy=self.busy,
            chat=self.chat,
            shift=self.shift,
            errand=self.errand,
        )

    def look(self) -> Turn:
        self.now += LOOK_S
        self.frame += 1
        sight = replace(self.sight(), clicked_ns=self.clicked_ns)
        turn = self.defence.step(sight)
        for decision in turn.decisions:
            if isinstance(decision, Note):
                self.notes.append(decision)
            elif self.accepts:
                self.pressed.append((round(self.now, 1), decision.key))
                self.defence.key_sent(decision, sight)
            else:
                self.defence.key_refused()
        return turn

    def watch(self, seconds: float) -> Turn:
        """Look for this long, or until the run ends; the last turn."""
        turn = self.look()
        for _ in range(round(seconds / LOOK_S) - 1):
            if turn.finish:
                break
            turn = self.look()
        return turn

    def attacked(self, target: tuple[int | None, int] | None = (480, 480)) -> None:
        self.glow, self.target = True, target

    def quiet(self) -> None:
        self.glow, self.target = False, None

    @property
    def rules(self) -> list[str]:
        return [note.reason.split(":")[0] for note in self.notes]

    @property
    def handed_back(self) -> str | None:
        last = self.notes[-1] if self.notes else None
        if last is None or last.kind is not DecisionKind.HAND_BACK:
            return None
        return last.reason.split(":")[0]


@pytest.fixture
def game() -> Game:
    return Game()


# --- one attack ------------------------------------------------------------------------------


def test_without_a_target_gathering_goes_on(game: Game) -> None:
    turn = game.watch(3)
    assert turn == Turn()
    assert game.defence.mode is DefenceMode.GATHER


def test_an_attacker_is_struck_and_the_effect_written_down(game: Game) -> None:
    game.attacked()
    turn = game.look()
    assert turn.holds
    assert game.pressed == [(100.1, FightKey.SPACE)]
    assert game.rules == [DefenceRule.FIGHT_BEGAN, FightRule.FIGHT_START]
    game.watch(0.4)
    assert len(game.pressed) == 1  # one attack is enough
    game.target, game.mp = (311, 480), 344
    game.look()
    landed = game.notes[-1].reason
    assert landed.startswith("attack_landed: space after 0.5 s: the target lost 169")
    assert "energy 352 -> 344" in landed


def test_an_attack_nobody_saw_land_is_written_down_and_four_end_the_run(game: Game) -> None:
    game.attacked()
    turn = game.watch(17)
    assert turn.finish
    assert len(game.pressed) == 4
    assert DefenceRule.ATTACK_UNSEEN in game.rules
    assert game.handed_back == FightRule.FIGHT_NO_EFFECT


def test_a_refused_key_is_tried_again_soon(game: Game) -> None:
    game.accepts = False
    game.attacked()
    game.look()
    game.accepts = True
    game.watch(0.7)
    assert [at for at, _ in game.pressed] == [pytest.approx(100.8)]
    game.watch(3.0)
    assert len(game.pressed) == 1


def test_refused_keys_do_not_count_as_attacks_and_end_the_run(game: Game) -> None:
    game.accepts = False
    game.attacked()
    assert game.watch(20).finish
    assert game.handed_back == DefenceRule.KEYS_REFUSED


# --- criterion 4: when no key may be pressed ---------------------------------------------------


@pytest.mark.parametrize(
    ("what", "value", "said"),
    [
        ("chat", ChatLine.OPEN, "(open)"),
        ("chat", ChatLine.UNKNOWN, "(unknown)"),
        ("busy", "a panel is open (inventory_panel)", "inventory_panel"),
        ("busy", "the character is mounted", "mounted"),
    ],
)
def test_nothing_is_pressed_while_something_is_in_the_way(
    game: Game, what: str, value: object, said: str
) -> None:
    setattr(game, what, value)
    game.attacked()
    assert game.watch(1.8).holds
    assert not game.watch(0.1).finish
    assert game.watch(0.5).finish
    assert game.pressed == []
    assert game.handed_back == DefenceRule.FIGHT_BLOCKED
    assert said in game.notes[-1].reason


def test_a_picture_the_tree_does_not_know_stops_the_keys(game: Game) -> None:
    game.attacked()
    game.look()
    game.known = False  # e.g. the connection drops while the bars still show
    assert game.watch(2.2).finish
    assert len(game.pressed) == 1
    assert game.handed_back == DefenceRule.FIGHT_BLOCKED
    assert "the picture is unknown" in game.notes[-1].reason


def test_nothing_is_pressed_before_the_targets_bars_are_read(game: Game) -> None:
    game.attacked((None, 480))
    game.watch(0.3)
    assert game.pressed == []
    game.attacked()
    game.look()
    assert len(game.pressed) == 1


def test_an_attack_goes_out_once_the_way_is_clear(game: Game) -> None:
    game.busy = "a cast bar is up"
    game.attacked()
    game.watch(1.0)
    game.busy = None
    game.look()
    assert len(game.pressed) == 1


def test_a_picture_without_the_chat_allows_no_key() -> None:
    frame = make_frame(1, 0, GEOMETRY)
    assert chat_line(frame) is ChatLine.UNKNOWN


def test_a_creature_the_archive_does_not_know_is_struck_only_where_it_cannot_be_a_player(
    game: Game,
) -> None:
    game.archive = TargetVerdict(TargetStanding.UNKNOWN)
    game.no_players = True
    game.attacked()
    game.look()
    assert len(game.pressed) == 1
    game.archive = POACHER  # the archive learned the name meanwhile
    before = game.sight()
    game.archive = TargetVerdict(TargetStanding.UNKNOWN)
    press = Press(FightKey.SPACE, "", "", "")
    assert game.defence.still(press, before, game.sight()) is None
    game.no_players = False
    assert "another target" in (game.defence.still(press, before, game.sight()) or "")


def test_a_target_nobody_attacks_with_is_not_struck(game: Game) -> None:
    game.target = (480, 480)
    assert not game.watch(1.9).finish
    assert game.watch(0.5).finish
    assert game.handed_back == DefenceRule.SELECTED_ONLY
    assert game.pressed == []


# --- the stop conditions of #139 end the run ---------------------------------------------------


@pytest.mark.parametrize(
    ("change", "rule"),
    [
        ({"hp": None}, FightRule.FIGHT_UNREADABLE),
        ({"map_allowed": False}, FightRule.FIGHT_MAP_NOT_ALLOWED),
        ({"archive": TargetVerdict(TargetStanding.UNKNOWN)}, FightRule.FIGHT_UNKNOWN_TARGET),
        ({"archive": TargetVerdict(TargetStanding.CANDIDATE)}, FightRule.FIGHT_UNKNOWN_TARGET),
        ({"target": None}, FightRule.FIGHT_NO_TARGET),
        ({"hud": False, "known": False}, FightRule.FIGHT_UNREADABLE),
    ],
)
def test_a_stop_condition_hands_back(
    game: Game, change: dict[str, object], rule: FightRule
) -> None:
    game.attacked()
    game.watch(0.3)
    for name, value in change.items():
        setattr(game, name, value)
    before = len(game.pressed)
    assert game.watch(6).finish
    assert game.handed_back == rule
    assert len(game.pressed) <= before + 2
    assert game.look().finish  # and it stays that way


# --- criterion 5: going back to gathering -------------------------------------------------------


def test_after_the_fight_gathering_resumes_once_the_picture_is_at_rest(game: Game) -> None:
    game.attacked()
    game.watch(0.5)
    game.quiet()
    game.errand = Errand(WorldPoint(0, 0), None)  # standing still forgot it; the first one counts
    game.shift = Shift(9, 0)
    assert game.watch(1.9).holds
    assert game.watch(1.0).holds  # over, but the picture still moves
    game.shift = Shift(0.5, 0)
    assert game.look().holds
    assert game.look().holds
    turn = game.look()
    assert (turn.holds, turn.resumes) == (False, True)
    assert game.rules[-2:] == [FightRule.FIGHT_OVER, DefenceRule.RESUME_GATHERING]
    assert game.defence.unfinished == NODE


def test_a_picture_that_never_rests_hands_back(game: Game) -> None:
    game.attacked()
    game.look()
    game.quiet()
    game.shift = None
    assert game.watch(13).finish
    assert game.handed_back == DefenceRule.NOT_SETTLED


def test_an_attack_while_settling_is_a_new_fight(game: Game) -> None:
    game.attacked()
    game.look()
    game.quiet()
    game.watch(2.1)
    assert game.defence.mode is DefenceMode.SETTLE
    game.attacked((343, 343))
    game.look()
    assert game.defence.mode is DefenceMode.FIGHT
    assert game.defence.fights == 2
    assert len(game.pressed) == 2
    assert game.defence.unfinished == NODE


def test_the_eleventh_creature_ends_the_run(game: Game) -> None:
    for number in range(10):
        game.attacked((400 + number, 400 + number))  # one after another, some in one fight
        game.watch(0.8)
        if number % 2:
            game.quiet()
            game.watch(3)
    assert game.defence.fights == 10
    pressed = len(game.pressed)
    game.attacked((500, 500))
    assert game.look().finish
    assert game.handed_back == DefenceRule.TOO_MANY_FIGHTS
    assert len(game.pressed) == pressed


def test_parameters_are_checked() -> None:
    with pytest.raises(ValueError, match="positive"):
        DefenceParams(hold_s=0)
    with pytest.raises(ValueError, match="at least 1"):
        DefenceParams(max_fights=0)


# --- the whole agent on drawn frames ------------------------------------------------------------


class Stopped(Exception):  # noqa: N818 - ends the endless run of a test
    pass


class FakeWorld:
    """A `DefenceIO` whose picture follows a script of (seconds, pixels); calls are recorded."""

    def __init__(self, *script: tuple[float, Pixels]) -> None:
        self.script = list(script)
        self.now_ns = 10**12
        self.frame_id = 0
        self.log: list[str] = []
        self.clicks: list[tuple[ClientPoint, str]] = []
        self.asked: list[str | None] = []
        self.writing: Callable[[], None] = lambda: None
        """What happens while the decision of a key press is written down."""
        self._until = self.now_ns + round(script[0][0] * 1e9)
        self._clock = SessionClock(lambda: self.now_ns)
        self._probe = GameProbe(
            running=True,
            window=GameWindow(
                hwnd=1,
                pid=1,
                title="",
                foreground=True,
                minimized=False,
                geometry=GEOMETRY,
            ),
        )

    @property
    def clock(self) -> SessionClock:
        return self._clock

    def take_input(self) -> None:
        self.log.append("take_input")

    def look(self) -> Look:
        self.frame_id += 1
        frame = make_frame(self.frame_id, self.now_ns, GEOMETRY, pixels=self.script[0][1])
        seen = GAME_TREE.classify(Scene(self._probe, frame), frame.meta.ref)
        snapshot = StateSnapshot(
            snapshot_id=f"r/{self.frame_id}",
            run_id="r",
            ts=self._clock.stamp(),
            tree_version=GAME_TREE.version,
            frame=frame.meta.ref,
            path=seen.path,
            elements=seen.elements,
        )
        return Look(snapshot, frame)

    def click(self, look: Look, click: Click) -> Clicked:
        self.log.append(click.reason.split(":")[0])
        self.clicks.append((click.at, click.reason))
        return Clicked.SENT

    def press(
        self,
        look: Look,
        key: FightKey,
        decision: str,
        reason: str,
        expect: str,
        still: Callable[[Look], str | None],
    ) -> bool:
        self.writing()
        self.asked.append(still(self.look()))
        if self.asked[-1] is not None:
            return False
        self.log.append(f"press {key}")
        return True

    def record(
        self,
        look: Look,
        kind: DecisionKind,
        decision: str,
        reason: str,
        frames: tuple[FrameRef, ...],
        expect: str | None,
    ) -> None:
        self.log.append(reason.split(":")[0])

    def target(self, frame: Frame, reading: HudReading) -> TargetVerdict:
        return POACHER

    def map_allowed(self) -> bool:
        return True

    def no_players(self) -> bool:
        return False

    def fell(self) -> None:
        self.log.append("fell")

    def wait(self, seconds: float) -> None:
        self.now_ns += round(max(seconds, 0.02) * 1e9)
        if self.now_ns >= self._until:
            self.script.pop(0)
            if not self.script:
                raise Stopped
            self._until = self.now_ns + round(self.script[0][0] * 1e9)


NEAR = RawDetection(class_id=0, confidence=0.9, x1=1037, y1=443, x2=1083, y2=497)
"""A live node 100 px from the character, at client (1060, 470)."""
OTHER = RawDetection(class_id=0, confidence=0.9, x1=957, y1=503, x2=1003, y2=557)
"""A nearer one that shows up during the fight, at client (980, 530)."""


def textured(image: Pixels) -> Pixels:
    """Ground with something on it, so that "it did not move" can be told."""
    noise = np.random.default_rng(1).integers(0, 60, (270, 480, 1), dtype=np.uint8)
    ground = np.kron(noise, np.ones((4, 4, 1), dtype=np.uint8))
    out = image.copy()
    out[130:840, 360:1560, :3] = ground[130:840, 360:1560]
    return out


def test_the_agent_strikes_back_and_returns_to_its_node() -> None:
    quiet = textured(draw_hud(skills=Skills.READY))
    world = FakeWorld(
        (3.0, quiet),
        (1.0, textured(draw_hud(glow=True, target_hp="171/171", skills=Skills.READY))),
        (0.5, textured(draw_hud(glow=True, target_hp="143/171", skills=Skills.READY))),
        (4.0, quiet),
    )
    detector = FakeNodeDetector(detections=[NEAR])
    agent = DefendingAgent(detector, chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0)
    before = world.record

    def record_and_change(*args: object) -> None:
        before(*args)  # type: ignore[arg-type]
        if world.log[-1] == FightRule.FIGHT_START:
            detector.detections = [OTHER, NEAR]

    world.record = record_and_change  # type: ignore[method-assign]
    with pytest.raises(Stopped):
        agent.run(world)

    assert world.log[0:2] == ["take_input", Rule.CLICK_NEAREST_NODE]
    fight = world.log.index(FightRule.FIGHT_START)
    over = world.log.index(FightRule.FIGHT_OVER)
    assert f"press {FightKey.SPACE}" in world.log[fight:over]
    assert DefenceRule.ATTACK_LANDED in world.log[fight:over]
    assert not any(entry.startswith(("click", "detour")) for entry in world.log[fight:over])
    assert world.log[over + 1 : over + 3] == [
        DefenceRule.RESUME_GATHERING,
        DefenceRule.CLICK_UNFINISHED_NODE,
    ]
    at, reason = next(c for c in world.clicks if c[1].startswith("click_unfinished_node"))
    assert (at.x, at.y) == (1060, 470)  # not the nearer one
    assert Rule.CLICK_NEAREST_NODE in reason


def test_the_agent_as_it_ships_presses_nothing() -> None:
    """With the real chat check, which cannot tell here, a fight ends in a hand-back."""
    quiet = draw_hud(skills=Skills.READY)
    world = FakeWorld(
        (3.0, quiet), (30.0, draw_hud(glow=True, target_hp="171/171", skills=Skills.READY))
    )
    DefendingAgent(FakeNodeDetector(), perf_ns=lambda: 0).run(world)
    assert not any(entry.startswith("press") for entry in world.log)
    assert world.log[-1] == DefenceRule.FIGHT_BLOCKED


def test_the_press_carries_the_rules_reason(game: Game) -> None:
    game.attacked()
    game.now += LOOK_S
    turn = game.defence.step(game.sight())
    press = turn.decisions[-1]
    assert isinstance(press, Press)
    assert press.reason.startswith("attack_basic: ")


# --- what starts a timer or a counter again, and what does not ----------------------------------


def test_a_blinking_target_frame_does_not_start_the_hold_again(game: Game) -> None:
    turn = game.look()
    for number in range(30):
        game.target = None if number % 3 == 2 else (480, 480)
        turn = game.look()
        if turn.finish:
            break
    assert turn.finish
    assert game.handed_back == DefenceRule.SELECTED_ONLY


def test_gathering_going_on_starts_the_hold_again(game: Game) -> None:
    for _ in range(3):
        game.target = (480, 480)
        assert not game.watch(1.5).finish
        game.target = None
        assert not game.watch(0.5).holds  # at rest: gathering goes on


def test_an_unknown_picture_is_not_the_end_of_a_hold(game: Game) -> None:
    game.target = (480, 480)
    game.watch(1.0)
    game.known = False
    assert game.watch(0.5).holds
    assert game.defence.mode is DefenceMode.HOLD
    game.known = True
    assert game.watch(0.8).finish
    assert game.handed_back == DefenceRule.SELECTED_ONLY


def test_a_gap_does_not_start_the_wait_for_the_keys_again(game: Game) -> None:
    """The keys are blocked but for single looks at which nobody fights."""
    game.attacked()
    game.busy = "a cast bar is up"
    turn = Turn()
    for number in range(40):
        game.glow = number % 5 != 4
        turn = game.look()
        if turn.finish:
            break
    assert turn.finish
    assert game.pressed == []
    assert game.handed_back == DefenceRule.FIGHT_BLOCKED


def test_what_is_in_the_way_of_no_key_does_not_end_a_fight(game: Game) -> None:
    """One press is enough: the cast bars and flashes of a long fight must not add up."""
    game.attacked((1302, 1302))
    game.look()
    for number in range(600):
        game.target = (1301 - 2 * number, 1302)
        game.busy = "a cast bar is up" if number % 3 else None
        assert not game.look().finish
    assert len(game.pressed) == 1


def test_a_key_that_goes_out_starts_the_wait_again(game: Game) -> None:
    game.attacked()
    hp = 480
    for number in range(4):
        game.busy = "a cast bar is up"
        assert not game.watch(1.5).finish
        game.busy = None
        hp -= 20
        game.target = (hp, 480 - number)
        game.look()
    assert len(game.pressed) == 4


def test_refused_keys_add_up_over_two_fights(game: Game) -> None:
    game.accepts = False
    game.attacked()
    game.watch(1.0)  # two refused
    game.quiet()
    assert not game.watch(3).finish
    game.attacked()
    assert game.watch(0.2).finish
    assert game.handed_back == DefenceRule.KEYS_REFUSED


def test_fights_nobody_was_struck_in_count_towards_the_limit(game: Game) -> None:
    game.archive = TargetVerdict(TargetStanding.UNKNOWN)
    for _ in range(10):
        game.attacked()
        assert not game.watch(1.0).finish
        game.quiet()
        assert not game.watch(3).finish
    assert game.defence.fights == 10
    game.attacked()
    assert game.look().finish
    assert game.handed_back == DefenceRule.TOO_MANY_FIGHTS
    assert game.pressed == []


def test_a_blinking_target_frame_is_no_further_fight(game: Game) -> None:
    game.attacked()
    for number in range(20):
        game.target = None if number % 4 == 3 else (480 - number, 480)
        game.look()
    assert game.defence.fights == 1


def test_a_pause_without_looks_is_not_the_end_of_a_fight(game: Game) -> None:
    game.attacked()
    game.look()
    game.quiet()
    game.now += 5  # no frames came
    game.look()
    assert game.defence.mode is DefenceMode.FIGHT
    game.hud = game.known = False  # and what cannot be read does not end it either
    game.watch(1.5)
    assert game.defence.mode is DefenceMode.FIGHT


def test_a_node_still_to_be_looked_for_survives_another_interruption() -> None:
    machine = InterruptedGathering(Timestamp(monotonic_ns=0, session_ns=0))
    machine.resume(NODE)
    assert machine.errand.target == NODE


def test_obstacles_that_take_turns_add_up(game: Game) -> None:
    game.attacked()
    turn = Turn()
    for number in range(60):
        game.busy = "a cast bar is up" if number % 2 else None
        game.chat = ChatLine.CLOSED if number % 2 else ChatLine.UNKNOWN
        turn = game.look()
        if turn.finish:
            break
    assert turn.finish
    assert game.handed_back == DefenceRule.FIGHT_BLOCKED


# --- knocked down (#212) --------------------------------------------------------------------------


def fall(game: Game) -> Turn:
    """As in `recordings/i199/s45-01`: glow and target go with the first picture of the fall."""
    game.attacked()
    game.watch(1.0)
    game.quiet()
    game.down, game.hp = True, 28
    return game.look()


def test_a_fall_is_waited_out_and_gathering_goes_on(game: Game) -> None:
    turn = fall(game)
    assert (turn.holds, turn.knocked_down) == (True, True)
    assert game.rules[-1] == DefenceRule.KNOCKED_DOWN
    pressed = len(game.pressed)
    for _ in range(600):
        turn = game.look()
        assert (turn.holds, turn.finish, turn.knocked_down) == (True, False, False)
    game.down, game.layer = False, "channeling"  # the cast bar of getting up
    assert game.watch(3.0).holds
    game.layer = "operable"
    assert game.watch(1.9).holds
    turn = game.look()
    while turn.holds:
        assert not turn.finish
        turn = game.look()
    assert turn.resumes
    assert game.rules[-2:] == [DefenceRule.UP_AGAIN, DefenceRule.RESUME_GATHERING]
    assert game.defence.unfinished == NODE
    assert len(game.pressed) == pressed


def test_an_attack_right_after_getting_up_is_a_new_fight(game: Game) -> None:
    fall(game)
    game.watch(5.0)
    game.down = False
    game.look()
    game.attacked()
    game.look()
    assert game.defence.mode is DefenceMode.FIGHT
    assert game.defence.fights == 2


def test_a_character_that_stays_down_hands_back(game: Game) -> None:
    fall(game)
    assert not game.watch(119.0).finish
    assert game.watch(2.0).finish
    assert game.handed_back == DefenceRule.STAYED_DOWN


def test_a_character_that_never_stands_up_hands_back(game: Game) -> None:
    fall(game)
    game.down, game.known = False, False
    assert game.watch(125.0).finish
    assert game.handed_back == DefenceRule.STAYED_DOWN


def test_no_health_without_the_words_is_taken_for_a_death(game: Game) -> None:
    game.hp = 0
    assert game.watch(1.9).holds
    assert game.watch(0.3).finish
    assert game.handed_back == DefenceRule.NO_HEALTH


def test_no_health_right_before_the_fall_is_none(game: Game) -> None:
    game.attacked()
    game.look()
    game.quiet()
    game.hp = 0
    game.watch(0.5)
    game.down = True
    assert game.look().knocked_down


# --- the safety review of 2026-12-25 ------------------------------------------------------------


def test_a_fight_that_begins_on_an_unknown_picture_is_not_lost(game: Game) -> None:
    game.known = False
    game.attacked()
    game.watch(0.6)
    assert game.defence.mode is DefenceMode.FIGHT
    game.known = True
    game.look()
    assert len(game.pressed) == 1


def test_a_stop_of_the_fight_rules_hands_back_at_once_even_on_an_unknown_picture(
    game: Game,
) -> None:
    game.known = False
    game.map_allowed = False
    game.attacked()
    assert game.look().finish
    assert game.handed_back == FightRule.FIGHT_MAP_NOT_ALLOWED


def test_fight_rules_that_have_stopped_unheard_end_the_run(game: Game) -> None:
    game.attacked()
    game.look()
    sight = replace(game.sight(), map_allowed=False)
    ns = round(game.now * 1e9) + 1
    later = Timestamp(monotonic_ns=ns, session_ns=ns)
    game.defence.fight.step(
        FightSight(sight.reading.model_copy(update={"ts": later, "glow_at": later}))
    )
    assert game.look().finish
    assert game.handed_back == DefenceRule.FIGHT_BLOCKED
    assert "stopped already" in game.notes[-1].reason


def test_no_key_goes_with_a_hand_back(game: Game) -> None:
    """Looks 4 s apart: every one of them is due for an attack."""
    game.accepts = False
    game.attacked()
    tried = 0
    turn = Turn()
    for _ in range(6):
        game.now += 4.0
        turn = game.look()
        tried += sum(isinstance(d, Press) for d in turn.decisions)
        if turn.finish:
            break
    assert game.handed_back == DefenceRule.KEYS_REFUSED
    assert not any(isinstance(d, Press) for d in turn.decisions)
    assert tried == 3


@pytest.mark.parametrize(
    ("ago_s", "said"),
    [(1.5, "yes (the last one 1.5 s before)"), (5.0, "no (the last one 5.0 s"), (None, "no (no")],
)
def test_a_fight_says_whether_the_agent_had_clicked(
    game: Game, ago_s: float | None, said: str
) -> None:
    if ago_s is not None:
        game.clicked_ns = round((game.now + LOOK_S - ago_s) * 1e9)
    game.attacked()
    game.look()
    assert game.rules[0] == DefenceRule.FIGHT_BEGAN
    assert said in game.notes[0].reason
    assert len(game.pressed) == 1  # struck back at either way: the user's decision


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"glow": False}, "no fight"),
        ({"target": None}, "no fight"),
        ({"target": (514, 514)}, "another target"),
        ({"archive": TargetVerdict(TargetStanding.CONFIRMED, "纵火者")}, "another target"),
        ({"archive": TargetVerdict(TargetStanding.UNKNOWN)}, "another target"),
        ({"target": (0, 480)}, "dead"),
        ({"busy": "a panel is open"}, "a panel"),
        ({"chat": ChatLine.UNKNOWN}, "chat"),
        ({"known": False}, "unknown"),
        ({"map_allowed": False}, "map"),
        ({"hp": 100}, None),
        ({"down": True}, "on the ground"),
        ({"hp": None}, "cannot be read"),
        ({}, None),
        ({"target": (300, 480)}, None),
    ],
)
def test_the_last_look_before_a_key(
    game: Game, change: dict[str, object], said: str | None
) -> None:
    game.attacked()
    game.now += LOOK_S
    before = game.sight()
    press = game.defence.step(before).decisions[-1]
    assert isinstance(press, Press)
    for name, value in change.items():
        setattr(game, name, value)
    why = game.defence.still(press, before, game.sight())
    assert why is None if said is None else said in (why or "")


def test_the_agent_asks_again_before_the_key_and_notes_its_own_click() -> None:
    """The script goes on while the decision is written down: the fight is over by then."""
    quiet = draw_hud(skills=Skills.READY)
    world = FakeWorld(
        (3.0, quiet),
        (30.0, draw_hud(glow=True, target_hp="171/171", skills=Skills.READY)),
    )
    begun: list[str] = []
    before = world.record

    def record(*args: object) -> None:
        before(*args)  # type: ignore[arg-type]
        reason = str(args[3])
        if reason.startswith(DefenceRule.FIGHT_BEGAN):
            begun.append(reason)

    def fight_ends() -> None:
        world.script[0] = (3.0, quiet)

    world.record = record  # type: ignore[method-assign]
    world.writing = fight_ends
    with contextlib.suppress(Stopped):
        DefendingAgent(
            FakeNodeDetector(detections=[NEAR]), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0
        ).run(world)
    assert world.asked
    assert "no fight" in (world.asked[0] or "")
    assert not any(entry.startswith("press") for entry in world.log)
    assert "own click within 2 s before: " in begun[0]
