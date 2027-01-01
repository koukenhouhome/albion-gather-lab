"""Striking back inside a gathering run (Issue #140): hold, fight, settle, go on gathering.

`Defence` is driven with hand-made readings; the last part runs `DefendingAgent` on drawn frames.
Nothing here can send input: the agent only talks to a fake `DefenceIO`.
"""

import contextlib
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import agl_agent.policy.defence as defence_module
from agl_agent.gear.loadout import WORN, Loadout
from agl_agent.movers import Mover, Movers, Unknown, Why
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
    FightParams,
    FightRule,
    FightSight,
    Look,
    Note,
    Rule,
    Shift,
    TargetVerdict,
    WorldPoint,
)
from agl_agent.policy.defence import (
    DefenceSight,
    Dodge,
    InterruptedGathering,
    Press,
    Turn,
    fights_only,
)
from agl_agent.policy.loop import TERRAIN_VAR
from agl_agent.policy.pointer import Under
from agl_agent.policy.rotation import RotationParams
from agl_agent.state import GAME_TREE, Scene
from agl_agent.state.chat import ChatLine, chat_line
from agl_agent.state.combat import CAST_BAR, Skill, SkillBarLook, SkillLook, SkillState
from agl_agent.state.combat.testing import Skills, draw_hud
from agl_agent.telegraph import CATALOGUE, FEET, Telegraph
from agl_contracts import (
    ClientBox,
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
    skills: SkillBarLook | None = None
    creature: ClientPoint | None = None
    danger: Telegraph | None = None
    chat: ChatLine = ChatLine.CLOSED
    shift: Shift | None = field(default_factory=lambda: Shift(0, 0))
    errand: Errand | None = field(default_factory=lambda: Errand(WorldPoint(0, 0), NODE))
    accepts: bool = True
    clicked_ns: int | None = None
    dodges: list[tuple[float, Dodge]] = field(default_factory=list[tuple[float, Dodge]])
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
            skills=self.skills,
            creature=self.creature,
            danger=() if self.danger is None else (self.danger,),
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
            elif isinstance(decision, Dodge):
                self.dodges.append((round(self.now, 1), decision))
                if self.accepts:
                    self.defence.dodge_sent(decision, sight)
            elif self.accepts:
                self.pressed.append((round(self.now, 1), decision.key))
                self.defence.key_sent(decision, sight)
            else:
                self.defence.key_refused(decision)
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
    assert not game.watch(3.0).finish  # to stop now is to stand there and be hit (#238)
    assert len(game.pressed) == pressed + 1
    game.quiet()
    turn = game.watch(3.0)
    assert (turn.finish, turn.resumes) == (True, False)
    assert game.handed_back == DefenceRule.TOO_MANY_FIGHTS


def test_a_fall_in_the_fight_beyond_the_limit_is_waited_out(game: Game) -> None:
    game.defence.fights = 10
    turn = fall(game)
    assert (turn.knocked_down, turn.finish) == (True, False)
    game.watch(5.0)
    game.down = False
    game.watch(6.0)
    assert DefenceRule.UP_AGAIN in game.rules
    assert DefenceRule.RESUME_GATHERING not in game.rules
    assert game.handed_back == DefenceRule.TOO_MANY_FIGHTS


def test_another_attack_right_after_the_last_fight_is_fought_too(game: Game) -> None:
    game.defence.fights = 10
    game.attacked()
    game.look()
    pressed = len(game.pressed)
    game.quiet()
    game.watch(1.9)
    game.attacked((343, 343))
    assert not game.watch(1.0).finish
    assert len(game.pressed) == pressed + 1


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
        self.aimed: list[ClientPoint] = []
        self.clicks: list[tuple[ClientPoint, str]] = []
        self.asked: list[str | None] = []
        self.enemy: ClientPoint | None = None
        """Where the pointer shows a sword."""
        self.says_no_players = True
        self.lets_attack = True
        self.attacks: list[ClientPoint] = []
        self.attacked: Callable[[], None] = lambda: None
        """What the game does after a click on a creature."""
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

    def zone(self) -> str | None:
        return None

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
        if self.under(click.at) is Under.ENEMY:
            self.log.append("enemy")
            return Clicked.ENEMY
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
        at: ClientPoint | None = None,
    ) -> bool:
        self.writing()
        self.asked.append(still(self.look()))
        if self.asked[-1] is not None:
            return False
        self.log.append(f"press {key}")
        if at is not None:
            self.aimed.append(at)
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
        return self.says_no_players

    def fell(self) -> None:
        self.log.append("fell")

    def point_at(self, look: Look, at: ClientPoint, reason: str) -> Under:
        self.log.append(reason.split(":")[0])
        return self.under(at)

    def under(self, at: ClientPoint) -> Under:
        near = self.enemy is not None and math.hypot(at.x - self.enemy.x, at.y - self.enemy.y) < 60
        return Under.ENEMY if near else Under.GROUND

    def walk(
        self,
        look: Look,
        at: ClientPoint,
        decision: str,
        reason: str,
        expect: str,
        key: FightKey | None = None,
    ) -> bool:
        if self.under(at) is not Under.GROUND:
            return False
        self.log.append(f"walk {reason.split(':')[0]}")
        return True

    def attack(
        self,
        look: Look,
        at: ClientPoint,
        decision: str,
        reason: str,
        expect: str,
        still: Callable[[Look], str | None],
    ) -> bool:
        if not self.lets_attack or self.under(at) is not Under.ENEMY:
            self.log.append("attack refused")
            return False
        assert still(self.look()) is None
        self.log.append(f"attack {reason.split(':')[0]}")
        self.attacks.append(at)
        self.attacked()
        return True

    def restart(self) -> None:
        """The first entry of a new script begins now."""
        self._until = self.now_ns + round(self.script[0][0] * 1e9)

    def wait(self, seconds: float) -> None:
        self.now_ns += round(max(seconds, 0.02) * 1e9)
        if self.now_ns >= self._until:
            self.script.pop(0)
            if not self.script:
                raise Stopped
            self._until = self.now_ns + round(self.script[0][0] * 1e9)


MOA = ClientPoint(x=1160, y=600)
"""Where a creature stands, 164 px from the node `NEAR`."""
NEAR = RawDetection(class_id=0, confidence=0.9, x1=1037, y1=443, x2=1083, y2=497)
"""A live node 100 px from the character, at client (1060, 470)."""
FAR = RawDetection(class_id=0, confidence=0.9, x1=677, y1=673, x2=723, y2=727)
"""Another live node, at client (700, 700), further from the character than `NEAR`."""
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
    assert f"press {FightKey.SKILL_Q}" in world.log[fight:over]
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
    agent = DefendingAgent(FakeNodeDetector(), perf_ns=lambda: 0)
    agent.run(world)
    assert not any(entry.startswith("press") for entry in world.log)
    assert world.log[-1] == DefenceRule.FIGHT_BLOCKED
    assert agent.machine is not None
    assert (agent.machine.ended or "").startswith(DefenceRule.FIGHT_BLOCKED)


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
    assert not game.watch(1.0).finish
    game.quiet()
    assert game.watch(3.0).finish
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
    game.watch(0.5)
    game.attacked()
    game.look()
    assert game.defence.mode is DefenceMode.FIGHT
    assert game.defence.fights == 2


@pytest.mark.parametrize("left_s", [0.5, 2.5, 3.0])
def test_struck_while_getting_up_it_stands_up_first(game: Game, left_s: float) -> None:
    """No key works during that cast, and to hand back is to stand there and be hit (#233)."""
    fall(game)
    game.watch(5.0)
    pressed = len(game.pressed)
    game.down, game.layer, game.busy = False, "channeling", CAST_BAR
    game.look()
    game.attacked()
    assert game.watch(left_s).holds
    assert len(game.pressed) == pressed
    game.busy = None
    assert not game.watch(0.8).finish
    assert game.defence.mode is DefenceMode.FIGHT
    assert len(game.pressed) == pressed + 1


def test_a_look_between_the_words_and_the_cast_bar_begins_no_fight(game: Game) -> None:
    fall(game)
    game.watch(5.0)
    pressed = len(game.pressed)
    game.down = False
    game.attacked()
    game.look()  # neither of the two is seen
    game.busy = CAST_BAR
    assert not game.watch(3.0).finish
    assert len(game.pressed) == pressed
    game.busy = None
    assert not game.watch(0.8).finish
    assert len(game.pressed) == pressed + 1


def test_a_cast_that_never_ends_after_a_fall_hands_back(game: Game) -> None:
    fall(game)
    game.down, game.busy = False, CAST_BAR
    game.attacked()
    assert not game.watch(118.0).finish
    assert game.watch(3.0).finish
    assert game.handed_back == DefenceRule.STAYED_DOWN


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


def test_another_level_is_another_target(game: Game) -> None:
    game.attacked()
    before = game.sight()
    target = before.reading.target
    assert target is not None
    other = before.reading.model_copy(update={"target": target.model_copy(update={"level": 4})})
    press = Press(FightKey.SPACE, "", "", "")
    assert game.defence.still(press, before, before) is None
    assert "another target" in (
        game.defence.still(press, before, replace(before, reading=other)) or ""
    )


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


# --- striking first (#214) ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({}, None),
        ({"hp": 1615}, None),  # 70.0%
        ({"hp": 1614}, "below 70%"),
        ({"hp": None}, "cannot be read"),
        ({"map_allowed": False}, "not authorised"),
        ({"no_players": False}, "no player"),
        ({"target": (480, 480)}, "a target"),
        ({"glow": True}, "a target or a fight"),
        ({"hud": False}, "cannot be read"),
        ({"busy": "the character is mounted"}, "mounted"),
        ({"chat": ChatLine.UNKNOWN}, "chat"),
        ({"known": False}, "unknown"),
        ({"down": True}, "on the ground"),
    ],
)
def test_when_an_attack_may_be_begun(
    game: Game, change: dict[str, object], said: str | None
) -> None:
    game.no_players = True
    for name, value in change.items():
        setattr(game, name, value)
    why = game.defence.may_start(game.sight())
    assert why is None if said is None else said in (why or "")


def strike_first(game: Game) -> None:
    game.no_players = True
    game.look()
    assert game.defence.may_start(game.sight()) is None
    game.defence.attack_begun(game.sight(), WorldPoint(200, 100), NODE)


def test_a_click_on_a_creature_needs_no_key(game: Game) -> None:
    strike_first(game)
    game.target = (480, 480)
    assert game.watch(4.0).holds  # it walks up; longer than a mere target frame may stay
    game.attacked()
    game.watch(3.0)
    assert game.pressed == []
    assert "the agent struck first" in next(n.reason for n in game.notes)
    game.target = (343, 343)  # another one joins in: that one was not clicked
    game.look()
    assert len(game.pressed) == 1


def test_a_click_that_does_nothing_is_followed_by_a_key(game: Game) -> None:
    strike_first(game)
    game.attacked()
    game.watch(4.2)
    assert len(game.pressed) == 1


def test_an_attack_that_does_not_begin_leaves_the_place_alone(game: Game) -> None:
    strike_first(game)
    assert game.watch(7.8).holds
    assert not game.watch(2.0).finish
    assert game.rules[-2:] == [DefenceRule.ATTACK_NOT_BEGUN, DefenceRule.RESUME_GATHERING]
    assert game.defence.unfinished == NODE
    now = round(game.now * 1e9)
    assert game.defence.is_left_alone(WorldPoint(220, 100), now)
    assert not game.defence.is_left_alone(WorldPoint(500, 100), now)
    assert not game.defence.is_left_alone(WorldPoint(220, 100), now + 121 * 10**9)
    game.attacked()  # by somebody else, later: the old click is no attack on that one
    game.look()
    assert len(game.pressed) == 1


def test_after_three_attacks_that_began_nothing_it_only_gathers(game: Game) -> None:
    """A creature that can be pointed at but not fought, and walks on each time (#233)."""
    for number in range(3):
        game.no_players = True
        game.look()
        assert game.defence.may_start(game.sight()) is None
        game.defence.attack_begun(game.sight(), WorldPoint(1000 * number, 0), NODE)
        assert not game.watch(9.0).holds
    assert "began no fight" in (game.defence.may_start(game.sight()) or "")
    assert not game.watch(1.0).holds  # gathering goes on
    game.attacked()  # one that can be fought
    game.watch(1.0)
    game.quiet()
    game.watch(3.0)
    assert game.defence.may_start(game.sight()) is None


def test_after_ten_fights_none_is_begun(game: Game) -> None:
    game.no_players = True
    for number in range(10):
        assert game.defence.may_start(game.sight()) is None
        game.attacked((400 + number, 400 + number))
        game.look()
        game.quiet()
        game.watch(3.0)
    assert "10 fights in this run" in (game.defence.may_start(game.sight()) or "")


def test_no_attack_is_begun_near_a_fall_for_the_rest_of_the_run(game: Game) -> None:
    fall(game)
    now = round(game.now * 1e9)
    assert game.defence.is_left_alone(WorldPoint(500, 0), now + 10**13)
    assert not game.defence.is_left_alone(WorldPoint(700, 0), now)


def quiet_picture() -> Pixels:
    return textured(draw_hud(skills=Skills.READY))


def fight_and_win(world: FakeWorld) -> Callable[[], None]:
    """What the game shows after the click: the fight, then nobody."""

    def begin() -> None:
        world.enemy = None
        hurt = textured(draw_hud(glow=True, target_hp="95/171", skills=Skills.READY))
        world.script[:] = [(2.0, hurt), (6.0, quiet_picture())]
        world.restart()

    return begin


def test_what_stands_where_to_click_is_attacked_and_the_node_comes_next() -> None:
    world = FakeWorld((3.0, quiet_picture()))
    world.enemy = ClientPoint(x=1060, y=470)  # right on the node
    world.attacked = fight_and_win(world)
    with pytest.raises(Stopped):
        DefendingAgent(
            FakeNodeDetector(detections=[NEAR]), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0
        ).run(world)
    assert world.attacks == [ClientPoint(x=1060, y=470)]
    assert f"attack {DefenceRule.STRIKE_IN_THE_WAY}" in world.log
    assert not any(entry.startswith("press") for entry in world.log)
    after = world.log[world.log.index(DefenceRule.RESUME_GATHERING) :]
    assert DefenceRule.CLICK_UNFINISHED_NODE in after


@pytest.mark.parametrize("why", ["players", "refused"])
def test_what_stands_in_the_way_is_gone_round_when_it_may_not_be_attacked(why: str) -> None:
    world = FakeWorld((3.0, quiet_picture()))
    world.enemy = ClientPoint(x=1060, y=470)
    world.says_no_players = why != "players"
    world.lets_attack = why != "refused"
    with pytest.raises(Stopped):
        DefendingAgent(
            FakeNodeDetector(detections=[NEAR, FAR]),
            chat=lambda _: ChatLine.CLOSED,
            perf_ns=lambda: 0,
        ).run(world)
    assert world.attacks == []
    assert world.clicks[0][0] == ClientPoint(x=700, y=700)  # the other node


def test_what_stands_in_the_way_near_a_lost_fight_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def everywhere(*_: object) -> bool:
        return True

    monkeypatch.setattr(Defence, "is_left_alone", everywhere)
    world = FakeWorld((3.0, quiet_picture()))
    world.enemy = ClientPoint(x=1060, y=470)
    with pytest.raises(Stopped):
        DefendingAgent(
            FakeNodeDetector(detections=[NEAR, FAR]),
            chat=lambda _: ChatLine.CLOSED,
            perf_ns=lambda: 0,
        ).run(world)
    assert world.attacks == []


@pytest.mark.parametrize("what", ["authorisation", "fight"])
def test_the_last_look_before_an_attack_asks_all_conditions_again(
    monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    """The authorisation ends, or a creature strikes, while the click is written down (#233)."""
    world = FakeWorld((3.0, quiet_picture()))
    world.enemy = ClientPoint(x=1060, y=470)
    allowed, answers = [True], list[str | None]()

    def attack(*args: Any) -> bool:
        still: Callable[[Look], str | None] = args[-1]
        answers.append(still(world.look()))
        if what == "authorisation":
            allowed[0] = False
        else:
            world.script[0] = (3.0, draw_hud(glow=True, target_hp="171/171", skills=Skills.READY))
        still(world.look())  # the glow counts from its second look on
        answers.append(still(world.look()))
        raise Stopped

    monkeypatch.setattr(world, "attack", attack)
    monkeypatch.setattr(world, "map_allowed", lambda: allowed[0])
    with pytest.raises(Stopped):
        DefendingAgent(
            FakeNodeDetector(detections=[NEAR]), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0
        ).run(world)
    said = "not authorised" if what == "authorisation" else "a target or a fight"
    assert answers[0] is None
    assert said in (answers[1] or "")


def test_a_fall_is_counted_for_the_authorisation(monkeypatch: pytest.MonkeyPatch) -> None:
    fight = textured(draw_hud(glow=True, target_hp="171/171", skills=Skills.READY))
    world = FakeWorld((2.0, quiet_picture()), (1.0, fight), (3.0, quiet_picture()))

    def lies(_frame: Frame) -> bool:
        return len(world.script) == 1

    monkeypatch.setattr(defence_module, "knocked_down", lies)
    with pytest.raises(Stopped):
        DefendingAgent(FakeNodeDetector(), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0).run(
            world
        )
    assert world.log.count("fell") == 1


class Moving:
    """In place of `MoverWatch`: something moves at `MOA`, whatever the picture shows."""

    def see(self, _pixels: Pixels, _shift: Shift | None, at_s: float) -> Movers:
        box = ClientBox(x1=MOA.x - 40, y1=MOA.y - 60, x2=MOA.x + 40, y2=MOA.y + 60)
        return Movers((Mover(box, 0.9, 0.0),), at_s)


def node_later(world: FakeWorld) -> FakeNodeDetector:
    """`NEAR` shows up after a second: the first looks do not know the health yet."""
    detector, wait, start = FakeNodeDetector(), world.wait, world.now_ns

    def waited(seconds: float) -> None:
        wait(seconds)
        if world.now_ns - start > 10**9:
            detector.detections = [NEAR]

    world.wait = waited
    return detector


@pytest.mark.parametrize("sword", [True, False])
def test_what_moves_beside_the_node_is_pointed_at_and_attacked_only_if_it_can_be(
    monkeypatch: pytest.MonkeyPatch, sword: bool
) -> None:
    monkeypatch.setattr(defence_module, "MoverWatch", Moving)
    world = FakeWorld((3.0, quiet_picture()))
    world.enemy = MOA if sword else None
    world.attacked = fight_and_win(world)
    with pytest.raises(Stopped):
        DefendingAgent(node_later(world), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0).run(
            world
        )
    log = world.log[world.log.index(DefenceRule.LOOK_NEAR_NODE) :]
    assert Rule.CLICK_NEAREST_NODE not in world.log[: -len(log)]
    if sword:
        assert log[1] == f"attack {DefenceRule.STRIKE_NEAR_NODE}"
        assert world.attacks == [MOA]
    else:  # a player, a horse: gather, and do not point at it again and again
        assert world.attacks == []
        assert world.log.count(DefenceRule.LOOK_NEAR_NODE) == 1
        assert log[1] == Rule.CLICK_NEAREST_NODE


def test_attacks_that_are_refused_do_not_keep_it_from_gathering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(defence_module, "MoverWatch", Moving)
    world = FakeWorld((6.0, quiet_picture()))
    world.enemy, world.lets_attack = MOA, False
    with pytest.raises(Stopped):
        DefendingAgent(node_later(world), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0).run(
            world
        )
    assert world.log.count("attack refused") == 3
    assert Rule.CLICK_NEAREST_NODE in world.log


def test_with_self_defence_the_obstacle_map_is_used_too(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TERRAIN_VAR, raising=False)
    world = FakeWorld((1.0, quiet_picture()))
    agent = DefendingAgent(FakeNodeDetector(), perf_ns=lambda: 0)
    seen: set[bool] = set()
    wait = world.wait

    def look_at_the_map(seconds: float) -> None:
        seen.add(agent.map is not None)
        wait(seconds)

    monkeypatch.setattr(world, "wait", look_at_the_map)
    with pytest.raises(Stopped):
        agent.run(world)
    assert seen == {True}
    assert agent.map is None


def test_after_a_walk_it_looks_what_moves_before_it_clicks_a_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NotYet:
        def see(self, _pixels: Pixels, _shift: Shift | None, _at_s: float) -> Unknown:
            return Unknown(Why.WALKING)

    monkeypatch.setattr(defence_module, "MoverWatch", NotYet)
    clicked: dict[bool, float] = {}
    for allowed in (True, False):
        world = FakeWorld((6.0, quiet_picture()))
        world.says_no_players = allowed
        start, before = world.now_ns, world.click

        def note(look: Look, click: Click, allowed: bool = allowed) -> Clicked:
            clicked.setdefault(allowed, (world.now_ns - start) / 1e9)  # noqa: B023
            return before(look, click)  # noqa: B023

        world.click = note
        with pytest.raises(Stopped):
            DefendingAgent(
                node_later(world), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0
            ).run(world)
    assert clicked[True] - clicked[False] == pytest.approx(1.5, abs=0.3)  # not for ever


def test_a_run_whose_time_is_up_attacks_nothing_more(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(defence_module, "MoverWatch", Moving)
    world = FakeWorld((3.0, quiet_picture()))
    world.enemy = MOA
    agent = DefendingAgent(
        node_later(world), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0, run_s=0.5
    )
    agent.run(world)  # it ends by itself, before the script does
    assert world.attacks == []
    assert world.clicks == []
    assert agent.machine is not None
    assert (agent.machine.ended or "").startswith(Rule.TIME_UP)


def test_the_first_looks_of_a_run_wait_for_the_health(monkeypatch: pytest.MonkeyPatch) -> None:
    """The node is there from the start, and the health is read from the second look on. In the game
    (2026-12-28) the first node was clicked at once with a moa beside it."""
    monkeypatch.setattr(defence_module, "MoverWatch", Moving)
    world = FakeWorld((3.0, quiet_picture()))
    world.enemy = MOA
    world.attacked = fight_and_win(world)
    with pytest.raises(Stopped):
        DefendingAgent(
            FakeNodeDetector(detections=[NEAR]), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0
        ).run(world)
    assert world.attacks == [MOA]
    attack = world.log.index(f"attack {DefenceRule.STRIKE_NEAR_NODE}")
    assert Rule.CLICK_NEAREST_NODE not in world.log[:attack]


@pytest.mark.parametrize(("allowed", "seconds"), [(True, 1.5), (False, 0.0)])
def test_health_that_is_never_read_holds_a_node_up_only_for_a_moment(
    monkeypatch: pytest.MonkeyPatch, allowed: bool, seconds: float
) -> None:
    """And not at all where no attack may be begun anyway."""
    monkeypatch.setattr(defence_module, "MoverWatch", Moving)
    see = DefendingAgent._see  # pyright: ignore[reportPrivateUsage]

    def without_health(*args: Any) -> DefenceSight:
        sight = see(*args)
        return replace(sight, reading=sight.reading.model_copy(update={"hp": gauge(None, 2307)}))

    monkeypatch.setattr(DefendingAgent, "_see", without_health)
    world = FakeWorld((6.0, quiet_picture()))
    world.says_no_players = allowed
    start, before, clicked = world.now_ns, world.click, list[float]()

    def note(look: Look, click: Click) -> Clicked:
        clicked.append((world.now_ns - start) / 1e9)
        return before(look, click)

    world.click = note
    with pytest.raises(Stopped):
        DefendingAgent(
            FakeNodeDetector(detections=[NEAR]), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0
        ).run(world)
    assert clicked[0] == pytest.approx(seconds, abs=0.3)
    assert world.attacks == []


@pytest.mark.parametrize(
    ("change", "lacks"),
    [
        ({"hp": None}, True),
        ({}, False),
        ({"hp": 500}, False),
        ({"hp": None, "no_players": False}, False),
        ({"hp": None, "map_allowed": False}, False),
        ({"hp": None, "busy": "the character is mounted"}, False),
        ({"hp": None, "glow": True}, False),
    ],
)
def test_when_only_the_health_is_missing(
    game: Game, change: dict[str, object], lacks: bool
) -> None:
    game.no_players = True
    for name, value in change.items():
        setattr(game, name, value)
    assert game.defence.lacks_health(game.sight()) is lacks


def test_a_repeated_frame_after_an_attack_clicks_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The capture stands for half a second right after the click on the creature."""
    monkeypatch.setattr(defence_module, "MoverWatch", Moving)
    world = FakeWorld((3.0, quiet_picture()))
    world.enemy = MOA
    look, stuck = world.look, list[Look]()

    def again() -> Look:
        return stuck.pop() if stuck else look()

    def begin() -> None:
        fight_and_win(world)()
        last = look()
        stuck.extend([last, last, last])

    world.look, world.attacked = again, begin
    with pytest.raises(Stopped):
        DefendingAgent(node_later(world), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0).run(
            world
        )
    struck = world.log.index(f"attack {DefenceRule.STRIKE_NEAR_NODE}")
    assert world.log[struck + 1] == DefenceRule.FIGHT_BEGAN


def test_the_very_picture_an_attack_was_decided_on_clicks_no_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(defence_module, "MoverWatch", Moving)
    world = FakeWorld((3.0, quiet_picture()))
    world.enemy = MOA
    look, attack, stuck = world.look, world.attack, list[Look]()

    def strike(first: Look, *args: Any) -> bool:
        done = attack(first, *args)
        stuck.extend([first] * 3)
        return done

    monkeypatch.setattr(world, "look", lambda: stuck.pop() if stuck else look())
    monkeypatch.setattr(world, "attack", strike)
    world.attacked = fight_and_win(world)
    with pytest.raises(Stopped):
        DefendingAgent(node_later(world), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0).run(
            world
        )
    struck = world.log.index(f"attack {DefenceRule.STRIKE_NEAR_NODE}")
    assert world.log[struck + 1] == DefenceRule.FIGHT_BEGAN


def test_it_looks_what_moves_again_after_a_fight(monkeypatch: pytest.MonkeyPatch) -> None:
    class Later(Moving):
        """Unknown for the first half second after every break, as after a walk."""

        def __init__(self) -> None:
            self.at_s = self.since_s = -10.0

        def see(self, pixels: Pixels, shift: Shift | None, at_s: float) -> Movers | Unknown:  # type: ignore[override]
            if at_s - self.at_s > 0.6:
                self.since_s = at_s
            self.at_s = at_s
            known = at_s - self.since_s > 0.5
            return super().see(pixels, shift, at_s) if known else Unknown(Why.GAP)

    monkeypatch.setattr(defence_module, "MoverWatch", Later)
    world = FakeWorld((3.0, quiet_picture()))
    world.enemy = MOA
    win = fight_and_win(world)

    def begin() -> None:
        win()
        if len(world.attacks) == 1:
            world.enemy = MOA  # a second one beside the node

    world.attacked = begin
    with pytest.raises(Stopped):
        DefendingAgent(node_later(world), chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0).run(
            world
        )
    assert world.attacks == [MOA, MOA]
    assert Rule.CLICK_NEAREST_NODE not in world.log[: world.log.index(DefenceRule.RESUME_GATHERING)]


# --- skills (Issue #224) -----------------------------------------------------------------------

READY_BAR = SkillBarLook({skill: SkillLook(SkillState.READY) for skill in Skill})
AIMING = SkillBarLook(aiming=True)


def after_a_skill(game: Game) -> None:
    """Q went out just as the target died, and the game waits for another one."""
    game.skills = READY_BAR
    game.attacked((100, 480))
    game.look()
    assert [key for _, key in game.pressed] == [FightKey.SKILL_Q]
    game.quiet()
    game.skills = AIMING


def test_choosing_a_target_nobody_wants_is_cancelled(game: Game) -> None:
    after_a_skill(game)
    game.watch(0.3)
    assert len(game.pressed) == 1
    game.look()
    assert game.pressed[-1][1] is FightKey.CANCEL
    game.skills = READY_BAR
    game.watch(4.0)
    assert game.defence.mode is DefenceMode.GATHER
    assert len(game.pressed) == 2


def test_gathering_does_not_go_on_while_the_game_waits_for_a_target(game: Game) -> None:
    """Esc did not help twice: hand back instead of clicking something in that state."""
    after_a_skill(game)
    game.watch(20.0)
    assert [key for _, key in game.pressed].count(FightKey.CANCEL) == 2
    assert game.handed_back == DefenceRule.NOT_SETTLED


def test_the_users_own_aiming_is_left_alone(game: Game) -> None:
    game.skills = AIMING
    game.watch(5.0)
    assert game.pressed == []


def cancels(game: Game) -> list[float]:
    return [at for at, key in game.pressed if key is FightKey.CANCEL]


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"down": True}, "on the ground"),
        ({"hp": 0}, "no health"),
        ({"chat": ChatLine.OPEN}, "chat line is open"),
    ],
)
def test_no_esc_when_down_dead_or_in_the_chat(
    game: Game, change: dict[str, object], said: str
) -> None:
    """The game may wait for no target at all, and then Esc opens the menu (#233)."""
    after_a_skill(game)
    press = Press(FightKey.CANCEL, "stop choosing a target", "cancel_aim: it waits", "no more")
    before = game.sight()
    for name, value in change.items():
        setattr(game, name, value)
    game.watch(1.5)
    assert cancels(game) == []
    assert said in (game.defence.still(press, before, game.sight()) or "")


def test_only_soon_after_a_skill_of_its_own_it_presses_esc(game: Game) -> None:
    after_a_skill(game)
    game.skills = READY_BAR
    game.watch(10.0)
    game.skills = AIMING
    game.watch(3.0)
    assert cancels(game) == []


def test_the_second_esc_waits_as_long_as_the_first(game: Game) -> None:
    after_a_skill(game)
    game.watch(2.0)
    first, second = cancels(game)
    assert second - first >= game.defence.params.aim_s


def test_no_esc_on_a_picture_the_tree_does_not_know(game: Game) -> None:
    """A lost connection fades the buttons too."""
    after_a_skill(game)
    game.known = False
    game.watch(2.0)
    assert cancels(game) == []


def test_no_esc_goes_with_a_hand_back() -> None:
    """Whenever the game begins to wait for a target, also when Esc is due on the very last look."""
    for looks in range(30):
        game = Game(skills=READY_BAR)
        game.attacked()
        game.look()
        game.hp = None  # hands back after two seconds
        turn = Turn()
        for number in range(60):
            game.skills = AIMING if number >= looks else READY_BAR
            turn = game.look()
            if turn.finish:
                break
        assert game.handed_back == FightRule.FIGHT_UNREADABLE
        assert not any(isinstance(decision, Press) for decision in turn.decisions)


def test_a_refused_esc_is_no_refused_attack(game: Game) -> None:
    after_a_skill(game)
    game.accepts = False
    game.watch(5.0)
    assert game.handed_back is None


def test_the_cast_of_the_agents_own_skill_does_not_end_the_fight(game: Game) -> None:
    game.skills = READY_BAR
    game.attacked((685, 685))
    game.look()
    assert game.pressed[-1][1] is FightKey.SKILL_E
    game.busy = "a cast bar is up"
    game.watch(2.4)
    assert game.handed_back is None
    game.watch(3.0)  # but a cast bar that never goes away is in the way
    assert game.handed_back == DefenceRule.FIGHT_BLOCKED


def test_a_skill_that_is_not_ready_any_more_does_not_go_out(game: Game) -> None:
    game.skills = READY_BAR
    game.attacked((685, 685))
    before = game.sight()
    press = Press(FightKey.SKILL_E, "strike back with e", "attack_skill: E is ready", "it hurts")
    assert game.defence.still(press, before, before) is None
    cooling = SkillBarLook({Skill.E: SkillLook(SkillState.COOLING, 14)})
    why = game.defence.still(press, before, replace(before, skills=cooling))
    assert why == "E is not ready any more (cooling)"


def test_esc_goes_out_only_while_the_game_waits_for_a_target(game: Game) -> None:
    press = Press(FightKey.CANCEL, "stop choosing a target", "cancel_aim: it waits", "no more")
    sight = game.sight()
    assert game.defence.still(press, sight, replace(sight, skills=AIMING)) is None
    assert game.defence.still(press, sight, sight) == "the game waits for no target any more"


# --- W, sent towards the target (Issue #231) ------------------------------------------------------

ONLY_W = SkillBarLook(
    {
        Skill.Q: SkillLook(SkillState.READY),
        Skill.W: SkillLook(SkillState.READY),
        Skill.E: SkillLook(SkillState.COOLING, 9),
    }
)
TO_THE_RIGHT = ClientPoint(x=1300, y=500)


def test_w_goes_out_with_the_place_to_click(game: Game) -> None:
    game.skills, game.creature, game.no_players = ONLY_W, TO_THE_RIGHT, True
    game.attacked((685, 685))
    turn = game.look()
    press = turn.decisions[-1]
    assert isinstance(press, Press)
    assert (press.key, press.at) == (FightKey.SKILL_W, ClientPoint(x=1410, y=500))


def test_w_is_held_back_when_the_target_moved_round_or_is_not_seen(game: Game) -> None:
    game.skills, game.creature, game.no_players = ONLY_W, TO_THE_RIGHT, True
    game.attacked((685, 685))
    before = game.sight()
    press = Press(FightKey.SKILL_W, "w", "attack_skill: W", "it hurts", ClientPoint(x=1164, y=500))
    assert game.defence.still(press, before, before) is None
    behind = replace(before, creature=ClientPoint(x=700, y=500))
    assert game.defence.still(press, before, behind) == "the target stands another way now"
    why = game.defence.still(press, before, replace(before, creature=None))
    assert why == "where the target stands is not seen any more"
    why = game.defence.still(press, before, replace(before, no_players=False))
    assert why == "W may hurt a player here"


def test_w_is_not_used_where_a_player_may_stand_by(game: Game) -> None:
    """It bursts over five metres; Q and E only hit the target."""
    game.skills, game.creature = ONLY_W, TO_THE_RIGHT
    game.attacked((1302, 1302))
    game.watch(1.0)
    keys = [key for _, key in game.pressed]
    assert FightKey.SKILL_Q in keys
    assert FightKey.SKILL_W not in keys


def test_a_refused_w_ends_no_fight_and_q_follows(game: Game) -> None:
    game.skills, game.creature, game.no_players = ONLY_W, TO_THE_RIGHT, True
    game.attacked((856, 856))
    game.accepts = False
    game.look()
    game.accepts = True
    game.watch(1.5)
    assert game.handed_back is None
    assert FightKey.SKILL_Q in [key for _, key in game.pressed]
    assert FightKey.SKILL_W not in [key for _, key in game.pressed]


def test_the_whole_loop_finds_the_target_and_sends_w_at_it() -> None:
    """Its bar floats to the right of the character; W comes first here for any target."""
    sheet = cv2.imread(str(Path(__file__).with_name("data") / "health_bars.png"))
    assert sheet is not None
    quiet = textured(draw_hud(skills=Skills.READY))
    fight = textured(draw_hud(glow=True, target_hp="171/171", skills=Skills.READY))
    fight[400:440, 1300:1430, :3] = sheet[:40]
    world = FakeWorld((3.0, quiet), (0.6, fight), (4.0, quiet))
    world.says_no_players = True
    rotation = RotationParams(first_health=100, least_health=100)
    defence = DefenceParams(fight=FightParams(rotation=rotation))
    agent = DefendingAgent(
        FakeNodeDetector(), None, defence, chat=lambda _: ChatLine.CLOSED, perf_ns=lambda: 0
    )
    with pytest.raises(Stopped):
        agent.run(world)
    assert f"press {FightKey.SKILL_W}" in world.log
    at = world.aimed[0]
    assert at.x > 1200
    assert abs(at.y - 500) < 25


# --- out of a skill's way (#241) ---------------------------------------------------------------


def area(name: str, x: float = FEET.x, y: float = FEET.y, age_s: float = 0.1) -> Telegraph:
    skill = next(found for found in CATALOGUE if found.name == name)
    return Telegraph(skill, x, y, 180, 0.8, age_s)


def test_it_walks_out_of_a_skills_area_and_then_strikes_on(game: Game) -> None:
    game.attacked()
    game.look()
    game.danger = circle = area("thrown circle")
    game.look()
    game.danger, game.shift = None, Shift(-20, 0)  # not seen while the picture moves
    game.watch(0.6)
    ((_, dodge),) = game.dodges
    assert circle.depth(dodge.at.x, dodge.at.y) <= -15
    assert dodge.reason.startswith(f"{DefenceRule.DODGE_SKILL}: thrown circle")
    assert len(game.pressed) == 1  # no key while it walks: that would stop it
    game.watch(1)
    assert [key for _, key in game.pressed] == [FightKey.SPACE] * 2


def test_when_it_does_not_move_it_tries_another_way(game: Game) -> None:
    game.attacked((1028, 1028))
    game.look()
    game.danger = area("fire circle")
    game.watch(1.6)  # the picture stands still all the time
    ways = [
        math.degrees(math.atan2(dodge.at.y - FEET.y, dodge.at.x - FEET.x))
        for _, dodge in game.dodges
    ]
    assert len(ways) >= 2
    assert abs(math.remainder(ways[1] - ways[0], 360)) >= 39


def test_it_strikes_on_only_once_it_is_out(game: Game) -> None:
    """Seen in the game: the space bar stopped the walk inside the circle, 350 health lost."""
    game.attacked((1302, 1302))
    game.look()
    game.danger = area("thrown circle")
    game.look()
    game.danger = None  # the picture moves: nothing is seen on the ground
    game.shift = Shift(-10, 0)
    game.watch(1.1)  # 110 of 130 px, later than reckoned
    assert len(game.pressed) == 1
    game.watch(0.4)
    assert len(game.pressed) == 2


def test_after_a_walk_that_seemed_stuck_it_strikes_on(game: Game) -> None:
    """Seen in the game: it stood there for 7.8 s (user, 2027-01-01)."""
    game.attacked((480, 480))
    game.look()
    game.danger = area("strip", x=FEET.x + 200, age_s=0.2)
    game.look()
    assert len(game.dodges) == 1
    game.danger = None
    game.watch(1.6)  # the picture never moved
    assert [key for _, key in game.pressed] == [FightKey.SPACE] * 2


def test_while_it_walks_it_goes_on(game: Game) -> None:
    game.attacked((1028, 1028))
    game.look()
    game.danger = area("fire circle")
    game.look()
    game.shift = Shift(-20, 0)
    game.watch(0.7)
    assert len(game.dodges) == 1


def test_outside_the_area_it_strikes_on(game: Game) -> None:
    game.attacked()
    game.danger = area("circle around itself", x=FEET.x + 140)
    game.watch(2)
    assert not game.dodges
    assert len(game.pressed) == 1


def test_too_late_it_stands_and_strikes(game: Game) -> None:
    game.attacked()
    game.danger = area("thrown circle", age_s=1.3)
    game.watch(0.3)
    assert not game.dodges
    assert game.pressed
    assert game.rules.count(DefenceRule.TOO_LATE_TO_DODGE) == 1


def test_a_refused_walk_is_tried_elsewhere_a_few_times(game: Game) -> None:
    game.attacked()
    game.look()
    game.accepts = False
    game.danger = area("thrown circle")
    game.watch(1)
    tried = [dodge.at for _, dodge in game.dodges]
    assert len(tried) == len(set(tried)) == DefenceParams().dodge_tries


@pytest.mark.parametrize("hindrance", ["map", "panel", "off"])
def test_when_it_does_not_walk(game: Game, hindrance: str) -> None:
    if hindrance == "off":
        game.defence = Defence(DefenceParams(dodge=False))
    game.attacked()
    game.look()
    game.danger = area("thrown circle")
    if hindrance == "map":
        game.map_allowed = False
    if hindrance == "panel":
        game.known = False
    game.watch(0.5)
    assert not game.dodges


def test_a_second_area_after_the_first_is_avoided_as_well(game: Game) -> None:
    game.attacked((1302, 1302))
    game.danger = area("thrown circle")
    game.watch(0.5)
    game.danger = None
    game.watch(3)
    game.danger = area("thrown circle")
    game.watch(0.5)
    assert len(game.dodges) == 2


# --- the skills of the armour, the helmet and the boots (Issue #246) ----------------------------


def armoured(game: Game, *ready: Skill, on: bool = True, loadout: Loadout | None = WORN) -> None:
    """In a fight with these skills ready, and nothing to strike with but the space bar."""
    fight = FightParams(rotation=RotationParams(loadout=loadout))
    game.defence = Defence(DefenceParams(armour=on, fight=fight))
    game.skills = SkillBarLook({skill: SkillLook(SkillState.READY) for skill in ready})
    game.attacked()
    game.watch(1)
    game.pressed.clear()


def test_it_runs_out_of_an_area_that_walking_leaves_too_late(game: Game) -> None:
    armoured(game, Skill.R, Skill.D, Skill.F)
    game.danger = area("thrown circle", age_s=0.8)
    game.look()
    ((_, dodge),) = game.dodges
    assert dodge.key is FightKey.SKILL_F
    assert not game.pressed


def test_other_armour_skills_are_used_for_what_they_do(game: Game) -> None:
    """Frost Shield on R takes a blow, later than Everlasting Spirit would. A skill that heals
    outside fights, a push, a block that ends the fighting for 4 s and a leap to a place do not."""
    armoured(game, Skill.R, loadout=Loadout.of("FROSTSHIELD"))
    game.danger = area("thrown circle", age_s=1.2)
    game.look()
    assert [key for _, key in game.pressed] == [FightKey.SKILL_R]
    for push in ("PBAOE_KNOCKBACK", "ICEBLOCK2"):
        useless = Loadout.of("OUTOFCOMBATHEAL", push, "DODGE")
        armoured(game, Skill.R, Skill.D, Skill.F, loadout=useless)
        game.danger = area("thrown circle", age_s=1.2)
        game.look()
        assert not game.pressed
        assert not game.dodges


def test_without_a_loadout_only_the_basic_attack_is_left_and_the_log_says_why(game: Game) -> None:
    rotation = RotationParams(loadout=None)
    game.defence = Defence(DefenceParams(armour=True, fight=FightParams(rotation=rotation)))
    game.skills = READY_BAR
    game.attacked()
    turns = [game.look() for _ in range(10)]
    presses = [d for turn in turns for d in turn.decisions if isinstance(d, Press)]
    assert {press.key for press in presses} == {FightKey.SPACE}
    assert "which skills are on the keys is not known" in presses[0].reason


def test_a_wide_skill_is_held_back_when_players_may_be_near_after_all(game: Game) -> None:
    """Flame Blast needs no click, but hurts as far around its target as W does now."""
    loadout = Loadout.of("FIRESTAFFBOLT2", "FIRESTAFFIGNITE2_SPREAD", "PYROBLAST_SKILLSHOT")
    fight = FightParams(rotation=RotationParams(loadout=loadout))
    game.defence = Defence(DefenceParams(fight=fight))
    game.skills, game.no_players = READY_BAR, True
    game.attacked()
    game.look()
    before = game.sight()
    press = Press(FightKey.SKILL_W, "w", "attack_skill: W", "it hurts")
    assert game.defence.still(press, before, game.sight()) is None
    game.no_players = False
    assert game.defence.still(press, before, game.sight()) == "W may hurt a player here"
    pyroblast = replace(press, key=FightKey.SKILL_E)
    assert game.defence.still(pyroblast, before, game.sight()) is None


def test_it_walks_when_there_is_time(game: Game) -> None:
    armoured(game, Skill.R, Skill.D, Skill.F)
    game.danger = area("thrown circle")
    game.look()
    ((_, dodge),) = game.dodges
    assert dodge.key is None


@pytest.mark.parametrize(
    ("ready", "key"),
    [
        ((Skill.R, Skill.D, Skill.F), FightKey.SKILL_R),
        ((Skill.D,), FightKey.SKILL_D),
        ((), None),
    ],
)
def test_it_shields_itself_when_there_is_no_way_out(
    game: Game, ready: tuple[Skill, ...], key: FightKey | None
) -> None:
    armoured(game, *ready)
    game.danger = area("thrown circle", age_s=1.2)
    game.look()
    assert not game.dodges
    assert [pressed for _, pressed in game.pressed] == ([] if key is None else [key])
    assert (DefenceRule.TOO_LATE_TO_DODGE in game.rules) is (key is None)


@pytest.mark.parametrize(
    ("hp", "falls", "mp", "expected"),
    [
        (1000, True, 352, [FightKey.SKILL_R]),
        (1000, True, 40, [FightKey.SKILL_D]),  # R takes 15 % of the energy
        (1000, False, 352, []),
        (1800, True, 352, []),
    ],
    ids=["low", "no-energy", "not-hurt", "healthy"],
)
def test_blows_at_low_health_are_answered_with_a_shield(
    game: Game, hp: int, falls: bool, mp: int, expected: list[FightKey]
) -> None:
    armoured(game, Skill.R, Skill.D)
    game.hp = hp
    game.watch(1.5)
    game.pressed.clear()
    game.defence._shield_ns = None  # pyright: ignore[reportPrivateUsage]
    game.hp, game.mp = hp - 35 if falls else hp, mp
    game.look()
    armour = (FightKey.SKILL_R, FightKey.SKILL_D)
    assert [key for _, key in game.pressed if key in armour] == expected


def test_one_shield_at_a_time(game: Game) -> None:
    armoured(game, Skill.R, Skill.D)
    for _ in range(round(2.5 / LOOK_S)):
        assert game.hp is not None
        game.hp = min(game.hp, 1100) - 5
        game.look()
    assert len([key for _, key in game.pressed if key is not FightKey.SPACE]) == 1


@pytest.mark.parametrize("reach", [450.0, 900.0], ids=["too-far", "no-way-out"])
def test_an_area_seen_early_waits_for_the_moment_of_r(game: Game, reach: float) -> None:
    armoured(game, Skill.R)
    far = Telegraph(CATALOGUE[0], FEET.x, FEET.y, 180, 0.8, 0.0)
    slow = replace(far.skill, name="a wide one", reach=reach, lasts_s=2.0)
    for age_s in (0.1, 0.4, 0.6):
        game.danger = replace(far, skill=slow, age_s=age_s)
        game.look()
        assert FightKey.SKILL_R not in [key for _, key in game.pressed]
    game.danger = replace(far, skill=slow, age_s=0.8)
    game.look()
    assert [key for _, key in game.pressed][-1] is FightKey.SKILL_R


def test_nothing_is_spent_on_a_blow_that_has_fallen(game: Game) -> None:
    armoured(game, Skill.R, Skill.D)
    game.danger = area("thrown circle", age_s=1.6)
    game.look()
    assert not {key for _, key in game.pressed} & {FightKey.SKILL_R, FightKey.SKILL_D}


def test_a_refused_shield_is_tried_again_soon_but_an_attack_goes_first(game: Game) -> None:
    armoured(game, Skill.R)
    shield = Press(FightKey.SKILL_R, "shield", "shield: test", "less harm")
    now = game.sight().reading.ts.monotonic_ns
    game.defence._shield_ns = now  # pyright: ignore[reportPrivateUsage]
    game.defence.key_refused(shield)
    game.hp = 900
    game.look()
    assert FightKey.SKILL_R not in [key for _, key in game.pressed]
    game.watch(0.5)
    game.hp = 850
    game.look()
    assert FightKey.SKILL_R in [key for _, key in game.pressed]


def test_the_skills_of_the_armour_are_off_by_default(game: Game) -> None:
    assert not DefenceParams().armour
    armoured(game, Skill.R, Skill.D, Skill.F, on=False)
    game.danger = area("thrown circle", age_s=1.3)
    game.hp = 500
    game.watch(1)
    assert {key for _, key in game.pressed} <= {FightKey.SPACE}
    assert not game.dodges


def test_a_shield_goes_out_whoever_the_target_is_but_only_while_it_is_ready(game: Game) -> None:
    armoured(game, Skill.R)
    press = Press(FightKey.SKILL_R, "shield", "shield: test", "less harm")
    before = game.sight()
    game.target = (514, 514)
    assert game.defence.still(press, before, game.sight()) is None
    game.skills = SkillBarLook({Skill.R: SkillLook(SkillState.COOLING, 44)})
    why = game.defence.still(press, before, game.sight())
    assert why is not None
    assert "not ready" in why


def test_a_run_that_only_fights_sees_no_node() -> None:
    gather, defence = fights_only()
    assert gather.empty_s == math.inf
    assert defence.hunt_px > 0
    found = FakeNodeDetector([RawDetection(0, 0.9, 900, 400, 1000, 500)])
    agent = DefendingAgent(found, gathers=False)
    assert agent.params.empty_s == math.inf
    assert agent.defence.params.hunt_px == defence.hunt_px


def hunting(game: Game) -> None:
    game.defence = Defence(fights_only()[1])


def test_it_goes_hunting_only_when_it_knows_a_weapon_skill(game: Game) -> None:
    """In the game it struck with basic attacks alone and was nearly beaten (Issue #269)."""
    hunting(game)
    game.no_players = True
    game.skills = SkillBarLook({Skill.R: SkillLook(SkillState.READY)})
    why = game.defence.may_start(game.sight())
    assert why is not None
    assert "weapon skill" in why
    game.skills = READY_BAR
    assert game.defence.may_start(game.sight()) is None


@pytest.mark.parametrize("recovers", [True, False])
def test_a_hunter_rests_after_a_fight_until_it_is_well_again(game: Game, recovers: bool) -> None:
    hunting(game)
    game.attacked((100, 480))
    game.look()
    assert game.defence.mode is DefenceMode.FIGHT
    game.quiet()
    game.hp = 500
    game.watch(20.0)
    assert game.defence.mode is DefenceMode.SETTLE
    if recovers:
        game.hp = 2000
        game.watch(1.0)
    else:
        game.watch(45.0)
    assert game.defence.mode is DefenceMode.GATHER


def test_a_picture_that_moves_while_a_hunter_rests_does_not_end_the_run(game: Game) -> None:
    """In the game something walked through the picture, 13 s after the fight (Issue #269)."""
    hunting(game)
    game.attacked((100, 480))
    game.look()
    game.quiet()
    game.hp = 500
    still = game.shift
    for _ in range(8):
        game.watch(3.0)
        game.shift = None
        assert not game.look().finish
        game.shift = still
    game.shift, game.hp = None, 2000
    assert not game.watch(5.0).finish  # the time to come to rest begins only now
    game.shift = still
    game.watch(1.0)
    assert game.defence.mode is DefenceMode.GATHER


def test_a_hunter_that_rests_strikes_back(game: Game) -> None:
    hunting(game)
    game.attacked((100, 480))
    game.look()
    game.quiet()
    game.hp = 500
    game.watch(10.0)
    game.attacked((300, 480))
    game.look()
    assert game.defence.mode is DefenceMode.FIGHT


def test_a_run_that_only_fights_does_not_begin_on_a_mount() -> None:
    world = FakeWorld((3.0, draw_hud(skills=Skills.MOUNTED)))
    DefendingAgent(FakeNodeDetector([]), gathers=False, perf_ns=lambda: 0).run(world)
    assert world.log == ["take_input", DefenceRule.ON_A_MOUNT]


def choose_a_marmot(game: Game) -> None:
    """Clicked, but a tree is in between: the target frame stays and no fight begins."""
    hunting(game)
    game.skills = READY_BAR
    strike_first(game)
    game.target = (20, 20)
    game.watch(8.5)


def test_a_chosen_creature_is_struck_with_space(game: Game) -> None:
    choose_a_marmot(game)
    assert not game.watch(2.5).finish
    assert [key for _, key in game.pressed] == [FightKey.SPACE]
    game.quiet()  # one blow was enough
    assert not game.watch(3.0).finish
    assert game.defence.mode is DefenceMode.GATHER


def test_a_chosen_creature_out_of_reach_is_let_go(game: Game) -> None:
    choose_a_marmot(game)
    game.watch(4.5)
    assert [key for _, key in game.pressed] == [FightKey.SPACE, FightKey.CANCEL]
    game.quiet()
    assert not game.watch(3.0).finish
    assert game.defence.mode is DefenceMode.GATHER


def test_a_target_that_stays_all_the_same_ends_the_run(game: Game) -> None:
    choose_a_marmot(game)
    assert game.watch(9.0).finish
    assert game.handed_back == DefenceRule.SELECTED_ONLY
    assert len(game.pressed) == 2


def test_keys_about_a_chosen_creature_are_looked_at_again(game: Game) -> None:
    choose_a_marmot(game)
    before = game.sight()
    space, esc = (Press(key, "", "", "") for key in (FightKey.SPACE, FightKey.CANCEL))
    assert game.defence.still(space, before, game.sight()) is None
    assert game.defence.still(esc, before, game.sight()) is None
    game.no_players = False
    assert game.defence.still(space, before, game.sight()) is not None
    game.no_players, game.target = True, None
    assert game.defence.still(space, before, game.sight()) is not None
    assert game.defence.still(esc, before, game.sight()) is not None  # it would open the menu
