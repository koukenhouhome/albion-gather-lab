"""When the avatar baseline is taken, compared and changed (Issue #134, criterion 3)."""

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from agl_agent.state.combat import AvatarKeeper, BaselineChange, HudSight, KeptBaseline
from agl_agent.state.combat.avatar import SEEN_EVERY_S, STILL_S
from agl_agent.state.combat.gauge import Bar
from agl_agent.state.combat.sight import PORTRAIT_RECT, redness
from agl_contracts import (
    FrameRef,
    Gauge,
    GaugeProblem,
    HudReading,
    Situation,
    TargetReading,
    Timestamp,
)
from agl_io.capture import Pixels

START = datetime(2026, 12, 25, 1, 0, tzinfo=UTC)
UNREAD = Bar(None, (0.0, 1.0))


def portrait(blue: int, green: int, red: int) -> Pixels:
    image = np.zeros((PORTRAIT_RECT.height, PORTRAIT_RECT.width, 3), dtype=np.uint8)
    image[...] = (blue, green, red)
    return image


OLD_MAN = portrait(90, 100, 120)
FOX = portrait(40, 90, 200)
HIT = portrait(10, 20, 180)


@dataclass
class Watch:
    """Looks 0.25 s apart at a portrait; `changes` is what the keeper wants saved."""

    keeper: AvatarKeeper = field(default_factory=lambda: AvatarKeeper("run"))
    now: float = 100.0
    frame: int = 0
    changes: list[BaselineChange] = field(default_factory=list[BaselineChange])

    def look(
        self,
        picture: Pixels,
        *,
        hp: int | None = 2307,
        glow: float = 0.0,
        situation: Situation | None = Situation.NO_TARGET,
        target: bool = False,
    ) -> BaselineChange | None:
        self.now += 0.25
        self.frame += 1
        ns = round(self.now * 1e9)
        gauge = (
            Gauge(confidence=0.0, problem=GaugeProblem.NOT_READ)
            if hp is None
            else Gauge(current=hp, maximum=2307, confidence=0.9)
        )
        shown = situation is not None
        reading = HudReading(
            ts=Timestamp(monotonic_ns=ns, session_ns=ns),
            frame=FrameRef(frame_id=self.frame),
            detector="combat_hud",
            version="1",
            situation=situation,
            glow=glow,
            hp=gauge if shown else None,
            mp=gauge if shown else None,
        )
        seen = HudSight(glow, redness(picture), UNREAD, UNREAD, None, picture) if shown else None
        change = self.keeper.look(seen, reading, START + timedelta(seconds=self.now))
        if change is not None:
            self.changes.append(change)
        return change

    def quiet(self, picture: Pixels, seconds: float = STILL_S + 0.5) -> None:
        for _ in range(round(seconds / 0.25)):
            self.look(picture)

    @property
    def taken(self) -> list[KeptBaseline]:
        return [change.baseline for change in self.changes if change.new]


def test_the_first_baseline_is_taken_after_three_quiet_seconds() -> None:
    watch = Watch()
    watch.quiet(OLD_MAN, STILL_S)
    assert watch.keeper.current is None
    assert watch.keeper.redness is None
    watch.look(OLD_MAN)
    (taken,) = watch.taken
    assert taken.record.baseline_id == f"run-f{watch.frame}"
    assert taken.record.redness == watch.keeper.redness == redness(OLD_MAN)
    assert (taken.portrait == OLD_MAN).all()
    assert taken.record.taken_at == START + timedelta(seconds=watch.now)


@pytest.mark.parametrize(
    "disturbance",
    [
        {"glow": 0.5, "situation": Situation.FIGHTING},
        {"glow": 0.5},
        {"situation": None},
        {"hp": None},
        {"hp": 2278},
    ],
    ids=["in-a-fight", "first-look-at-the-glow", "hud-away", "health-unread", "health-falling"],
)
def test_nothing_is_taken_while_something_is_going_on(disturbance: dict[str, object]) -> None:
    """Every two seconds something happens: the three quiet seconds never come together."""
    watch = Watch()
    hp = 2307
    for _ in range(10):
        for _ in range(8):
            watch.look(OLD_MAN, hp=hp)
        given = dict(disturbance)
        if given.get("hp") == 2278:  # falling again each time
            hp -= 29
            given["hp"] = hp
        watch.look(OLD_MAN, **given)  # pyright: ignore[reportArgumentType]
    assert not watch.changes


def test_nothing_is_taken_with_a_target_selected() -> None:
    watch = Watch()
    for _ in range(30):
        look = watch.keeper.look(
            HudSight(0.0, 0.0, UNREAD, UNREAD, None, OLD_MAN), _selected(watch), START
        )
        assert look is None
    assert watch.keeper.current is None


def _selected(watch: Watch) -> HudReading:
    watch.now += 0.25
    ns = round(watch.now * 1e9)
    known = Gauge(current=2307, maximum=2307, confidence=0.9)
    return HudReading(
        ts=Timestamp(monotonic_ns=ns, session_ns=ns),
        frame=FrameRef(frame_id=1),
        detector="combat_hud",
        version="1",
        situation=Situation.SELECTED,
        hp=known,
        mp=known,
        target=TargetReading(hp=known, mp=known, level=None, level_confidence=0.0),
    )


def test_nothing_is_taken_while_the_portrait_is_red_from_a_hit() -> None:
    watch = Watch()
    for _ in range(10):
        watch.quiet(OLD_MAN, 2.0)
        watch.look(HIT)
        watch.look(HIT)
    assert not watch.changes


def test_a_changed_avatar_gives_a_new_baseline_and_keeps_the_old_one() -> None:
    watch = Watch()
    watch.quiet(OLD_MAN)
    watch.quiet(FOX, STILL_S)
    assert len(watch.taken) == 1  # not yet: it has to look different for three seconds
    watch.look(FOX)
    watch.look(FOX)
    old, new = watch.taken
    assert watch.keeper.current is not None
    assert watch.keeper.current.record.baseline_id == new.record.baseline_id
    assert watch.keeper.redness == redness(FOX)
    assert [kept.record.baseline_id for kept in watch.keeper.kept] == [
        old.record.baseline_id,
        new.record.baseline_id,
    ]
    assert (watch.keeper.kept[0].portrait == OLD_MAN).all()


def test_changing_back_uses_the_old_baseline_again() -> None:
    watch = Watch()
    for picture in (OLD_MAN, FOX, OLD_MAN):
        watch.quiet(picture)
    assert len(watch.taken) == 2
    assert watch.keeper.redness == redness(OLD_MAN)
    back = watch.changes[-1]
    assert not back.new
    assert back.baseline.record.baseline_id == watch.taken[0].record.baseline_id


def test_an_avatar_seen_in_a_fight_is_never_compared() -> None:
    watch = Watch()
    watch.quiet(OLD_MAN)
    for _ in range(40):
        watch.look(HIT, glow=0.5, situation=Situation.FIGHTING)
    assert len(watch.changes) == 1
    assert watch.keeper.redness == redness(OLD_MAN)


def test_the_same_avatar_only_moves_last_seen_and_not_too_often() -> None:
    watch = Watch()
    watch.quiet(OLD_MAN)
    watch.quiet(OLD_MAN, SEEN_EVERY_S * 2)
    assert len(watch.taken) == 1
    seen = [change for change in watch.changes if not change.new]
    assert len(seen) == 2
    assert seen[-1].baseline.record.last_seen_at > seen[-1].baseline.record.taken_at
    assert seen[-1].baseline.record.taken_at == watch.taken[0].record.taken_at


def test_a_run_that_starts_in_a_fight_uses_the_baseline_seen_last() -> None:
    first = Watch()
    first.quiet(OLD_MAN)
    first.quiet(FOX)
    fox, old = reversed(first.keeper.kept)
    newer = replace(
        old, record=old.record.model_copy(update={"last_seen_at": START + timedelta(days=1)})
    )
    run = Watch(AvatarKeeper("next", [fox, newer]))
    assert run.keeper.redness == redness(OLD_MAN)
    run.look(HIT, glow=0.5, situation=Situation.FIGHTING)
    assert run.keeper.redness == redness(OLD_MAN)
    run.quiet(FOX)  # and finds the right one when all is quiet, without taking it again
    assert run.keeper.redness == redness(FOX)
    assert not run.taken
