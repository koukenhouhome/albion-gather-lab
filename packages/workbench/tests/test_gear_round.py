"""One round through the inventory (Issue #267), against a made-up game: no picture is read here.
The reading itself is tested in the agent package."""

from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

from agl_agent.gear.details import (
    CLOSE_POINT,
    UNEQUIP_RECT,
    ItemDetails,
    ItemText,
    SkillCell,
    SkillRow,
)
from agl_agent.gear.loadout import WORN
from agl_agent.gear.skills import SLOT_KEYS
from agl_agent.gear.slots import Inventory, Slot, SlotName
from agl_agent.ocr import TextRecognizer
from agl_agent.ocr.testing import FakeTextRecognizer
from agl_agent.state import CALIBRATED_SIZE, ClientRect
from agl_contracts import Action, ClientPoint, KeyTap, MouseClick, MouseWheel
from agl_io.capture import Frame
from agl_io.testing import GEOMETRY, gradient, make_frame
from agl_workbench import gear_round
from agl_workbench.gear_round import GearReport, Look, Sight, read_worn
from agl_workbench.service import RoundHands
from agl_workbench.testing import WorkbenchRig, ready_to_act

FREE = ("visible", "in_game", "operable")
COVERED = ("visible", "in_game", "occluded")
ATTACKED = ("visible", "in_game", "engaged", "fighting")
MIDDLES = {
    "main_hand": (1630, 279),
    "chest": (1720, 270),
    "head": (1720, 189),
    "shoes": (1720, 350),
}
ITEMS = {
    "main_hand": ("专家级火焰法杖", [("Q", "S.L"), ("W", "..S.L"), ("E", "S")]),
    "chest": ("大师级牧师长袍", [("R", "..S")]),
    "head": ("大师级牧师风帽", [("D", "S..")]),
    "shoes": ("大师级士兵长靴", [("F", ".S.")]),
}


def details(slot: str, at_top: bool) -> ItemDetails:
    name, rows = ITEMS[slot]
    return ItemDetails(
        rows=tuple(
            SkillRow(
                key,
                passive=False,
                cells=tuple(
                    SkillCell(ClientPoint(x=878 + 54 * i, y=499), mark == "S", mark == "L")
                    for i, mark in enumerate(marks)
                ),
                complete=True,
            )
            for key, marks in rows
        ),
        at_top=at_top,
        covered=False,
        text=ItemText(name, None, slot, 900, 1.0, 100),
    )


@dataclass
class Game:
    """Answers the inputs the way the real one did on 2027-01-01."""

    frame: Frame = field(
        default_factory=lambda: make_frame(
            1, 1, GEOMETRY, gradient(GEOMETRY.height, GEOMETRY.width)
        )
    )
    open: bool = False
    shown: str | None = None
    scrolled: bool = False
    """The place is kept from one item to the next."""
    fight_after: int | None = None
    refuse_after: int | None = None
    deaf: bool = False
    """Nothing happens, whatever is sent."""
    grows_for: int = 0
    """So many looks at the details after a click do not know the key of the first row."""
    looked: int = 0
    empty: frozenset[str] = frozenset()
    states: tuple[str, ...] = FREE
    sent: list[Action] = field(default_factory=list[Action])

    def look(self) -> Look:
        fighting = self.fight_after is not None and len(self.sent) >= self.fight_after
        here = COVERED if self.open or self.shown is not None else self.states
        return Look(f"r/{len(self.sent)}", ATTACKED if fighting else here, self.frame)

    def act(self, action: Action, look: Look, decision: str, reason: str) -> str | None:
        assert decision
        assert reason.startswith("read_gear")
        if self.refuse_after is not None and len(self.sent) >= self.refuse_after:
            return "no_lease: the lease was revoked"
        self.sent.append(action)
        if self.deaf:
            return None
        match action:
            case KeyTap():
                self.open = not self.open
            case MouseWheel():
                self.scrolled = False
            case MouseClick(at=at) if at == CLOSE_POINT:
                self.shown = None
            case MouseClick(at=at):
                self.shown = next(s for s, m in MIDDLES.items() if m == (at.x, at.y))
                self.looked = 0
            case _:
                raise AssertionError(action)
        return None

    def wait(self, seconds: float) -> None:
        assert seconds > 0

    def inventory(self, _: Frame) -> Inventory | None:
        if not self.open:
            return None
        return Inventory(
            {
                name: Slot(ClientRect(x - 36, y - 36, 72, 72), name.value not in self.empty)
                for name in SlotName
                for x, y in [MIDDLES.get(name.value, (1630, 198))]
            },
            None,
        )

    def details(self, _: Frame) -> ItemDetails | None:
        if self.shown is None:
            return None
        found = details(self.shown, not self.scrolled)
        self.looked += 1
        if self.looked > self.grows_for:
            return found
        return replace(
            found, rows=(replace(found.rows[0], key=None, passive=None), *found.rows[1:])
        )

    def read(self) -> GearReport:
        return read_worn(self, Sight(self.inventory, self.details))

    @property
    def clicks(self) -> list[tuple[int, int]]:
        return [(a.at.x, a.at.y) for a in self.sent if isinstance(a, MouseClick)]


def test_the_picture_is_of_the_size_the_panels_were_measured_on() -> None:
    assert (GEOMETRY.width, GEOMETRY.height) == CALIBRATED_SIZE


def test_a_whole_round_reads_what_is_worn_and_closes_what_it_opened() -> None:
    game = Game()
    report = game.read()
    assert report.skills == {s.key.value: s.id for s in WORN.skills if s.key is not None}
    assert report.names["r"] == "永恒精神"
    assert "SEARING_FLAME" not in report.unlocked
    assert (report.problems, report.stopped, report.panels_closed) == ((), None, True)
    assert (game.open, game.shown) == (False, None)
    assert game.clicks == [*(MIDDLES[slot] for slot in SLOT_KEYS), (CLOSE_POINT.x, CLOSE_POINT.y)]
    assert [type(a) for a in game.sent].count(KeyTap) == 2


def test_an_inventory_that_was_open_stays_open() -> None:
    game = Game(open=True)
    assert game.read().panels_closed
    assert game.open
    assert not any(isinstance(a, KeyTap) for a in game.sent)


def test_a_scrolled_panel_is_scrolled_back_once() -> None:
    game = Game(scrolled=True)
    assert len(game.read().skills) == 6
    wheels = [a for a in game.sent if isinstance(a, MouseWheel)]
    assert len(wheels) == 1
    assert wheels[0].clicks > 0


def test_a_panel_that_still_grows_is_read_again() -> None:
    """In the game the first round read E and F too early (2027-01-01, Issue #267)."""
    report = Game(grows_for=3).read()
    assert report.skills == Game().read().skills
    assert report.problems == ()


def test_a_key_that_stays_unknown_is_said() -> None:
    report = Game(grows_for=1000).read()
    assert report.skills == {}
    assert len(report.problems) == len(SLOT_KEYS)
    assert report.stopped is None
    assert report.panels_closed


def test_an_empty_slot_is_left_out_and_said() -> None:
    game = Game(empty=frozenset({"head"}))
    report = game.read()
    assert "d" not in report.skills
    assert len(report.skills) == 5
    assert report.problems == ("head: empty",)
    assert MIDDLES["head"] not in game.clicks


def test_a_slot_nobody_can_tell_is_not_clicked() -> None:
    game = Game()
    see = game.inventory

    def unsure(frame: Frame) -> Inventory | None:
        found = see(frame)
        if found is None:
            return None
        head = replace(found.equipment[SlotName.HEAD], occupied=None)
        return replace(found, equipment=found.equipment | {SlotName.HEAD: head})

    report = read_worn(game, Sight(unsure, game.details))
    assert report.problems == ("head: not known what is there",)
    assert MIDDLES["head"] not in game.clicks


@pytest.mark.parametrize(
    "states", [("visible", "login"), ("visible", "in_game", "gathering"), ("visible",), COVERED]
)
def test_it_begins_only_when_nothing_is_going_on(states: tuple[str, ...]) -> None:
    game = Game(states=states)
    report = game.read()
    assert report.stopped is not None
    assert game.sent == []
    assert not report.panels_closed


@pytest.mark.parametrize("after", range(6))
def test_an_attack_ends_it_at_once(after: int) -> None:
    game = Game(fight_after=after)
    report = game.read()
    assert report.stopped == "somebody attacks, or a target is selected"
    assert len(game.sent) == after
    assert not report.panels_closed


@pytest.mark.parametrize("after", range(6))
def test_a_refused_input_ends_it(after: int) -> None:
    game = Game(refuse_after=after)
    report = game.read()
    assert report.stopped is not None
    assert "no_lease" in report.stopped
    assert len(game.sent) == after


def test_an_inventory_that_does_not_open_ends_it() -> None:
    report = Game(deaf=True).read()
    assert report.stopped == "the inventory did not open"
    assert report.skills == {}


def test_details_that_do_not_show_are_a_problem_of_that_item_only() -> None:
    game = Game()

    def blind(frame: Frame) -> ItemDetails | None:
        return None if game.shown == "chest" else game.details(frame)

    report = read_worn(game, Sight(game.inventory, blind))
    assert "r" not in report.skills
    assert len(report.skills) == 5
    assert len(report.problems) == 1


def test_details_that_are_open_already_end_it() -> None:
    game = Game(open=True, shown="chest")
    report = game.read()
    assert report.stopped is not None
    assert "open already" in report.stopped
    assert game.sent == []


def test_the_button_that_takes_an_item_off_is_never_clicked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    button = ClientPoint(x=UNEQUIP_RECT.x + 5, y=UNEQUIP_RECT.y + 5)
    monkeypatch.setattr(gear_round, "CLOSE_POINT", button)
    game = Game()
    report = game.read()
    assert report.stopped == "a click there would take the item off"
    assert (button.x, button.y) not in game.clicks


def test_no_slot_lies_under_that_button() -> None:
    def inside(x: int, y: int) -> bool:
        r = UNEQUIP_RECT
        return r.x <= x < r.x + r.width and r.y <= y < r.y + r.height

    points: list[tuple[int, int]] = [*MIDDLES.values(), (CLOSE_POINT.x, CLOSE_POINT.y)]
    points.append((gear_round.SCROLL_AT.x, gear_round.SCROLL_AT.y))
    assert not any(inside(x, y) for x, y in points)


# --- in the workbench --------------------------------------------------------------------------


def test_the_workbench_sends_the_rounds_input_like_any_other(tmp_path: Path) -> None:
    rig = WorkbenchRig(tmp_path)
    try:
        ready_to_act(rig)
        hands = RoundHands(rig.workbench)
        key = KeyTap(scan_code=0x17)
        look = hands.look()
        assert look.frame is not None
        assert hands.act(key, look, "open the inventory", "test") is None
        sent = len(rig.input.batches)
        assert sent > 0
        rig.workbench.release_input()
        refused = hands.act(key, hands.look(), "close the inventory", "test")
        assert refused is not None
        assert "no_lease" in refused
        assert len(rig.input.batches) == sent
        decisions = [record.decision for record in rig.decisions.records]
        assert decisions == ["open the inventory", "close the inventory"]
    finally:
        rig.workbench.close()


def test_without_the_text_recogniser_nothing_is_sent(tmp_path: Path) -> None:
    def missing() -> TextRecognizer:
        raise RuntimeError("no model")

    for factory, why in ((None, "without the text recogniser"), (missing, "no model")):
        rig = WorkbenchRig(tmp_path, recognizer=factory)
        report = rig.workbench.read_gear()
        assert report.stopped is not None
        assert why in report.stopped
        assert report.panels_closed
        assert rig.input.batches == []


def test_the_recogniser_is_loaded_once(tmp_path: Path) -> None:
    loads: list[int] = []

    def load() -> TextRecognizer:
        loads.append(1)
        return FakeTextRecognizer(lambda image: "")

    rig = WorkbenchRig(tmp_path, recognizer=load)
    for _ in range(2):
        assert rig.workbench.read_gear().stopped == "there is no picture of the game"
    assert loads == [1]
