"""Reading what the character wears: one round through the inventory (Issue #267).

`read_worn` opens the inventory, clicks each of the four items that give skills, reads its details
panel, and closes what it opened. It changes nothing: a single click on worn equipment only shows
its details (docs/game/ui.md).

Every input goes out through `Hands`, in the workbench `Workbench.act`: the lease, the guard, the
emergency stop, the comparison of the picture around a click and the decision record are those of
every other input. Each step rests on a new look, and the first one that is refused ends the round.
Clicks go to the middle of a slot and to the panel's cross, never near the button that takes an item
off (`UNEQUIP_RECT`).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict

from agl_agent.gear.details import CLOSE_POINT, UNEQUIP_RECT, ItemDetails
from agl_agent.gear.reading import ItemReading, read_item, worn_loadout
from agl_agent.gear.skills import SLOT_KEYS
from agl_agent.gear.slots import Inventory, SlotName
from agl_agent.state import ENGAGED, OCCLUDED, OPERABLE
from agl_contracts import Action, ClientPoint, Key, KeyTap, MouseClick, MouseWheel
from agl_io.capture import Frame
from agl_workbench.keys import key_named

INVENTORY_KEY: Final[Key] = key_named("i")
SCROLL_AT: Final = ClientPoint(x=1130, y=640)
"""Inside the details panel, beside the skills: nothing there shows a description."""
SCROLL_UP: Final = 10
OPENS_S: Final = 2.0
"""The inventory took under half a second to open."""
DETAILS_S: Final = 2.5
"""The details came within 0.6 s, but go on growing for a moment; reading their text takes a while
the first time."""
LOOK_EVERY_S: Final = 0.15
OBSERVE_MS: Final = 300


@dataclass(frozen=True, slots=True)
class Look:
    """One look at the game."""

    snapshot_id: str
    states: tuple[str, ...]
    frame: Frame | None


class Hands(Protocol):
    """What the round needs from the workbench."""

    def look(self) -> Look: ...

    def act(self, action: Action, look: Look, decision: str, reason: str) -> str | None:
        """Send one input based on `look`; why it did not go out whole, or None."""
        ...

    def wait(self, seconds: float) -> None: ...


@dataclass(frozen=True, slots=True)
class Sight:
    """How the pictures are read."""

    inventory: Callable[[Frame], Inventory | None]
    details: Callable[[Frame], ItemDetails | None]


class GearReport(BaseModel):
    """What the round found."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    skills: dict[str, str]
    """The key and the id of the skill on it; a key that is missing was not read."""
    names: dict[str, str]
    """The same with the skills' Chinese names, for people."""
    unlocked: tuple[str, ...]
    """The ids of the skills that can be chosen."""
    problems: tuple[str, ...]
    """Why an item was not read."""
    stopped: str | None
    """Why the round ended early; None when it went through."""
    panels_closed: bool
    """False: the inventory, or a details panel, may still be open."""


class _StopError(Exception):
    """The round cannot go on."""


def not_read(why: str) -> GearReport:
    """The report of a round that could not begin; nothing was sent."""
    return GearReport(
        skills={}, names={}, unlocked=(), problems=(), stopped=why, panels_closed=True
    )


def read_worn(hands: Hands, sight: Sight) -> GearReport:
    """Needs the input lease. Only out of a fight and with no other panel open."""
    return _Round(hands, sight).run()


class _Round:
    def __init__(self, hands: Hands, sight: Sight) -> None:
        self._hands = hands
        self._sight = sight
        self._readings: list[ItemReading] = []
        self._problems: list[str] = []
        self._opened = False
        """The inventory was opened by the round, so the round closes it."""

    def run(self) -> GearReport:
        stopped: str | None = None
        closed = False
        try:
            self._open()
            for name in SLOT_KEYS:
                self._read(SlotName(name))
            self._close()
            closed = True
        except _StopError as stop:
            stopped = str(stop)
        worn = worn_loadout(self._readings)
        skills = worn.loadout.skills
        return GearReport(
            skills={skill.key.value: skill.id for skill in skills if skill.key is not None},
            names={
                skill.key.value: skill.name_zh or skill.id
                for skill in skills
                if skill.key is not None
            },
            unlocked=tuple(sorted(worn.unlocked)),
            problems=(*self._problems, *worn.problems),
            stopped=stopped,
            panels_closed=closed,
        )

    # --- the steps -----------------------------------------------------------------------------

    def _open(self) -> None:
        look, frame = self._look()
        if self._sight.details(frame) is not None:
            raise _StopError("a details panel is open already; close it first")
        if self._sight.inventory(frame) is not None:
            return
        if look.states[-1:] != (OPERABLE,):
            raise _StopError(
                f"not free to open the inventory: {' > '.join(look.states) or 'unknown'}"
            )
        self._opened = True
        self._act(KeyTap(**INVENTORY_KEY.model_dump()), look, "open the inventory")
        self._until(self._sight.inventory, OPENS_S, "the inventory did not open")

    def _read(self, slot: SlotName) -> None:
        look, frame = self._look()
        inventory = self._sight.inventory(frame)
        if inventory is None:
            raise _StopError("the inventory is not open any more")
        item = inventory.equipment[slot]
        if not item.occupied:
            known = item.occupied is False
            self._problems.append(f"{slot}: {'empty' if known else 'not known what is there'}")
            return
        rect = item.rect
        middle = ClientPoint(x=rect.x + rect.width // 2, y=rect.y + rect.height // 2)
        self._click(middle, look, f"show the details of {slot}")
        details = self._until(lambda f: self._of(slot, f), DETAILS_S)
        if details is not None and details.at_top is not True:
            look, _ = self._look()
            wheel = MouseWheel(at=SCROLL_AT, clicks=SCROLL_UP)
            self._act(wheel, look, "scroll the details to the top")
            details = self._until(lambda f: self._top_of(slot, f), DETAILS_S)
        if details is None:
            self._problems.append(f"{slot}: its details did not show, or could not be read")
            return
        self._readings.append(self._read_whole(slot, read_item(details)))

    def _read_whole(self, slot: SlotName, reading: ItemReading) -> ItemReading:
        """`reading`, or a later one without a problem. The panel grows to its size while it opens,
        and the letters of the keys are only known at that size."""

        def whole(frame: Frame) -> ItemReading | None:
            nonlocal reading
            details = self._top_of(slot, frame)
            if details is not None:
                reading = read_item(details)
            return None if reading.problem else reading

        if reading.problem:
            self._until(whole, DETAILS_S)
        return reading

    def _close(self) -> None:
        look, frame = self._look()
        if self._sight.details(frame) is not None:
            self._click(CLOSE_POINT, look, "close the details")
            self._until(lambda f: self._sight.details(f) is None or None, OPENS_S, _STAYED)
        if self._opened:
            look, _ = self._look()
            self._act(KeyTap(**INVENTORY_KEY.model_dump()), look, "close the inventory")
            self._until(lambda f: self._sight.inventory(f) is None or None, OPENS_S, _STAYED)

    # --- seeing and acting ---------------------------------------------------------------------

    def _of(self, slot: SlotName, frame: Frame) -> ItemDetails | None:
        """The details, once they are those of `slot` and no longer of the item before."""
        details = self._sight.details(frame)
        text = None if details is None else details.text
        return details if text is not None and text.slot == slot else None

    def _top_of(self, slot: SlotName, frame: Frame) -> ItemDetails | None:
        details = self._of(slot, frame)
        return details if details is not None and details.at_top else None

    def _look(self, *, moving: bool = False) -> tuple[Look, Frame]:
        """`moving`: a panel is opening or closing, so the picture may be one nobody knows."""
        look = self._hands.look()
        if look.frame is None:
            raise _StopError("there is no picture of the game")
        if ENGAGED in look.states:
            raise _StopError("somebody attacks, or a target is selected")
        if not moving and look.states[-1:] not in ((OPERABLE,), (OCCLUDED,)):
            raise _StopError(f"the picture is {' > '.join(look.states) or 'unknown'}")
        return look, look.frame

    def _until[T](
        self, see: Callable[[Frame], T | None], seconds: float, failed: str | None = None
    ) -> T | None:
        """What `see` finds first within this long. Without `failed` nothing may be found."""
        for _ in range(max(1, round(seconds / LOOK_EVERY_S))):
            _, frame = self._look(moving=True)
            found = see(frame)
            if found is not None:
                return found
            self._hands.wait(LOOK_EVERY_S)
        if failed is not None:
            raise _StopError(failed)
        return None

    def _click(self, at: ClientPoint, look: Look, decision: str) -> None:
        rect = UNEQUIP_RECT
        if rect.x <= at.x < rect.x + rect.width and rect.y <= at.y < rect.y + rect.height:
            raise _StopError("a click there would take the item off")
        self._act(MouseClick(at=at), look, decision)

    def _act(self, action: Action, look: Look, decision: str) -> None:
        reason = "read_gear: reading which skills are on the keys; nothing is changed"
        refused = self._hands.act(action, look, decision, reason)
        if refused is not None:
            raise _StopError(f"{decision}: {refused}")


_STAYED: Final = "a panel did not close"
