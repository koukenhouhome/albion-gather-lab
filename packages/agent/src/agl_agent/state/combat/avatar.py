"""The avatar baseline: how the player's portrait looks outside a fight (Issue #134, decision 2).

A hit turns the portrait red, and how red a portrait is at rest depends on the avatar. So the
keeper takes a picture of it by itself when nothing is going on: no glow, no target, no red, the
health readable and not falling, and the portrait unchanged for `STILL_S`. It never takes or
compares one in a fight. When the portrait has looked different from the baseline that long, the
player has changed the avatar: a baseline kept from earlier that matches is used again, else a new
one is taken. No baseline is ever thrown away or overwritten.

Telling a hit does not depend on it (`agl_agent.state.combat.tracker`): without a baseline the
red portrait just cannot confirm anything.

The keeper is plain logic. Where the baselines are kept is the caller's business: it passes the
ones it has when it starts, and saves what `look` returns (files; the
archive of #127 keeps a copy in the database).
"""

import datetime
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Final

import numpy as np

from agl_agent.state.combat.sight import PORTRAIT_DISC, HudSight, redness
from agl_contracts import AvatarBaseline, HudReading, Situation, Timestamp
from agl_io.capture import Pixels

STILL_S: Final = 3.0
"""How long everything has to stay quiet, and the portrait the same, before it is believed."""
SAME_PORTRAIT: Final = 2.0
"""Two portraits closer than this are the same: the mean difference per channel, 0 to 255. At rest
one avatar reads the same to the last bit in the 485 undimmed frames of `state_obs_tune_v5` and in
`recordings/i106/s24-22`; the faintest moment of the glow is 4 away from it, a hit 70 and more."""
SEEN_EVERY_S: Final = 60.0
"""How often "last seen" is worth saving again."""


@dataclass(frozen=True, slots=True)
class KeptBaseline:
    """A baseline with its picture (BGR, `PORTRAIT_RECT`)."""

    record: AvatarBaseline
    portrait: Pixels


@dataclass(frozen=True, slots=True)
class BaselineChange:
    """Something to save."""

    baseline: KeptBaseline
    new: bool
    """A picture to add; otherwise only the record's `last_seen_at` moved on."""


def difference(one: Pixels, other: Pixels) -> float:
    """The mean absolute difference of two portraits inside the disc, per channel."""
    a = one[PORTRAIT_DISC].astype(np.int16)
    b = other[PORTRAIT_DISC].astype(np.int16)
    return float(np.abs(a - b).mean())


def same_portrait(one: Pixels, other: Pixels) -> bool:
    """Whether two cuts of `PORTRAIT_RECT` show the same avatar, neither of them glowing or red."""
    return difference(one, other) <= SAME_PORTRAIT


@dataclass(slots=True)
class _Still:
    """A quiet stretch: since when, with which portrait and health."""

    since_ns: int
    portrait: Pixels
    hp: int


class AvatarKeeper:
    """Knows the current avatar's baseline and says when one is to be saved."""

    def __init__(self, run_id: str, kept: Iterable[KeptBaseline] = ()) -> None:
        """`kept`: every baseline saved so far, in any order. The one seen last is used until the
        portrait can be looked at, so a run that starts in a fight has one."""
        self._run_id = run_id
        self._kept = sorted(kept, key=lambda b: b.record.last_seen_at)
        self._current = self._kept[-1] if self._kept else None
        self._still: _Still | None = None
        self._saved_seen_ns: int | None = None

    @property
    def current(self) -> KeptBaseline | None:
        return self._current

    @property
    def redness(self) -> float | None:
        """What the tracker compares a hit with; None before the first baseline."""
        return None if self._current is None else self._current.record.redness

    @property
    def kept(self) -> tuple[KeptBaseline, ...]:
        """Every baseline, the oldest first; none is ever dropped."""
        return tuple(self._kept)

    def look(
        self,
        sight: HudSight | None,
        reading: HudReading,
        wall: datetime.datetime,
    ) -> BaselineChange | None:
        """Take in the look `reading` was made from; `wall` is the time of day with its offset."""
        ts = reading.ts
        hp = None if reading.hp is None else reading.hp.current
        if sight is None or hp is None or not self._quiet(sight, reading):
            self._still = None
            return None
        still = self._still
        if still is None or hp < still.hp or not same_portrait(sight.portrait, still.portrait):
            self._still = _Still(ts.monotonic_ns, sight.portrait, hp)
            return None
        still.hp = hp  # it may only rise
        if ts.monotonic_ns - still.since_ns < STILL_S * 1e9:
            return None
        for kept in ([] if self._current is None else [self._current]) + self._kept[::-1]:
            if same_portrait(sight.portrait, kept.portrait):
                return self._seen(kept, ts, wall)
        return self._take(sight.portrait, reading, wall)

    @staticmethod
    def _quiet(sight: HudSight, reading: HudReading) -> bool:
        """No glow and no target. Red against the baseline is not asked about, because with a redder
        avatar it would never go away; a hit fades, which changes the portrait and starts the
        stretch over."""
        return reading.situation is Situation.NO_TARGET and not sight.glows

    def _seen(
        self, kept: KeptBaseline, ts: Timestamp, wall: datetime.datetime
    ) -> BaselineChange | None:
        changed = self._current is None or kept.record.baseline_id != self._current_id
        due = (
            self._saved_seen_ns is None
            or ts.monotonic_ns - self._saved_seen_ns >= SEEN_EVERY_S * 1e9
        )
        if not changed and not due:
            return None
        record = kept.record.model_copy(update={"last_seen_at": wall})
        updated = replace(kept, record=record)
        self._kept = [
            updated if other.record.baseline_id == record.baseline_id else other
            for other in self._kept
        ]
        self._current = updated
        self._saved_seen_ns = ts.monotonic_ns
        return BaselineChange(updated, new=False)

    def _take(
        self, portrait: Pixels, reading: HudReading, wall: datetime.datetime
    ) -> BaselineChange:
        record = AvatarBaseline(
            baseline_id=f"{self._run_id}-f{reading.frame.frame_id}",
            run_id=self._run_id,
            ts=reading.ts,
            frame=reading.frame,
            taken_at=wall,
            last_seen_at=wall,
            redness=redness(portrait),
        )
        taken = KeptBaseline(record, portrait)
        self._kept.append(taken)
        self._current = taken
        self._saved_seen_ns = reading.ts.monotonic_ns
        return BaselineChange(taken, new=True)

    @property
    def _current_id(self) -> str | None:
        return None if self._current is None else self._current.record.baseline_id
