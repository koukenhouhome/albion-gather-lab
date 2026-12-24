"""Several looks in a row: is it a fight, and when was the player hit (Issue #134).

The rules, in the order of trust:

- **The health falling is the hit.** The numbers fell and the maximum did not change. That is
  enough, whatever the portrait does. Two hits between two looks are one event with the sum.
- **The portrait turning red only confirms it.** It turns red up to a look or two after the number
  falls, so an event goes out at once and again, with the same id and more confidence, when the
  red follows within `flash_window_s`.
- **Red without a number is still an event**, with little confidence and no damage: at once when
  the health cannot be read, else after `flash_window_s` without a loss. A portrait that is still
  red then is no hit but another avatar, and gives none.
- **A fight is the glow** round the portrait, seen `fight_looks` times in a row, with a target frame
  or without one. The first look without the glow ends it here; how long to wait before believing
  that the fight is over is up to whoever acts on it (#140), who has `glow_at` for it.

It only sees what it is given and keeps no picture, so recordings replay through it unchanged.
"""

from dataclasses import dataclass
from typing import Final

from agl_agent.state.combat.gauge import GaugeMemory
from agl_agent.state.combat.sight import HudSight
from agl_contracts import (
    FrameRef,
    Gauge,
    HitEvent,
    HudReading,
    Situation,
    TargetReading,
    Timestamp,
)

DETECTOR: Final = "combat_hud"
VERSION: Final = "1"


@dataclass(frozen=True, slots=True)
class TrackerParams:
    fight_looks: int = 2
    """Looks in a row with the glow before it is a fight: about 0.1 s at 20 a second."""
    flash_redness: float = 30.0
    """How much redder than the avatar's baseline a hit makes the portrait. In `s24-22` and `s20-04`
    a hit adds 50 to 125 and the glow at most 4."""
    flash_window_s: float = 0.5
    """How far apart a loss of health and the red may be and still belong together."""
    settle_s: float = 0.5
    """How long after the HUD came up its portrait is not asked about hits: after a loading screen
    the bars come first and the scene shows where the portrait will be."""
    old_look_s: float = 1.0
    """A loss over a longer gap than this (a map was open, the numbers were unreadable) is less
    certain to be one hit just now."""


UNSEEN_FLASH: Final = 0.7
"""What a loss without the red portrait multiplies the confidence by."""
UNKNOWN_FLASH: Final = 0.85
"""The same without an avatar baseline: nobody can say whether it turned red."""
OLD_LOOK: Final = 0.7
RED_UNREADABLE: Final = 0.3
"""The confidence of a red portrait while the health cannot be read."""
RED_ALONE: Final = 0.2
"""The confidence of a red portrait while the health reads as not falling."""


@dataclass(frozen=True, slots=True)
class CombatLook:
    """What one look adds."""

    reading: HudReading
    hits: tuple[HitEvent, ...] = ()
    """New events, and earlier ones sent again with a higher `revision`."""


@dataclass(frozen=True, slots=True)
class _Health:
    current: int
    maximum: int
    confidence: float
    frame: FrameRef
    ts: Timestamp


@dataclass(frozen=True, slots=True)
class _Red:
    """The portrait turned red and no loss of health explains it yet."""

    ts: Timestamp
    frame: FrameRef
    target: TargetReading | None


class CombatTracker:
    """Turns looks at the HUD into readings and hit events. One per run of the workbench."""

    def __init__(self, run_id: str, params: TrackerParams | None = None) -> None:
        self._run_id = run_id
        self.params = params or TrackerParams()
        self._hp = GaugeMemory()
        self._mp = GaugeMemory()
        self._target_hp = GaugeMemory()
        self._target_mp = GaugeMemory()
        self._glow_looks = 0
        self._glow_at: Timestamp | None = None
        self._health: _Health | None = None
        """The last health that could be read."""
        self._up_since_ns: int | None = None
        self._was_red = False
        self._red: _Red | None = None
        self._last_red_ns: int | None = None
        self._open: HitEvent | None = None
        """The last event while a later look may still add to it: one with a number for
        `flash_window_s`, one without until the health can be read again."""
        self._hits = 0

    def look(
        self,
        sight: HudSight | None,
        ts: Timestamp,
        frame: FrameRef,
        *,
        baseline_redness: float | None = None,
        read_ms: float = 0.0,
    ) -> CombatLook:
        """Take in one frame. `sight` is None while the HUD is not up; `baseline_redness` is the
        current avatar's at rest, None without a baseline."""
        if sight is None:
            self._glow_looks = 0
            self._up_since_ns = None
            self._was_red = False
            self._red = None  # whatever comes back later cannot be told from another avatar
            self._forget_target()
            return CombatLook(
                HudReading(
                    ts=ts,
                    frame=frame,
                    detector=DETECTOR,
                    version=VERSION,
                    situation=None,
                    glow_at=self._glow_at,
                    read_ms=read_ms,
                )
            )
        if sight.glows:
            self._glow_looks += 1
            self._glow_at = ts
        else:
            self._glow_looks = 0
        hp = self._hp.look(sight.hp)
        mp = self._mp.look(sight.mp)
        target = self._look_at_target(sight)
        if self._up_since_ns is None:
            self._up_since_ns = ts.monotonic_ns
        settled = ts.monotonic_ns - self._up_since_ns >= self.params.settle_s * 1e9
        flash = (
            None
            if baseline_redness is None or not settled
            else sight.redness - baseline_redness >= self.params.flash_redness
        )
        hits = self._look_for_hits(hp, flash, target, ts, frame)
        if self._glow_looks >= self.params.fight_looks:
            situation = Situation.FIGHTING
        else:
            situation = Situation.NO_TARGET if target is None else Situation.SELECTED
        reading = HudReading(
            ts=ts,
            frame=frame,
            detector=DETECTOR,
            version=VERSION,
            situation=situation,
            glow=round(sight.glow, 3),
            glow_at=self._glow_at,
            redness=sight.redness,
            flash=flash,
            hp=hp,
            mp=mp,
            target=target,
            read_ms=read_ms,
        )
        return CombatLook(reading, hits)

    # --- the target ----------------------------------------------------------------------------

    def _look_at_target(self, sight: HudSight) -> TargetReading | None:
        target = sight.target
        if target is None:
            self._forget_target()
            return None
        return TargetReading(
            hp=self._target_hp.look(target.hp),
            mp=self._target_mp.look(target.mp),
            level=target.level,
            level_confidence=target.level_likeness,
        )

    def _forget_target(self) -> None:
        self._target_hp.forget()
        self._target_mp.forget()

    # --- hits ----------------------------------------------------------------------------------

    def _look_for_hits(
        self,
        hp: Gauge,
        flash: bool | None,
        target: TargetReading | None,
        ts: Timestamp,
        frame: FrameRef,
    ) -> tuple[HitEvent, ...]:
        turned_red = bool(flash) and not self._was_red
        self._was_red = bool(flash)
        if flash:
            self._last_red_ns = ts.monotonic_ns
        opened = self._open
        numbered = opened is not None and opened.damage is not None
        if opened is not None and numbered and not self._within_window(opened.ts, ts):
            opened = self._open = None
        before = self._health
        lost = 0
        if hp.current is not None and hp.maximum is not None:
            if before is not None and before.maximum == hp.maximum:
                lost = before.current - hp.current
            self._health = _Health(hp.current, hp.maximum, hp.confidence, frame, ts)
            if lost > 0 and before is not None:
                return (self._loss(before, self._health, flash, target),)
            if opened is not None and opened.damage is None:
                opened = self._open = None  # readable again, and nothing was lost
        if turned_red:
            if opened is not None and opened.damage is not None and not opened.flash:
                return (self._confirm(opened),)
            if not hp.known:
                return (self._red_only(_Red(ts, frame, target), RED_UNREADABLE),)
            self._red = _Red(ts, frame, target)
        red = self._red
        if red is not None and not self._within_window(red.ts, ts):
            self._red = None
            if not flash:  # a hit fades within the window; another avatar stays as red as it is
                return (self._red_only(red, RED_ALONE),)
        return ()

    def _loss(
        self,
        before: _Health,
        after: _Health,
        flash: bool | None,
        target: TargetReading | None,
    ) -> HitEvent:
        self._red = None  # explained
        if flash is False and self._last_red_ns is not None:
            red_ago_ns = after.ts.monotonic_ns - self._last_red_ns
            flash = red_ago_ns <= self.params.flash_window_s * 1e9
        confidence = min(before.confidence, after.confidence)
        if after.ts.monotonic_ns - before.ts.monotonic_ns > self.params.old_look_s * 1e9:
            confidence *= OLD_LOOK
        if not flash:
            confidence *= UNKNOWN_FLASH if flash is None else UNSEEN_FLASH
        event = HitEvent(
            hit_id=self._next_id(),
            ts=after.ts,
            frame=after.frame,
            before_frame=before.frame,
            hp_before=before.current,
            hp_after=after.current,
            maximum=after.maximum,
            damage=before.current - after.current,
            flash=flash,
            target_shown=target is not None,
            target_hp=None if target is None else target.hp,
            confidence=round(confidence, 3),
        )
        opened = self._open
        if opened is not None and opened.damage is None:
            # The red came first, while the number could not be read: this is what it stood for.
            event = event.model_copy(
                update={
                    "hit_id": opened.hit_id,
                    "revision": opened.revision + 1,
                    "ts": opened.ts,
                    "frame": opened.frame,
                }
            )
            self._hits -= 1  # the id taken above was not used
        self._open = event
        return event

    def _confirm(self, event: HitEvent) -> HitEvent:
        """The portrait turned red just after the loss."""
        confirmed = event.model_copy(
            update={
                "revision": event.revision + 1,
                "flash": True,
                "confidence": round(min(1.0, event.confidence / UNSEEN_FLASH), 3),
            }
        )
        self._open = confirmed
        return confirmed

    def _red_only(self, red: _Red, confidence: float) -> HitEvent:
        before = self._health
        event = HitEvent(
            hit_id=self._next_id(),
            ts=red.ts,
            frame=red.frame,
            before_frame=None if before is None else before.frame,
            hp_before=None if before is None else before.current,
            hp_after=None,
            maximum=None if before is None else before.maximum,
            damage=None,
            flash=True,
            target_shown=red.target is not None,
            target_hp=None if red.target is None else red.target.hp,
            confidence=confidence,
        )
        if confidence == RED_UNREADABLE:
            self._open = event
        return event

    def _within_window(self, earlier: Timestamp, now: Timestamp) -> bool:
        return now.monotonic_ns - earlier.monotonic_ns <= self.params.flash_window_s * 1e9

    def _next_id(self) -> str:
        self._hits += 1
        return f"{self._run_id}/hit-{self._hits}"
