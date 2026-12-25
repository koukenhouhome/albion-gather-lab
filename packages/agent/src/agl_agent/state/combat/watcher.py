"""One look after another at the player's and the target's frames, and what they add up to.

The workbench runs one `CombatWatcher` on its newest frame about 20 times a second; tests and
trials run one over a recording. It opens no file, starts no thread and sends no input.
"""

import datetime
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from agl_agent.state.combat.avatar import AvatarKeeper, BaselineChange, KeptBaseline
from agl_agent.state.combat.sight import look_at_hud
from agl_agent.state.combat.tracker import CombatTracker, TrackerParams
from agl_contracts import HitEvent, HudReading, Timestamp
from agl_io.capture import Frame


@dataclass(frozen=True, slots=True)
class Watched:
    """What one frame gave."""

    reading: HudReading
    hits: tuple[HitEvent, ...]
    """New hits, and earlier ones sent again with a higher `revision`."""
    baseline: BaselineChange | None
    """An avatar baseline to save."""


class CombatWatcher:
    """Feed it frames in order; not thread-safe."""

    def __init__(
        self,
        run_id: str,
        kept: Iterable[KeptBaseline] = (),
        params: TrackerParams | None = None,
        *,
        perf_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        """`run_id` goes into the ids of hits and baselines; `kept` are the baselines saved in
        earlier runs."""
        self._tracker = CombatTracker(run_id, params)
        self._keeper = AvatarKeeper(run_id, kept)
        self._perf_ns = perf_ns

    @property
    def avatar(self) -> KeptBaseline | None:
        """The current avatar's baseline."""
        return self._keeper.current

    def look(
        self, frame: Frame, wall: datetime.datetime, captured: Timestamp | None = None
    ) -> Watched:
        """`wall` is the time of day with its UTC offset; `captured` replaces the frame's own time,
        for saved frames that do not carry theirs."""
        started = self._perf_ns()
        sight = look_at_hud(frame)
        read_ms = (self._perf_ns() - started) / 1e6
        look = self._tracker.look(
            sight,
            captured or frame.meta.ts,
            frame.meta.ref,
            baseline_redness=self._keeper.redness,
            read_ms=round(read_ms, 3),
        )
        change = self._keeper.look(sight, look.reading, wall)
        return Watched(look.reading, look.hits, change)
