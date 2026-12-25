"""The fast look at the health bars: the newest frame about 20 times a second (Issue #134).

A thread of its own runs `agl_agent.state.combat` on the newest frame every `LOOK_PERIOD_S` and
keeps the last reading and the last `HITS_KEPT` hits in memory. Only the top left corner is read, a
few milliseconds a look, so the state tree, the guard and the agent keep their pace. There is no
queue: a look that comes late looks at the frame that is newest then, and frames in between are
never made up for.

Every look is also handed to whoever asked for it (`watch`): the archive of creatures (#127) and the
counterattack rules (#139).

Nothing here touches input. The guard does not rely on it either (`agl_workbench.service`): it runs
the state tree on its own frame, so a thread that died or lags here can never let input through a
fight. What reads this: `/live`, and through `watch` the counterattack rules, in shadow mode only
(`agl_workbench.fight_shadow`, #139).

A target whose level cannot be read has its frame saved, a few per run, so that the missing Roman
numeral can be cut from it (#135).
"""

import datetime
import sys
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from agl_agent.state.combat import BaselineChange, CombatWatcher, KeptBaseline, Watched
from agl_contracts import HitEvent, HudReading
from agl_io.capture import Frame
from agl_workbench.avatars import BaselineStore

LOOK_PERIOD_S: Final = 0.045
"""A little under 0.05, so that a late wake-up now and then still leaves 20 looks a second."""
HITS_KEPT: Final = 50
RATE_WINDOW_S: Final = 5.0
"""The pace shown is measured over this long."""
UNKNOWN_LEVEL_LOOKS: Final = 5
"""How many looks in a row must fail to read the level: the badge fades in with the frame."""
UNKNOWN_LEVEL_FRAMES: Final = 10
"""How many frames with an unknown level one run saves at most."""


type Watch = Callable[[Frame, Watched, datetime.datetime, KeptBaseline | None], None]
"""Told of every look: the frame, what was read, the time of day, and the avatar's baseline."""


@dataclass(frozen=True, slots=True)
class CombatView:
    """What the fast look knows now."""

    reading: HudReading | None
    """The last look; None before the first frame. Check its age: with no new frames it stays."""
    hits: tuple[HitEvent, ...]
    """The last hits, newest first, each in its latest revision."""
    avatar: KeptBaseline | None
    looks_per_s: float | None
    """Looks at new frames per second lately; None until there are enough to tell."""
    problem: str | None
    """The last failure; None while everything works."""


class CombatMonitor:
    """Runs one `CombatWatcher` on the newest frame."""

    def __init__(
        self,
        latest: Callable[[], Frame | None],
        store: BaselineStore,
        *,
        run_id: str,
        save_frame: Callable[[Frame], None] | None = None,
        watch: Sequence[Watch] = (),
        now_ns: Callable[[], int] = time.monotonic_ns,
        wall: Callable[[], datetime.datetime] | None = None,
        background: bool = True,
    ) -> None:
        """`save_frame` keeps a frame for later study. Each of `watch` is called on the looking
        thread, so it must neither wait nor raise. Without `background` there are no threads:
        tests call `look_once`, and files are written before it returns."""
        self._latest = latest
        self._store = store
        self._save_frame = save_frame
        self._watch = tuple(watch)
        self._now_ns = now_ns
        self._wall = wall or _local_now
        self._background = background
        self._run_id = run_id
        self._watcher: CombatWatcher | None = None
        """Made with the first look, so that a broken avatar directory cannot stop the start."""
        self._look_lock = threading.Lock()
        """Held for a whole look: the watcher takes one frame at a time, in order."""
        self._lock = threading.Lock()
        self._reading: HudReading | None = None
        self._hits: OrderedDict[str, HitEvent] = OrderedDict()
        """By hit id, oldest first, at most `HITS_KEPT`."""
        self._looked: deque[int] = deque(maxlen=round(RATE_WINDOW_S / LOOK_PERIOD_S))
        """When the looks of about the last `RATE_WINDOW_S` were."""
        self._problem: str | None = None
        self._unlevelled = 0
        self._levels_saved = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._savers: list[threading.Thread] = []

    # --- lifecycle -----------------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="agl-combat", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        for saver in list(self._savers):
            saver.join(timeout=5)

    def _loop(self) -> None:
        # Absolute times: Windows wakes a thread up to 16 ms late, which must not add up.
        due = time.perf_counter()
        while not self._stop.is_set():
            self.look_once()
            due += LOOK_PERIOD_S
            wait = due - time.perf_counter()
            if wait > 0:
                self._stop.wait(wait)
            else:
                due = time.perf_counter()  # late: go on from here, make up for nothing
                self._stop.wait(0.001)

    # --- one look ------------------------------------------------------------------------------

    def look_once(self) -> HudReading | None:
        """Look at the newest frame unless it has been looked at already. Never raises: a failing
        look shows in `view().problem` and the next one tries again."""
        try:
            return self._look()
        except Exception as error:
            problem = f"{type(error).__name__}: {error}"
            with self._lock:
                new = problem != self._problem
                self._problem = problem
            if new:
                print(f"warning: the combat look failed: {problem}", file=sys.stderr, flush=True)
            return None

    def _look(self) -> HudReading | None:
        with self._look_lock:
            frame = self._latest()
            if frame is None:
                return None
            with self._lock:
                last = self._reading
            if last is not None and last.frame == frame.meta.ref:
                return last
            watcher = self._watcher
            if watcher is None:
                watcher = self._watcher = CombatWatcher(self._run_id, self._kept())
            wall = self._wall()
            seen = watcher.look(frame, wall)
            now = self._now_ns()
            with self._lock:
                self._reading = seen.reading
                for hit in seen.hits:
                    self._hits[hit.hit_id] = hit
                while len(self._hits) > HITS_KEPT:
                    self._hits.popitem(last=False)
                self._looked.append(now)
                self._problem = None
            if seen.baseline is not None:
                self._save(seen.baseline)
            self._mind_the_level(frame, seen.reading)
            for watch in self._watch:
                watch(frame, seen, wall, watcher.avatar)
            return seen.reading

    def _kept(self) -> list[KeptBaseline]:
        try:
            return self._store.load()
        except OSError as error:  # go on without: a new baseline is taken when all is quiet
            print(f"warning: the avatar baselines cannot be read: {error}", file=sys.stderr)
            return []

    def _mind_the_level(self, frame: Frame, reading: HudReading) -> None:
        target = reading.target
        if target is None or target.level is not None:
            self._unlevelled = 0
            return
        self._unlevelled += 1
        if (
            self._unlevelled == UNKNOWN_LEVEL_LOOKS
            and self._levels_saved < UNKNOWN_LEVEL_FRAMES
            and self._save_frame is not None
        ):
            self._levels_saved += 1
            keep = self._save_frame
            self._off_the_path("the frame of an unknown level", lambda: keep(frame))

    def _save(self, change: BaselineChange) -> None:
        self._off_the_path("the avatar baseline", lambda: self._store.save(change))

    def _off_the_path(self, what: str, write: Callable[[], None]) -> None:
        """Write to the disk on a thread of its own: a busy disk can take half a second."""

        def attempt() -> None:
            try:
                write()
            except Exception as error:  # the picture is a convenience; the look goes on
                print(f"warning: {what} was not saved: {error}", file=sys.stderr, flush=True)

        if not self._background:
            attempt()
            return
        saver = threading.Thread(target=attempt, name="agl-combat-save", daemon=True)
        self._savers = [thread for thread in self._savers if thread.is_alive()]
        self._savers.append(saver)
        saver.start()

    # --- reading it ----------------------------------------------------------------------------

    def reading(self) -> HudReading | None:
        """The last look. Compare its `ts` with now before acting on it."""
        with self._lock:
            return self._reading

    def view(self) -> CombatView:
        """Everything for a page."""
        now = self._now_ns()
        watcher = self._watcher
        with self._lock:
            while self._looked and now - self._looked[0] > RATE_WINDOW_S * 1e9:
                self._looked.popleft()
            looked = self._looked
            rate = None
            if len(looked) >= 2 and looked[-1] > looked[0]:
                rate = round((len(looked) - 1) / ((looked[-1] - looked[0]) / 1e9), 1)
            return CombatView(
                reading=self._reading,
                hits=tuple(reversed(self._hits.values())),
                avatar=None if watcher is None else watcher.avatar,
                looks_per_s=rate,
                problem=self._problem,
            )


def _local_now() -> datetime.datetime:
    return datetime.datetime.now().astimezone()
