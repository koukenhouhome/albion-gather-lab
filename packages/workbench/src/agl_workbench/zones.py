"""Which zone the player is in, for the rest of the workbench (Issue #92).

A thread of its own runs `agl_agent.zone.ZoneReader` on the newest frame every `LOOK_PERIOD_S`.
`current()` can be asked at any time and fails closed: the zone, or None while it is unknown. The
monster records ask it (#127), and so does the authorisation to fight (#210).

An answer is never older than `STALE_S`: when frames stop coming, or this thread hangs, the zone is
unknown. Unlike the fast look at the health bars this one may take its time, so what it learns and
the frames it saves are written on the same thread.

Zones it is sure of get a row in the database's `maps`; the pictures of zones it learned go to
`agl_workbench.zone_files`. Losing either stops nothing.
"""

import datetime
import sys
import threading
import time
from collections.abc import Callable
from typing import Final

from agl_agent.ocr import RecognizerFactory
from agl_agent.zone import (
    KnownZone,
    KnownZones,
    ZoneReader,
    built_in_zones,
)
from agl_contracts import ZoneProblem, ZoneReading
from agl_io.capture import Frame
from agl_workbench.db.database import Database
from agl_workbench.db.maps import saw_map
from agl_workbench.status import ZoneStatus
from agl_workbench.zone_files import ZoneRecord, ZoneStore, zone_id_of

LOOK_PERIOD_S: Final = 0.5
"""A change of zone hides the line for three seconds or more, so no change goes unseen, and a zone
is confirmed 1.5 s after the line is back. A look takes 2 to 3 ms, with the recogniser about 60."""
STALE_S: Final = 2.0
LAST_SEEN_EVERY_S: Final = 60.0
"""How often `maps.last_seen_at` is written again while the player stays."""
UNKNOWN_LOOKS: Final = 5
"""So many looks in a row at a line that stays unread, and the frame is saved."""
UNKNOWN_FRAMES: Final = 10
"""How many such frames one run saves at most."""
_UNREAD: Final = frozenset({ZoneProblem.NOT_READ, ZoneProblem.TOO_ALIKE, ZoneProblem.NO_OCR})


class ZoneMonitor:
    """Runs one `ZoneReader` on the newest frame."""

    def __init__(
        self,
        latest: Callable[[], Frame | None],
        store: ZoneStore,
        *,
        run_id: str,
        database: Database | None = None,
        recognizer: RecognizerFactory | None = None,
        save_frame: Callable[[Frame], None] | None = None,
        now_ns: Callable[[], int] = time.monotonic_ns,
        wall: Callable[[], datetime.datetime] | None = None,
        after_look: Callable[[], None] | None = None,
    ) -> None:
        """`recognizer` loads the text recogniser when a zone without a picture comes up;
        `save_frame` keeps the frame of a line that cannot be read; the thread calls `after_look`
        after every look, also after one without a new frame."""
        self._latest = latest
        self._store = store
        self._run_id = run_id
        self._database = database
        self._recognizer = recognizer
        self._save_frame = save_frame
        self._now_ns = now_ns
        self._wall = wall or _local_now
        self._after_look = after_look
        self._reader: ZoneReader | None = None
        """Made with the first look, so that a broken picture cannot stop the start."""
        self._look_lock = threading.Lock()
        """Held for a whole look: the reader takes one frame at a time, in order."""
        self._lock = threading.Lock()
        self._reading: ZoneReading | None = None
        self._problem: str | None = None
        self._recorded: tuple[str, int] | None = None
        """The zone last written to the database, and when."""
        self._unread = 0
        self._frames_saved = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- asking --------------------------------------------------------------------------------

    def current(self) -> ZoneReading | None:
        """The zone the player is in now; None while it is unknown, for whatever reason."""
        with self._lock:
            reading = self._reading
        if reading is None or not reading.known or self._age_s(reading) > STALE_S:
            return None
        return reading

    def status(self) -> ZoneStatus:
        """The last look, for the status and the pages: also why the zone is unknown."""
        with self._lock:
            reading, problem = self._reading, self._problem
        now = self.current()
        reader = self._reader
        why = None
        if now is None:
            why = "no_picture" if reading is None or reading.known else str(reading.problem)
        return ZoneStatus(
            name=None if now is None else now.name,
            tier=None if now is None else now.tier,
            confidence=0.0 if now is None else now.confidence,
            source=None if now is None or now.source is None else str(now.source),
            unknown_because=why,
            text="" if reading is None else reading.text,
            age_s=None if reading is None else round(self._age_s(reading), 1),
            ocr_problem=None if reader is None else reader.ocr_problem,
            problem=problem,
        )

    def _age_s(self, reading: ZoneReading) -> float:
        return max(0.0, (self._now_ns() - reading.ts.monotonic_ns) / 1e9)

    # --- lifecycle -----------------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="agl-zone", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _loop(self) -> None:
        while not self._stop.wait(LOOK_PERIOD_S):
            self.look_once()
            if self._after_look is not None:
                try:
                    self._after_look()
                except Exception as error:  # the thread must live
                    _warn(f"after the zone look: {type(error).__name__}: {error}")

    # --- one look ------------------------------------------------------------------------------

    def look_once(self) -> ZoneReading | None:
        """Look at the newest frame unless it has been looked at already. Never raises: a failing
        look leaves the zone unknown, shows in `status().problem`, and the next one tries again."""
        try:
            return self._look()
        except Exception as error:
            problem = f"{type(error).__name__}: {error}"
            with self._lock:
                new = problem != self._problem
                self._problem = problem
                self._reading = None
            if new:
                _warn(f"the zone look failed: {problem}")
            return None

    def _look(self) -> ZoneReading | None:
        with self._look_lock:
            frame = self._latest()
            if frame is None:
                return None
            with self._lock:
                last = self._reading
            if last is not None and last.frame == frame.meta.ref:
                return last
            if self._reader is None:
                self._reader = ZoneReader(self._known(), self._recognizer)
            seen = self._reader.look(frame)
            with self._lock:
                self._reading = seen.reading
                self._problem = None
            if seen.learned is not None:
                self._keep(seen.learned, seen.reading)
            self._record(seen.reading)
            self._mind_the_unread(frame, seen.reading)
            return seen.reading

    def _known(self) -> KnownZones:
        known = KnownZones(built_in_zones())
        try:
            learned = self._store.load()
        except OSError as error:  # go on without: they are learned again
            _warn(f"the learned zone pictures cannot be read: {error}")
            return known
        for zone in learned:
            if not known.add(zone):
                _warn(f"a kept picture of {zone.name} shows no name and is left out")
        return known

    def _keep(self, zone: KnownZone, reading: ZoneReading) -> None:
        record = ZoneRecord(
            zone_id=zone_id_of(zone),
            name=zone.name,
            tier=zone.tier,
            learned_at=self._wall(),
            run_id=self._run_id,
            frame_id=reading.frame.frame_id,
            confidence=reading.confidence,
            detector=reading.detector,
            version=reading.version,
        )
        print(f"zone: learned {zone.name} (tier {zone.tier}), {record.zone_id}", flush=True)
        try:
            self._store.save(zone, record)
        except OSError as error:  # this run knows the zone all the same
            _warn(f"the picture of {zone.name} was not saved: {error}")

    def _record(self, reading: ZoneReading) -> None:
        if self._database is None or reading.name is None:
            return
        now = self._now_ns()
        if self._recorded is not None:
            name, at = self._recorded
            if name == reading.name and now - at < LAST_SEEN_EVERY_S * 1e9:
                return
        self._recorded = (reading.name, now)
        self._database.submit(saw_map(reading.name, reading.tier, self._wall()))

    def _mind_the_unread(self, frame: Frame, reading: ZoneReading) -> None:
        if reading.problem not in _UNREAD:
            self._unread = 0
            return
        self._unread += 1
        if (
            self._unread == UNKNOWN_LOOKS
            and self._frames_saved < UNKNOWN_FRAMES
            and self._save_frame is not None
        ):
            self._frames_saved += 1
            try:
                self._save_frame(frame)
            except Exception as error:  # the picture is a convenience; the look goes on
                _warn(f"the frame of an unread zone was not saved: {error}")


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr, flush=True)


def _local_now() -> datetime.datetime:
    return datetime.datetime.now().astimezone()
