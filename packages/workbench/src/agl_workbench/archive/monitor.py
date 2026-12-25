"""The archive next to the live workbench: a thread of its own behind a bounded queue (Issue #127).

`see` is called by the fast look for every frame it judged. It cuts a few small pieces out of the
frame and goes on; names are read, and everything else is done, on the thread `agl-archive`, and the
database is written on the database's thread. So the look keeps its pace, and the guard, which uses
neither, keeps its own. When the archive falls behind, looks are dropped and counted.
"""

import queue
import sys
import threading
from datetime import datetime
from typing import Final

from agl_agent.ocr import RecognizerFactory
from agl_agent.state.combat import KeptBaseline, Watched
from agl_contracts import TargetReading
from agl_io.capture import Frame
from agl_workbench.archive.evidence import Look
from agl_workbench.archive.known import KnownMonster
from agl_workbench.archive.names import NameReader
from agl_workbench.archive.store import ArchiveStore
from agl_workbench.archive.tracker import Archivist, CurrentMap, no_map
from agl_workbench.db.database import Database
from agl_workbench.status import ArchiveStatus

QUEUE_SIZE: Final = 128
"""Looks that may wait, about six seconds: loading the text model takes one, reading a new name 0.2.
A look holds some 20 kB of pixels, not the frame."""
CLOSE_TIMEOUT_S: Final = 5.0


class ArchiveMonitor:
    """One per run of the workbench. `see`, `identify` and `status` may be called by any thread."""

    def __init__(
        self,
        database: Database,
        recognizer: RecognizerFactory | None,
        *,
        run_id: str,
        no_recognizer: str = "the workbench was started without text recognition",
        current_map: CurrentMap = no_map,
        background: bool = True,
        queue_size: int = QUEUE_SIZE,
    ) -> None:
        """`current_map` gives the name of the map the player is on, as in the table `maps`, or
        None; it is asked once per encounter and must not wait (Issue #92). Without `background`
        there is no thread: `see` does everything before it returns, for tests."""
        self._names = NameReader(recognizer, no_recognizer)
        self._store = ArchiveStore(database.files)
        self._database = database
        self._archivist = Archivist(
            run_id, database.submit, self._store, self._names, current_map=current_map
        )
        self._background = background
        self._looks: queue.Queue[Look] = queue.Queue(queue_size)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._dropped = 0
        self._problem: str | None = None

    def start(self) -> None:
        """Read what is known and load the text model, both off the caller's thread."""
        self._database.submit(self._store.refresh)
        if self._background:
            self._thread = threading.Thread(target=self._run, name="agl-archive", daemon=True)
            self._thread.start()

    def close(self) -> None:
        """End the encounter in progress. Before the database closes, so that it is still stored."""
        self._looks.shutdown()
        if self._thread is not None:
            self._thread.join(CLOSE_TIMEOUT_S)
        elif not self._background:
            self._archivist.close()

    def see(
        self, frame: Frame, watched: Watched, seen: datetime, baseline: KeptBaseline | None
    ) -> None:
        """Take in one look. Never waits and never raises."""
        try:
            look = Look.cut(frame, watched, seen, baseline)
            if self._background:
                self._looks.put_nowait(look)
            else:
                self._take(look)
        except queue.Full, queue.ShutDown:
            with self._lock:
                self._dropped += 1
        except Exception as error:  # the look at the health bars must go on
            self._say(error)

    def identify(self, frame: Frame, target: TargetReading | None) -> KnownMonster | None:
        """The archived creature that `frame` shows as the target, or None: see `KnownMonsters`.

        Reads memory only, so the counterattack rules (#139) can ask for every look. Only a result
        with `confirmed` is a creature the agent may fight."""
        return self._store.known.identify(frame, target)

    def status(self) -> ArchiveStatus:
        index = self._store.known.index
        with self._lock:
            return ArchiveStatus(
                confirmed=index.confirmed,
                candidates=index.candidates,
                encounters=self._archivist.encounters,
                names_problem=self._names.problem,
                pictures_full=self._store.full,
                dropped=self._dropped,
                problem=self._problem,
            )

    def _run(self) -> None:
        self._names.load()
        while True:
            try:
                look = self._looks.get()
            except queue.ShutDown:
                break
            self._take(look)
        try:
            self._archivist.close()
        except Exception as error:
            self._say(error)

    def _take(self, look: Look) -> None:
        try:
            self._archivist.look(look)
        except Exception as error:  # one look's failure is not the next one's
            self._say(error)

    def _say(self, error: Exception) -> None:
        problem = f"{type(error).__name__}: {error}"
        with self._lock:
            repeated, self._problem = problem == self._problem, problem
        if not repeated:
            print(f"warning: the archive missed a look: {problem}", file=sys.stderr, flush=True)
