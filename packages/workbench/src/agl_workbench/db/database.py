"""The workbench's side of the database: one thread that owns it, behind a bounded queue (#137).

Whoever has something to store calls `Database.submit` with a job and goes on; the job runs later,
on the database's own thread, in a transaction of its own. So a slow or full disk can delay or
lose rows, and nothing else: the guard, the emergency stop, the leases and the input audit log
never wait for the database, and nothing here raises into them. What was lost is counted and shown
on the status page (`DatabaseStatus`).

That thread also does what has to come first when the workbench starts: take the `WriterLock`,
back up and upgrade an old database, and make the day's backup. When the database cannot be
opened, or no backup can be made, the workbench runs on without it and says why.
"""

import queue
import sqlite3
import sys
import threading
from collections.abc import Callable, Sequence
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Final, Literal

from agl_workbench.db.backup import BackupFolder, Reason
from agl_workbench.db.files import DatabaseFiles, WriterLock
from agl_workbench.db.maintain import open_for_writing
from agl_workbench.db.records import Job
from agl_workbench.db.schema import (
    LocalDatabaseError,
    Migration,
    load_migrations,
    transaction,
)
from agl_workbench.status import NO_BACKUP_ROOT, DatabaseStatus

QUEUE_SIZE: Final = 256
"""Jobs that may wait; the next one is refused and counted instead of growing the queue."""
CLOSE_TIMEOUT_S: Final = 5.0


def local_now() -> datetime:
    """Now, in local time with its offset: backups are named by the user's clock."""
    return datetime.now().astimezone()


def _print(message: str) -> None:
    print(f"database: {message}", file=sys.stderr, flush=True)


class Database:
    """The database of one workbench run. Every method may be called from any thread."""

    def __init__(
        self,
        files: DatabaseFiles,
        backup_root: Path | None,
        *,
        commit: str = "unknown",
        migrations: Sequence[Migration] | None = None,
        queue_size: int = QUEUE_SIZE,
        now: Callable[[], datetime] = local_now,
        say: Callable[[str], None] = _print,
    ) -> None:
        """`migrations`, `queue_size`, `now` and `say` (warnings on the console) are for tests."""
        self.files = files
        self._backup_root = backup_root
        self._commit = commit
        self._migrations = migrations
        self._now = now
        self._say = say
        self._jobs: queue.Queue[Job] = queue.Queue(queue_size)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        """Guards the fields below; held for a moment only, never while the disk is used."""
        self._state: Literal["opening", "ready", "unavailable", "closed"] = "opening"
        self._version: int | None = None
        self._problem: str | None = None
        self._backup_problem: str | None = None
        self._last_backup: str | None = None
        self._dropped = 0
        self._failed = 0

    def start(self) -> None:
        """Open the database on its own thread. Returns at once and never raises for it."""
        self._thread = threading.Thread(target=self._run, name="agl-db", daemon=True)
        self._thread.start()

    def submit(self, job: Job) -> bool:
        """Hand over a job; never waits. False: it was dropped, because the database is not
        there, the workbench is closing, or too many jobs wait already."""
        try:
            self._jobs.put_nowait(job)
        except queue.Full, queue.ShutDown:
            with self._lock:
                self._dropped += 1
            return False
        return True

    def status(self) -> DatabaseStatus:
        with self._lock:
            return DatabaseStatus(
                state=self._state,
                path=str(self.files.main),
                schema_version=self._version,
                problem=self._problem,
                waiting=self._jobs.qsize(),
                dropped=self._dropped,
                failed=self._failed,
                last_backup=self._last_backup,
                backup_problem=self._backup_problem,
            )

    def close(self, timeout_s: float = CLOSE_TIMEOUT_S) -> None:
        """Take no more jobs, finish the waiting ones, and close the database; gives up after
        `timeout_s`, so that a disk that hangs does not keep the workbench from ending."""
        self._jobs.shutdown()
        if self._thread is None:
            return
        self._thread.join(timeout_s)
        if self._thread.is_alive():
            self._say(f"still busy after {timeout_s:.0f} s; {self._jobs.qsize()} job(s) are lost")

    # --- the thread ------------------------------------------------------------------------------

    def _run(self) -> None:
        try:
            with WriterLock(self.files), closing(self._open()) as conn:
                self._back_up_daily()
                with self._lock:
                    self._state = "ready"
                self._work(conn)
            with self._lock:
                self._state = "closed"
        except Exception as error:  # whatever it is, only the database is lost
            self._give_up(error)

    def _open(self) -> sqlite3.Connection:
        migrations = load_migrations() if self._migrations is None else self._migrations
        try:
            folder = self._folder()
        except LocalDatabaseError:  # `_back_up_daily` says it; only an upgrade has to stop here
            folder = None
        new = not self.files.main.exists()
        opened = open_for_writing(
            self.files, folder, migrations, commit=self._commit, moment=self._now()
        )
        if new:
            self._say(f"made a new, empty database at {self.files.main}")
            if folder is not None and (last := folder.newest()) is not None:
                self._say(f"warning: there was one before; to get it back: restore {last.file}")
        if opened.backup is not None:
            self._say(f"upgraded to version {len(migrations)}, backup {opened.backup.file}")
        with self._lock:
            self._version = len(migrations)
        return opened.conn

    def _folder(self) -> BackupFolder | None:
        return None if self._backup_root is None else BackupFolder(self._backup_root, self.files)

    def _back_up_daily(self) -> None:
        """The first start of a day makes a backup. Without one the database works all the same."""
        try:
            folder = self._folder()
            if folder is None:
                self._no_backup(NO_BACKUP_ROOT)
                return
            moment = self._now()
            if not folder.has_daily(moment.date()):
                made = folder.create(Reason.DAILY, commit=self._commit, moment=moment)
                self._say(f"daily backup {made.file}")
                self._prune(folder)
            newest = folder.newest()
        except (LocalDatabaseError, OSError) as error:
            self._no_backup(str(error))
            return
        with self._lock:
            self._last_backup = None if newest is None else newest.file

    def _prune(self, folder: BackupFolder) -> None:
        """Make room. The new backup is good even if an old one cannot be deleted."""
        try:
            removed = folder.prune_daily()
        except OSError as error:
            self._say(f"warning: an old daily backup could not be deleted: {error}")
            return
        if removed:
            self._say(f"deleted {len(removed)} old daily backup(s): {', '.join(removed)}")

    def _no_backup(self, why: str) -> None:
        with self._lock:
            self._backup_problem = why
        self._say(f"warning: no daily backup: {why}")

    def _work(self, conn: sqlite3.Connection) -> None:
        """Run the jobs until `close`, those still waiting included."""
        while True:
            try:
                job = self._jobs.get()
            except queue.ShutDown:
                return
            try:
                with transaction(conn):
                    job(conn)
            except Exception as error:  # one job's failure is not the next one's
                self._job_failed(error)

    def _job_failed(self, error: Exception) -> None:
        problem = f"{type(error).__name__}: {error}"
        with self._lock:
            self._failed += 1
            repeated = problem == self._problem
            self._problem = problem
        if not repeated:  # a full disk fails every job; once is enough on the console
            self._say(f"warning: a write failed and is lost: {problem}")

    def _give_up(self, error: Exception) -> None:
        with self._lock:
            self._state = "unavailable"
            self._problem = str(error) or type(error).__name__
            self._dropped += self._jobs.qsize()
        self._jobs.shutdown(immediate=True)
        self._say(f"warning: running without the database: {error}")
