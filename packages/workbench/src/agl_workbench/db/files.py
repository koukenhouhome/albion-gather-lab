"""Where the database's files are, who may write them, and copying them safely (Issue #137)."""

import hashlib
import msvcrt
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Final, Self

from agl_workbench.db.schema import LocalDatabaseError

DATABASE_NAME: Final = "agl.db"
WAL_SUFFIXES: Final = ("-wal", "-shm")
"""What SQLite keeps next to an open database: writes not yet in the main file, and an index."""


_LOCK_TRIES: Final = 5
_LOCK_PAUSE_S: Final = 0.1


class NoDatabaseError(LocalDatabaseError):
    """There is no database yet: nothing is broken, and there is nothing to work on."""


class DatabaseInUseError(LocalDatabaseError):
    """Another process may write the database: the workbench, or a `migrate` or `restore`."""


@dataclass(frozen=True, slots=True)
class DatabaseFiles:
    """The database under `<AGL_DATA_ROOT>/db`."""

    directory: Path

    @property
    def main(self) -> Path:
        return self.directory / DATABASE_NAME

    @property
    def parts(self) -> tuple[Path, ...]:
        """The main file and what belongs to it. A main file next to another one's `-wal` would
        take over its writes, so they are only ever moved or removed together."""
        return (self.main, *(self.directory / f"{DATABASE_NAME}{end}" for end in WAL_SUFFIXES))

    def existing(self) -> Path:
        """The main file, or `NoDatabaseError`."""
        if not self.main.is_file():
            raise NoDatabaseError(
                f"there is no database at {self.main} yet; the workbench makes it when it starts"
            )
        return self.main

    @property
    def lock(self) -> Path:
        return self.directory / f"{DATABASE_NAME}.lock"

    @property
    def images(self) -> Path:
        """The folder `images.path` is relative to; the pictures are in its `images` folder."""
        return self.directory


class WriterLock:
    """Held by the one process that may write the database, for as long as it may.

    A lock on a byte of `agl.db.lock`: Windows drops it when the process ends, however it ends,
    so nothing has to be cleaned up after a crash. Backups do not need it."""

    def __init__(self, files: DatabaseFiles) -> None:
        self._files = files
        self._handle: int | None = None

    def __enter__(self) -> Self:
        self._files.directory.mkdir(parents=True, exist_ok=True)
        handle = os.open(self._files.lock, os.O_RDWR | os.O_CREAT)
        for left in reversed(range(_LOCK_TRIES)):  # `status` holds it for a moment to look
            try:
                msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
                break
            except OSError as error:
                if left:
                    time.sleep(_LOCK_PAUSE_S)
                    continue
                os.close(handle)
                raise DatabaseInUseError(
                    f"{self._files.main} is in use by the workbench or by another database "
                    "command; stop it first (Ctrl+C in the workbench's window)"
                ) from error
        self._handle = handle
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        if self._handle is not None:
            os.close(self._handle)  # closing drops the lock
            self._handle = None


def sha256_of(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def copy_checked(source: Path, target: Path, sha256: str | None = None) -> None:
    """Copy through a temporary name and compare the content, so that `target` is either
    untouched or a whole copy. With `sha256`, the source must have that content too."""
    expected = sha256 or sha256_of(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.partial")
    try:
        shutil.copyfile(source, partial)
        with partial.open("rb+") as file:
            os.fsync(file.fileno())  # on the disk before it gets the name, in case of a power cut
        if sha256_of(partial) != expected:
            raise OSError(f"the copy of {source} does not have the expected content")
        os.replace(partial, target)
    except OSError:
        partial.unlink(missing_ok=True)
        raise
