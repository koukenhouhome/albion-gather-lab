"""The two operations that change the database as a whole: upgrading and restoring (Issue #137).

Both need the `WriterLock`, so neither can run while the workbench does. Before either changes
anything, the database as it is has been backed up; when a step fails, it is still there.
"""

import os
import sqlite3
from collections.abc import Sequence
from contextlib import closing, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

from agl_workbench.db.backup import BackupError, BackupFolder, BackupInfo, Reason
from agl_workbench.db.files import DatabaseFiles, WriterLock, copy_checked, sha256_of
from agl_workbench.db.images import bad_images, copy_images, image_path, stored_images
from agl_workbench.db.schema import (
    DAMAGED,
    LocalDatabaseError,
    Migration,
    check_version,
    connect,
    connect_file,
    connect_query,
    migrate,
    problems,
    row_counts,
    schema_version,
)

_INCOMING: Final = "agl.db.restoring"
_SET_ASIDE: Final = "before-restore-"


class RestoreError(LocalDatabaseError):
    """The restore did not happen; the database is the one from before."""


@dataclass(frozen=True, slots=True)
class Opened:
    conn: sqlite3.Connection
    backup: BackupInfo | None
    """The backup made before an upgrade; None when there was nothing to upgrade."""


def open_for_writing(
    files: DatabaseFiles,
    folder: BackupFolder | None,
    migrations: Sequence[Migration],
    *,
    commit: str,
    moment: datetime,
) -> Opened:
    """Open the database with its tables up to date, creating it if there is none.

    The caller holds the `WriterLock`. An existing database is upgraded only after a backup, so
    without a backup folder that works it stays as it is and this raises."""
    files.directory.mkdir(parents=True, exist_ok=True)
    conn = connect(files.main, create=True)
    try:
        version = check_version(conn, migrations)
        backup: BackupInfo | None = None
        if 0 < version < len(migrations):
            if folder is None:
                raise BackupError(
                    f"the database must be upgraded from version {version} to {len(migrations)}, "
                    "and that needs a backup first: set AGL_BACKUP_ROOT (docs/modules/database.md)"
                )
            backup = folder.create(
                Reason.UPGRADE, commit=commit, moment=moment, to_version=len(migrations)
            )
        conn.execute("PRAGMA journal_mode = WAL")
        migrate(conn, migrations)
    except BaseException:
        conn.close()
        raise
    return Opened(conn, backup)


@dataclass(frozen=True, slots=True)
class Restored:
    info: BackupInfo
    """The backup that is now the database."""
    previous: BackupInfo | None
    """The backup of the database it replaced; None when there was none, or it was damaged."""
    set_aside: Path | None
    """Where the files of a damaged database were put; it could not be backed up."""
    images_copied: int
    images_missing: tuple[str, ...]
    """Pictures the database names that neither it nor the backup folder has."""


def restore(
    files: DatabaseFiles,
    folder: BackupFolder,
    given: str,
    migrations: Sequence[Migration],
    *,
    commit: str,
    moment: datetime,
) -> Restored:
    """Make the backup `given` the database again.

    Order: check the backup; copy it next to the database and check the copy; fetch missing
    pictures; copy the present database aside and back it up; swap the file in one step; check the
    result. Up to the swap the present database stays in its place; after a failed check it is put
    back."""
    with WriterLock(files):
        info = folder.verify(folder.find(given))
        if info.schema_version > len(migrations):
            raise RestoreError(
                f"{info.file} has version {info.schema_version}, this program knows versions up "
                f"to {len(migrations)}: run the newer code (git pull) and restore again"
            )
        incoming = files.directory / _INCOMING
        try:
            copy_checked(folder.root / info.file, incoming, info.sha256)
            copied, missing = _fetch_images(incoming, files, folder)
            previous, set_aside = _keep_present(files, folder, commit, moment)
            _swap(files, incoming, set_aside, info)
        except (OSError, sqlite3.Error, BackupError) as error:
            raise RestoreError(f"nothing was restored: {error}") from error
        finally:
            with suppress(OSError):
                incoming.unlink(missing_ok=True)
        if previous is not None:  # its verified backup is in the backup folder
            _remove_set_aside(files, set_aside)
            set_aside = None
    return Restored(info, previous, set_aside, copied, missing)


def _fetch_images(
    incoming: Path, files: DatabaseFiles, folder: BackupFolder
) -> tuple[int, tuple[str, ...]]:
    with closing(connect_file(incoming)) as conn:
        images = stored_images(conn)
    wanted = bad_images(images, files.images)
    missing = copy_images(wanted, folder.root, files.images)
    return len(wanted) - len(missing), tuple(image_path(sha256) for sha256 in missing)


def _keep_present(
    files: DatabaseFiles, folder: BackupFolder, commit: str, moment: datetime
) -> tuple[BackupInfo | None, Path | None]:
    """Copy the present database's files aside, then back it up unless it is damaged.

    The copy comes first: opening a damaged database can already change its files."""
    if not files.main.exists():
        return None, None
    aside = files.directory / f"{_SET_ASIDE}{moment:%Y%m%d-%H%M%S}"
    aside.mkdir()
    try:
        for part in files.parts[:2]:  # not the -shm index: SQLite makes a new one
            if part.exists():
                copy_checked(part, aside / part.name)
        if _is_damaged(files.main):
            return None, aside
        previous = folder.create(Reason.RESTORE, commit=commit, moment=moment)
        _fold_in_writes(files)
        # Aside is what `_put_back` compares with, so it follows: one file, nothing in a log.
        copy_checked(files.main, aside / files.main.name)
        (aside / files.parts[1].name).unlink(missing_ok=True)
    except BaseException:
        _remove_set_aside(files, aside)  # the database itself is still in its place
        raise
    return previous, aside


def _is_damaged(path: Path) -> bool:
    """Whether the file's content is broken; a file that is merely locked raises instead."""
    try:
        with closing(connect_query(path)) as conn:
            return bool(problems(conn))
    except sqlite3.DatabaseError as error:
        if getattr(error, "sqlite_errorcode", 0) & 0xFF in DAMAGED:
            return True
        raise


def _fold_in_writes(files: DatabaseFiles) -> None:
    """Move what is in `agl.db-wal` into `agl.db` and take the extra files away, which only works
    while no other program has the database open."""
    with closing(connect(files.main)) as conn:
        mode = str(conn.execute("PRAGMA journal_mode = DELETE").fetchone()[0])
    if mode != "delete" or any(part.exists() for part in files.parts[1:]):
        raise RestoreError(f"another program has {files.main} open; close it and restore again")


def _swap(files: DatabaseFiles, incoming: Path, aside: Path | None, info: BackupInfo) -> None:
    try:
        for part in files.parts[1:]:  # a damaged database's; never let the new file take them over
            part.unlink(missing_ok=True)
        os.replace(incoming, files.main)
        with closing(connect_query(files.main)) as conn:
            found = problems(conn)
            if found or schema_version(conn) != info.schema_version:
                raise RestoreError(f"the restored database is not sound: {found[:1]}")
            if row_counts(conn) != info.rows:
                raise RestoreError("the restored database does not have the backup's rows")
    except BaseException as error:
        _put_back(files, aside, error)
        raise


def _put_back(files: DatabaseFiles, aside: Path | None, cause: BaseException) -> None:
    """Make the database's files what they were before `_swap`: those in `aside`, or none.

    A file that is still the old one is left alone: when another program holds it open, that is
    why the swap failed, and it could not be replaced by its copy either."""
    try:
        for part in files.parts:
            kept = None if aside is None else aside / part.name
            if kept is None or not kept.exists():
                part.unlink(missing_ok=True)
            elif not part.exists() or sha256_of(part) != sha256_of(kept):
                copy_checked(kept, part)
    except OSError as error:
        where = "" if aside is None else f"; its files are in {aside}"
        raise RestoreError(
            f"the restore failed ({cause}) and the previous database could not be put back "
            f"({error}){where}"
        ) from cause
    _remove_set_aside(files, aside)


def _remove_set_aside(files: DatabaseFiles, aside: Path | None) -> None:
    """Delete the copies `_keep_present` made. What cannot be deleted stays: it does no harm."""
    if aside is None:
        return
    with suppress(OSError):
        for part in files.parts:
            (aside / part.name).unlink(missing_ok=True)
        aside.rmdir()
