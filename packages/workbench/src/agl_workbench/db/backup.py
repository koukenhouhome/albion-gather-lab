"""Backups: whole, checked copies of the database with a description next to each (Issue #137).

    <AGL_BACKUP_ROOT>/agl-20261225-013045-i127.db     the copy, one file that stands on its own
    <AGL_BACKUP_ROOT>/agl-20261225-013045-i127.json   why, when, which version, rows, SHA-256
    <AGL_BACKUP_ROOT>/images/ab/<sha256>.png          the pictures, shared by all backups

The copy is made with SQLite's online backup, never by copying `agl.db`: while the workbench runs,
its last writes are in `agl.db-wal`, and a plain copy of the main file can even lack the tables.
It gets its real name last, so a `.db` with a description is a backup that was finished and checked.

Only names of this module's own pattern, directly in the backup folder, are ever read or deleted,
and only daily backups are deleted.
"""

import os
import re
import sqlite3
from contextlib import closing, suppress
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

from agl_workbench.db.files import DatabaseFiles, sha256_of
from agl_workbench.db.images import copy_images, image_path, images_to_back_up, stored_images
from agl_workbench.db.schema import (
    LocalDatabaseError,
    connect,
    connect_file,
    connect_query,
    content_digest,
    problems,
    row_counts,
    schema_version,
)
from agl_workbench.evidence import write_whole

DAILY_KEPT: Final = 30
_NAME: Final = re.compile(
    r"agl-(?P<at>\d{8}-\d{6})-(?P<label>i[1-9]\d*|manual|daily|pre-v[1-9]\d*|pre-restore)\.db"
)
_PARTIAL: Final = ".partial"


class BackupError(LocalDatabaseError):
    """No backup was made, or a backup cannot be used; nothing else has changed."""


class Reason(StrEnum):
    MANUAL = "manual"
    ISSUE = "issue"
    DAILY = "daily"
    UPGRADE = "pre-upgrade"
    RESTORE = "pre-restore"


class BackupInfo(BaseModel):
    """The description next to a backup."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    file: str
    reason: Reason
    issues: tuple[int, ...] = ()
    """The Issues it was made for; the first one is in the file name."""
    created_at: AwareDatetime
    commit: str
    """The code that made the backup."""
    schema_version: int
    rows: dict[str, int]
    size_bytes: int
    sha256: str
    images: int
    """How many pictures the database names."""
    images_missing: tuple[str, ...] = ()
    """Pictures it names that were not there to be copied: they are not in the backup."""


@dataclass(frozen=True, slots=True)
class BackupEntry:
    """A file in the backup folder that has the name of a backup."""

    path: Path
    info: BackupInfo | None
    problem: str | None
    """Why it has no usable description; such a file is never restored or deleted."""


class BackupFolder:
    def __init__(self, root: Path, files: DatabaseFiles) -> None:
        if not root.is_absolute():
            raise BackupError(f"the backup folder must be an absolute path, not {root}")
        self.root = root.resolve()
        self._files = files
        if self.root.is_relative_to(files.directory.resolve()):
            raise BackupError(f"the backup folder {self.root} is inside the database's folder")

    # --- reading ---------------------------------------------------------------------------------

    def entries(self) -> list[BackupEntry]:
        """Everything named like a backup, newest first; empty when the folder is not there."""
        if not self.root.is_dir():
            return []
        found: list[tuple[str, Path]] = []
        for path in self.root.iterdir():
            match = _NAME.fullmatch(path.name)
            if match is not None and path.is_file() and not path.is_symlink():
                found.append((match["at"], path))
        return [_entry(path) for _, path in sorted(found, reverse=True)]

    def newest(self) -> BackupInfo | None:
        return next((entry.info for entry in self.entries() if entry.info is not None), None)

    def has_daily(self, day: date) -> bool:
        start = f"agl-{day:%Y%m%d}-"
        return any(info.file.startswith(start) for _, info in self._dailies())

    def find(self, given: str) -> Path:
        """The backup file a user names, as a file name or a full path; it must be a backup
        directly in this folder."""
        path = Path(given)
        if not path.is_absolute() and path.name != given:
            raise BackupError(f"give the file name of a backup or its full path, not {given!r}")
        path = (self.root / path).resolve()  # an absolute path replaces the root
        if path.parent != self.root:
            raise BackupError(f"{path} is not in the backup folder {self.root}")
        if _NAME.fullmatch(path.name) is None:
            raise BackupError(f"{path.name} is not the name of a backup")
        if not path.is_file():
            raise BackupError(f"there is no backup {path}")
        return path

    def verify(self, path: Path) -> BackupInfo:
        """The description of a backup whose content agrees with it; `BackupError` otherwise."""
        entry = _entry(path)
        if entry.info is None:
            raise BackupError(f"{path.name}: {entry.problem}")
        try:
            check_copy(path, entry.info)
        except (OSError, sqlite3.Error) as error:
            raise BackupError(f"{path.name} cannot be read: {error}") from error
        return entry.info

    def unchanged_since(self) -> BackupInfo | None:
        """The newest lasting backup when it holds exactly what the database holds now, else None
        (Issue #138). A daily one does not count, it is deleted some day; neither does a damaged
        one or one that lacks pictures: then a new one is due."""
        lasting = (e.info for e in self.entries() if e.info and e.info.reason is not Reason.DAILY)
        newest = next(lasting, None)
        if newest is None or newest.images_missing:
            return None
        path = self.root / newest.file
        try:
            self.verify(path)
        except BackupError:
            return None
        with (
            closing(connect_query(self._files.existing())) as live,
            closing(connect_file(path)) as copy,
        ):
            same = content_digest(live) == content_digest(copy)
        return newest if same else None

    # --- writing ---------------------------------------------------------------------------------

    def create(
        self,
        reason: Reason,
        *,
        commit: str,
        moment: datetime,
        issues: tuple[int, ...] = (),
        to_version: int | None = None,
    ) -> BackupInfo:
        """Make one backup. On failure nothing with a backup's name is left behind.

        `issues` belong to `Reason.ISSUE`, `to_version` (the version an upgrade leads to) to
        `Reason.UPGRADE`."""
        self._files.existing()
        label = _label(reason, issues, to_version)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            final, partial = self._reserve(moment, label)
            try:
                return self._create(final, partial, reason, commit, moment, issues)
            except BaseException:
                _discard(partial)
                if not final.exists():  # then a description of it is ours: the name was free
                    with suppress(OSError):
                        final.with_suffix(".json").unlink(missing_ok=True)
                raise
        except (OSError, sqlite3.Error) as error:
            raise BackupError(f"no backup was made in {self.root}: {error}") from error

    def _reserve(self, moment: datetime, label: str) -> tuple[Path, Path]:
        """A free name, taken by creating its temporary file; a second later when another backup
        of the same second has it."""
        for later in range(60):
            at = moment + timedelta(seconds=later)
            final = self.root / f"agl-{at:%Y%m%d-%H%M%S}-{label}.db"
            if final.exists() or final.with_suffix(".json").exists():
                continue
            partial = final.with_name(final.name + _PARTIAL)
            with suppress(FileExistsError):
                partial.open("xb").close()
                return final, partial
        raise BackupError(f"no free name for a backup ({label}) in {self.root}")

    def _create(
        self,
        final: Path,
        partial: Path,
        reason: Reason,
        commit: str,
        moment: datetime,
        issues: tuple[int, ...],
    ) -> BackupInfo:
        with closing(connect_query(self._files.main)) as live, closing(connect(partial)) as copy:
            live.backup(copy)
            # The copy says "write-ahead log" like its source; without it, it is one whole file.
            copy.execute("PRAGMA journal_mode = DELETE")
        with closing(connect_file(partial)) as copy:
            found = problems(copy)
            if found:
                raise BackupError(f"no backup was made, the database has problems: {found[0]}")
            version, rows, images = schema_version(copy), row_counts(copy), stored_images(copy)
        wanted = images_to_back_up(images, self._files.images, self.root)
        missing = copy_images(wanted, self._files.images, self.root)
        info = BackupInfo(
            file=final.name,
            reason=reason,
            issues=issues,
            created_at=moment,
            commit=commit,
            schema_version=version,
            rows=rows,
            size_bytes=partial.stat().st_size,
            sha256=sha256_of(partial),
            images=len(images),
            images_missing=tuple(image_path(sha256) for sha256 in missing),
        )
        description = (info.model_dump_json(indent=2) + "\n").encode("utf-8")
        write_whole(final.with_suffix(".json"), description)
        os.rename(partial, final)  # last: it fails rather than replace a file
        return info

    def prune_daily(self, keep: int = DAILY_KEPT) -> list[str]:
        """Delete the daily backups beyond the newest `keep`; return their names.

        Only files that both have the name of a daily backup and are described as one count and
        are deleted, so nothing else in the folder can be lost. Pictures are never deleted."""
        removed: list[str] = []
        for path, _ in self._dailies()[keep:]:
            path.unlink()  # first, so that what a failure leaves over is not a file without a why
            path.with_suffix(".json").unlink(missing_ok=True)
            removed.append(path.name)
        return removed

    def _dailies(self) -> list[tuple[Path, BackupInfo]]:
        """The finished daily backups, newest first."""
        return [
            (entry.path, entry.info)
            for entry in self.entries()
            if entry.info is not None
            and entry.info.reason is Reason.DAILY
            and entry.path.name.endswith(f"-{Reason.DAILY}.db")
        ]


def check_copy(path: Path, info: BackupInfo) -> None:
    """Raise `BackupError` unless `path` has exactly the content `info` describes."""
    if path.stat().st_size != info.size_bytes or sha256_of(path) != info.sha256:
        raise BackupError(f"{path.name} is not the file that was backed up (size or SHA-256)")
    with closing(connect_file(path)) as conn:
        found = problems(conn)
        if found:
            raise BackupError(f"{path.name} is damaged: {found[0]}")
        if schema_version(conn) != info.schema_version or row_counts(conn) != info.rows:
            raise BackupError(f"{path.name} does not have the version or the rows it should have")


def _entry(path: Path) -> BackupEntry:
    try:
        info = BackupInfo.model_validate_json(path.with_suffix(".json").read_bytes())
    except FileNotFoundError:
        return BackupEntry(path, None, "it has no description (.json)")
    except (OSError, ValidationError) as error:
        return BackupEntry(path, None, f"its description cannot be read: {error}")
    if info.file != path.name:
        return BackupEntry(path, None, f"its description is that of {info.file}")
    return BackupEntry(path, info, None)


def _label(reason: Reason, issues: tuple[int, ...], to_version: int | None) -> str:
    if (reason is Reason.ISSUE) != bool(issues) or any(number < 1 for number in issues):
        raise BackupError("a backup for an Issue needs its number, and only such a backup has one")
    if (reason is Reason.UPGRADE) != (to_version is not None):
        raise BackupError("a backup before an upgrade needs the new version, and only that one")
    if issues:
        return f"i{issues[0]}"
    return reason.value if to_version is None else f"pre-v{to_version}"


def _discard(partial: Path) -> None:
    """Take away an unfinished copy and what SQLite may have put next to it."""
    for end in ("", "-journal", "-wal", "-shm"):
        with suppress(OSError):
            partial.with_name(partial.name + end).unlink(missing_ok=True)
