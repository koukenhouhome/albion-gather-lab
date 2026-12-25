"""Look after the local database (Issue #137, docs/modules/database.md).

    uv run python -m agl_workbench.db status
    uv run python -m agl_workbench.db backup --reason manual
    uv run python -m agl_workbench.db backup --reason issue --issue 127 --if-changed
    uv run python -m agl_workbench.db list
    uv run python -m agl_workbench.db check [<backup file>]
    uv run python -m agl_workbench.db restore <backup file>     # the workbench must be stopped
    uv run python -m agl_workbench.db migrate                   # the workbench must be stopped
    uv run python -m agl_workbench.db docs                      # after changing the tables

The database is `<AGL_DATA_ROOT>/db/agl.db`, the backups are in `AGL_BACKUP_ROOT`; `--data-root` and
`--backup-root` replace the two. Exit codes: 0 done, 1 refused, failed, or `check` found a problem,
2 a wrong argument or a missing setting, 3 there is no database yet.
"""

import argparse
import io
import os
import sqlite3
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Final

from agl_workbench.config import BACKUP_ROOT_ENV, ConfigError
from agl_workbench.db.backup import BackupFolder, BackupInfo, Reason
from agl_workbench.db.database import local_now
from agl_workbench.db.describe import generated_part, load_meanings, replace_generated
from agl_workbench.db.files import (
    DatabaseFiles,
    DatabaseInUseError,
    NoDatabaseError,
    WriterLock,
)
from agl_workbench.db.images import bad_images, image_path, stored_images
from agl_workbench.db.maintain import open_for_writing, restore
from agl_workbench.db.schema import (
    LocalDatabaseError,
    connect_query,
    load_migrations,
    problems,
    row_counts,
    schema_version,
)

DOCUMENT: Final = Path("docs", "modules", "database.md")


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):  # Chinese paths, also when redirected
            stream.reconfigure(encoding="utf-8")
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except NoDatabaseError as error:
        print(f"no database: {error}", file=sys.stderr)
        return 3
    except (LocalDatabaseError, sqlite3.Error, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agl_workbench.db",
        description="Look after the local database (docs/modules/database.md).",
    )
    parser.add_argument("--data-root", type=Path, help="instead of AGL_DATA_ROOT")
    parser.add_argument("--backup-root", type=Path, help="instead of AGL_BACKUP_ROOT")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="version, rows, whether it is in use, the last backup")
    backup = commands.add_parser("backup", help="back up now; the workbench may be running")
    backup.add_argument("--reason", choices=("manual", "issue"), default="manual")
    backup.add_argument(
        "--issue", type=int, nargs="+", default=[], help="with --reason issue; the first names it"
    )
    backup.add_argument(
        "--if-changed",
        action="store_true",
        help="skip when the newest backup but the daily ones is the same",
    )
    commands.add_parser("list", help="the backups, newest first")
    check = commands.add_parser("check", help="check the database, or one backup, for damage")
    check.add_argument("backup", nargs="?", help="a backup file; without it the database")
    back = commands.add_parser("restore", help="replace the database with a backup")
    back.add_argument("backup", help="a backup file in the backup folder")
    commands.add_parser("migrate", help="create the database or upgrade it (backs up first)")
    commands.add_parser("docs", help=f"rewrite the generated part of {DOCUMENT.as_posix()}")
    return parser


def _run(args: argparse.Namespace) -> int:
    command: str = args.command
    if command == "docs":
        return _docs()
    files = _files(args.data_root)
    match command:
        case "status":
            return _status(files, _folder(args.backup_root, files, required=False))
        case "backup":
            return _backup(files, args)
        case "list":
            return _list(_needed_folder(args.backup_root, files))
        case "check" if args.backup is None:
            return _check(files)
        case "check":
            return _check_backup(_needed_folder(args.backup_root, files), args.backup)
        case "restore":
            return _restore(files, _needed_folder(args.backup_root, files), args.backup)
        case _:
            return _migrate(files, _folder(args.backup_root, files, required=False))


def _files(given: Path | None) -> DatabaseFiles:
    root = given or os.environ.get("AGL_DATA_ROOT")
    if not root:
        raise ConfigError("AGL_DATA_ROOT is not set; it names the data directory (ADR 0006)")
    if not Path(root).is_dir():  # a typing error must not make a new, empty database
        raise ConfigError(f"the data directory {root} does not exist")
    return DatabaseFiles(Path(root) / "db")


def _folder(given: Path | None, files: DatabaseFiles, *, required: bool) -> BackupFolder | None:
    root = given or os.environ.get(BACKUP_ROOT_ENV)
    if root:
        return BackupFolder(Path(root), files)
    if required:
        raise ConfigError(
            f"{BACKUP_ROOT_ENV} is not set; it names the backup folder (docs/modules/database.md)"
        )
    return None


def _needed_folder(given: Path | None, files: DatabaseFiles) -> BackupFolder:
    folder = _folder(given, files, required=True)
    assert folder is not None
    return folder


def _status(files: DatabaseFiles, folder: BackupFolder | None) -> int:
    known = len(load_migrations())
    with closing(connect_query(files.existing())) as conn:
        version, rows = schema_version(conn), row_counts(conn)
    print(f"database:  {files.main}")
    print(f"version:   {version} (this program: {known})")
    print(f"in use:    {'yes, by the workbench or a command' if _in_use(files) else 'no'}")
    print("rows:      " + ", ".join(f"{table} {count}" for table, count in rows.items()))
    if folder is None:
        print(f"backups:   none, {BACKUP_ROOT_ENV} is not set")
        return 0
    newest = folder.newest()
    print(f"backups:   {folder.root}")
    print(f"newest:    {'none yet' if newest is None else newest.file}")
    if folder.root.drive == files.directory.resolve().drive:
        print("warning:   the backups are on the same drive as the database")
    return 0


def _in_use(files: DatabaseFiles) -> bool:
    try:
        with WriterLock(files):
            return False
    except DatabaseInUseError:
        return True


def _backup(files: DatabaseFiles, args: argparse.Namespace) -> int:
    reason, issues = Reason(args.reason), tuple(int(number) for number in args.issue)
    if (reason is Reason.ISSUE) != bool(issues) or any(number < 1 for number in issues):
        raise ConfigError("--reason issue needs --issue <number>, and --issue needs that reason")
    files.existing()
    folder = _needed_folder(args.backup_root, files)
    if args.if_changed and (same := folder.unchanged_since()) is not None:
        print(f"skipped: nothing has changed since {same.file}")
        return 0
    info = folder.create(reason, commit=_commit(), moment=local_now(), issues=issues)
    print(f"backed up: {folder.root / info.file} (checked)")
    print(f"rows {sum(info.rows.values())}, pictures {info.images}, {info.size_bytes} bytes")
    _say_missing(info.images_missing)
    return 0


def _list(folder: BackupFolder) -> int:
    entries = folder.entries()
    if not entries:
        print(f"no backups in {folder.root}")
    for entry in entries:
        info = entry.info
        if info is None:
            print(f"{entry.path.name}  NOT USABLE: {entry.problem}")
        else:
            print(f"{info.file}  {_summary(info)}")
    return 0


def _summary(info: BackupInfo) -> str:
    issues = "".join(f" #{number}" for number in info.issues)
    return (
        f"{info.reason}{issues}, version {info.schema_version}, "
        f"{sum(info.rows.values())} rows, {info.size_bytes / 1000:.0f} kB, commit {info.commit}"
    )


def _check(files: DatabaseFiles) -> int:
    with closing(connect_query(files.existing())) as conn:
        found = problems(conn)
        images = stored_images(conn)
    found += [
        f"picture missing or changed: {image_path(sha256)}"
        for sha256 in bad_images(images, files.images)
    ]
    for problem in found:
        print(f"PROBLEM  {problem}")
    print(f"{files.main}: {len(found)} problem(s), {len(images)} picture(s) checked")
    return 1 if found else 0


def _check_backup(folder: BackupFolder, given: str) -> int:
    info = folder.verify(folder.find(given))
    print(f"ok: {info.file} ({_summary(info)})")
    return 0


def _restore(files: DatabaseFiles, folder: BackupFolder, given: str) -> int:
    migrations = load_migrations()
    done = restore(files, folder, given, migrations, commit=_commit(), moment=local_now())
    print(f"restored: {done.info.file} ({_summary(done.info)}), checked")
    if done.previous is not None:
        print(f"the database before it: {folder.root / done.previous.file}")
    if done.set_aside is not None:
        print(f"the database before it was damaged; its files are in {done.set_aside}")
    print(f"pictures fetched from the backup: {done.images_copied}")
    _say_missing(done.images_missing)
    if done.info.schema_version < len(migrations):
        print("it has an older version; the workbench upgrades it at its next start")
    return 0


def _migrate(files: DatabaseFiles, folder: BackupFolder | None) -> int:
    migrations = load_migrations()
    with WriterLock(files):
        opened = open_for_writing(files, folder, migrations, commit=_commit(), moment=local_now())
        opened.conn.close()
    if opened.backup is not None:
        print(f"backup before the upgrade: {opened.backup.file}")
    print(f"{files.main} has version {len(migrations)}")
    return 0


def _docs() -> int:
    repository = Path(__file__).resolve().parents[5]
    document = repository / DOCUMENT
    old = document.read_text(encoding="utf-8")
    new = replace_generated(old, generated_part(load_migrations(), load_meanings()))
    if new != old:
        document.write_text(new, encoding="utf-8", newline="\n")
    print(f"{document}: {'unchanged' if new == old else 'updated'}")
    return 0


def _say_missing(paths: Sequence[str]) -> None:
    for path in paths:
        print(f"warning: picture missing: {path}", file=sys.stderr)


def _commit() -> str:
    from agl_workbench.service import running_commit  # heavy: only when a backup needs it

    return running_commit()


if __name__ == "__main__":
    sys.exit(main())
