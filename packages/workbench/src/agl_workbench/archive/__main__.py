"""The creatures' archive on the command line (Issue #127, docs/modules/monster-archive.md).

    uv run --group ocr python -m agl_workbench.archive import i46/s4-03 i60/s11-01
    uv run --group ocr python -m agl_workbench.archive import --all    # every recording; takes long
    uv run python -m agl_workbench.archive list

Recordings are read from `<AGL_DATA_ROOT>/recordings` and never changed; `--data-root` replaces
`AGL_DATA_ROOT`. The database is the one in `<AGL_DATA_ROOT>/db`; `--database <folder>` names
another folder, e.g. an empty one to try things out. `import` needs the workbench to be stopped,
`list` does not. Exit codes: 0 done, 1 refused, failed, or a recording was left out, 2 a wrong
argument or a missing setting, 3 there is no database yet.
"""

import argparse
import io
import os
import sqlite3
import sys
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Final

from agl_agent.ocr import load_recognizer
from agl_workbench.archive.importer import RecordingError, import_recording
from agl_workbench.archive.names import NameReader
from agl_workbench.archive.store import ArchiveStore
from agl_workbench.config import BACKUP_ROOT_ENV, ConfigError
from agl_workbench.db.backup import BackupFolder
from agl_workbench.db.database import local_now
from agl_workbench.db.files import DatabaseFiles, NoDatabaseError, WriterLock
from agl_workbench.db.maintain import open_for_writing
from agl_workbench.db.schema import LocalDatabaseError, connect_query, load_migrations
from agl_workbench.recordings import list_recordings

_LIST: Final = """
SELECT m.monster_id, m.status, m.merged_into, m.name, m.tier,
  strftime('%Y-%m-%d %H:%M', m.first_seen_at, 'localtime'),
  strftime('%Y-%m-%d %H:%M', m.last_seen_at, 'localtime'),
  (SELECT group_concat(max_hp || '/' || max_mp, ', ') FROM monster_versions v
    WHERE v.monster_id = m.monster_id),
  count(e.encounter_id), total(e.first_blow = 'target'), total(e.first_blow = 'us'),
  group_concat(DISTINCT maps.name),
  (SELECT run_id || ' frame ' || first_frame_id FROM encounters f
    WHERE f.monster_id = m.monster_id ORDER BY f.started_at LIMIT 1)
FROM monsters m
LEFT JOIN encounters e ON e.monster_id = m.monster_id
LEFT JOIN maps ON maps.map_id = e.map_id
GROUP BY m.monster_id ORDER BY m.monster_id
"""


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):  # Chinese names, also when redirected
            stream.reconfigure(encoding="utf-8")
    args = _parser().parse_args(argv)
    try:
        root = _data_root(args.data_root)
        files = DatabaseFiles(args.database or root / "db")
        return _list(files) if args.command == "list" else _import(root, files, args)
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
        prog="python -m agl_workbench.archive",
        description="The archive of creatures (docs/modules/monster-archive.md).",
    )
    parser.add_argument("--data-root", type=Path, help="instead of AGL_DATA_ROOT")
    parser.add_argument("--database", type=Path, help="its folder, instead of <data root>/db")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("import", help="archive recordings; the workbench must be stopped")
    add.add_argument("recordings", nargs="*", metavar="<source>/<segment>")
    add.add_argument("--all", action="store_true", help="every recording")
    commands.add_parser("list", help="the creatures in the archive")
    return parser


def _data_root(given: Path | None) -> Path:
    root = given or os.environ.get("AGL_DATA_ROOT")
    if not root:
        raise ConfigError("AGL_DATA_ROOT is not set; it names the data directory (ADR 0006)")
    if not Path(root).is_dir():
        raise ConfigError(f"the data directory {root} does not exist")
    return Path(root)


def _import(root: Path, files: DatabaseFiles, args: argparse.Namespace) -> int:
    wanted: list[str] = args.recordings
    if bool(wanted) == bool(args.all):
        raise ConfigError("name the recordings to import, or give --all")
    recordings = {
        f"{recording.source}/{recording.segment}": recording.path
        for recording in reversed(list_recordings(root / "recordings", None))  # the oldest first
        if recording.frames
    }
    if unknown := [name for name in wanted if name not in recordings]:
        raise ConfigError(f"no such recording: {', '.join(unknown)}")
    chosen = {name: path for name, path in recordings.items() if args.all or name in wanted}
    names = NameReader(lambda: load_recognizer(root))
    if not names.load():
        print("warning: without names every new creature stays a candidate", file=sys.stderr)
    backup = os.environ.get(BACKUP_ROOT_ENV)
    folder = None if backup is None or args.database else BackupFolder(Path(backup), files)
    left_out = 0
    with WriterLock(files):
        opened = open_for_writing(
            files, folder, load_migrations(), commit="import", moment=local_now()
        )
        with closing(opened.conn) as conn:
            store = ArchiveStore(files)
            for name, path in chosen.items():
                try:
                    done = import_recording(path, conn, store, names, say=_progress(name))
                except RecordingError as error:
                    left_out += 1
                    print(f"{name}: LEFT OUT: {error}", flush=True)
                    continue
                bad = f", {done.unreadable} unreadable" if done.unreadable else ""
                print(
                    f"{name}: {done.frames} frames{bad}, {done.encounters} encounter(s)", flush=True
                )
    _list(files)
    return 1 if left_out else 0


def _progress(name: str) -> Callable[[str], None]:
    return lambda text: print(f"{name}: {text}", file=sys.stderr, flush=True)


def _list(files: DatabaseFiles) -> int:
    with closing(connect_query(files.existing())) as conn:
        rows = conn.execute(_LIST).fetchall()
        encounters = conn.execute(
            "SELECT count(*), total(monster_id IS NULL) FROM encounters"
        ).fetchone()
    for row in rows:
        number, status, merged, name, tier, first, last, limits, met, theirs, ours, maps, proof = (
            row
        )
        state = f"merged into {merged}" if merged is not None else status
        print(f"{number:>4}  {name or '(name unknown)'}  level {tier or '?'}  {state}")
        print(f"      HP/MP {limits}; seen {first} to {last}")
        print(f"      {met} encounter(s): it struck first {theirs:.0f}, we did {ours:.0f}")
        print(f"      maps: {maps or 'unknown'}; first met in: {proof or 'unknown'}")
    print(
        f"{len(rows)} creature(s), {encounters[0]} encounter(s), {encounters[1]:.0f} unidentified"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
