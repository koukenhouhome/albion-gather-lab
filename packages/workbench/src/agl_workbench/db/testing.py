"""For tests: a database with a few rows and two pictures, and a backup folder (Issue #137)."""

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final

import numpy as np

from agl_workbench.db.backup import BackupFolder, BackupInfo, Reason
from agl_workbench.db.files import DatabaseFiles
from agl_workbench.db.images import ImageKind, save_image
from agl_workbench.db.maintain import Restored, open_for_writing, restore
from agl_workbench.db.records import utc_text
from agl_workbench.db.schema import connect, connect_query, load_migrations, transaction
from agl_workbench.screenshot import encode

MOMENT: Final = datetime(2026, 12, 25, 1, 30, 45, tzinfo=timezone(timedelta(hours=9)))
COMMIT: Final = "abc1234"


def png(shade: int) -> bytes:
    """A small picture; another shade is another picture."""
    return encode(np.full((4, 6, 3), shade, dtype=np.uint8), "png")


class DatabaseRig:
    """`<directory>/data/db` and `<directory>/backup`; nothing exists until it is made."""

    def __init__(self, directory: Path) -> None:
        self.files = DatabaseFiles(directory / "data" / "db")
        self.backup_root = directory / "backup"
        self.folder = BackupFolder(self.backup_root, self.files)
        self.migrations = load_migrations()

    def create(self) -> None:
        """A database of the current version without rows."""
        open_for_writing(
            self.files, None, self.migrations, commit=COMMIT, moment=MOMENT
        ).conn.close()

    def write(self, sql: str, *values: object) -> None:
        with closing(connect(self.files.main)) as conn, transaction(conn):
            conn.execute(sql, values)

    def fill(self) -> None:
        """A run, a monster with a portrait, and three readings."""
        self.create()
        now = utc_text(MOMENT)
        with closing(connect(self.files.main)) as conn, transaction(conn):
            portrait = save_image(conn, self.files, png(10), ImageKind.MONSTER_PORTRAIT, MOMENT)
            name = save_image(conn, self.files, png(20), ImageKind.NAME, MOMENT)
            conn.execute("INSERT INTO runs (run_id, started_at) VALUES ('r1', ?)", (now,))
            conn.execute(
                "INSERT INTO monsters (monster_id, name, tier, name_image_id, first_seen_at, "
                "last_seen_at) VALUES (1, '偷猎者', 3, ?, ?, ?)",
                (name, now, now),
            )
            conn.execute(
                "INSERT INTO monster_versions (monster_id, max_hp, max_mp, portrait_id, "
                "first_seen_at, last_seen_at) VALUES (1, 480, 138, ?, ?, ?)",
                (portrait, now, now),
            )
        for frame in range(3):
            self.add_reading(frame)

    def add_reading(self, frame: int) -> None:
        self.write(
            "INSERT INTO observations (run_id, frame_id, subject, seen_at, name_raw, hp, "
            "monster_id) VALUES ('r1', ?, 'target', ?, '偷猎者', ?, 1)",
            frame,
            utc_text(MOMENT),
            480 - frame,
        )

    def query(self, sql: str) -> list[tuple[object, ...]]:
        with closing(connect_query(self.files.main)) as conn:
            return conn.execute(sql).fetchall()

    def content(self) -> list[str]:
        """Every row of every table as SQL, to compare two states of the database."""
        with closing(connect_query(self.files.main)) as conn:
            return list(conn.iterdump())

    def pictures(self) -> list[Path]:
        return sorted(self.files.images.glob("images/*/*.png"))

    def back_up(self, reason: Reason = Reason.MANUAL, moment: datetime = MOMENT) -> BackupInfo:
        return self.folder.create(reason, commit=COMMIT, moment=moment)

    def restore(self, name: str, moment: datetime = MOMENT) -> Restored:
        return restore(self.files, self.folder, name, self.migrations, commit=COMMIT, moment=moment)


def table_sql(conn: sqlite3.Connection) -> list[str]:
    """The definition of every table and index, to compare how two databases were built."""
    rows = conn.execute("SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY name")
    return [str(row[0]) for row in rows]
