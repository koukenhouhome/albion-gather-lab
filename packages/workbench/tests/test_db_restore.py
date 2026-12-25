"""Restoring: the backup's content comes back, and the present database is never lost (Issue #137,
criterion 5)."""

import os
import shutil
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import pytest

from agl_workbench.db import maintain
from agl_workbench.db.backup import BackupError
from agl_workbench.db.files import DatabaseInUseError, WriterLock
from agl_workbench.db.maintain import RestoreError, open_for_writing
from agl_workbench.db.schema import Migration, connect
from agl_workbench.db.testing import COMMIT, MOMENT, DatabaseRig

LATER = MOMENT + timedelta(hours=1)


@pytest.fixture
def db(tmp_path: Path) -> DatabaseRig:
    rig = DatabaseRig(tmp_path)
    rig.fill()
    return rig


def left_over(db: DatabaseRig) -> list[str]:
    """What is in the database's folder besides the database, its lock and its pictures."""
    usual = {"agl.db", "agl.db.lock", "images"}
    return sorted(path.name for path in db.files.directory.iterdir() if path.name not in usual)


def test_back_up_change_restore(db: DatabaseRig) -> None:
    before, pictures = db.content(), {p: p.read_bytes() for p in db.pictures()}
    name = db.back_up().file
    db.add_reading(99)
    db.write("UPDATE monsters SET name = '别的'")
    for path in pictures:
        path.unlink()
    changed = db.content()

    done = db.restore(name, LATER)

    assert db.content() == before
    assert {p: p.read_bytes() for p in db.pictures()} == pictures
    assert (done.images_copied, done.images_missing) == (2, ())
    assert done.previous is not None
    assert done.previous.file == "agl-20261225-023045-pre-restore.db"
    assert left_over(db) == []
    # The changes are not lost either: they are in the backup made just before.
    db.restore(done.previous.file, LATER + timedelta(hours=1))
    assert db.content() == changed


def test_writes_still_in_the_wal_do_not_leak_into_the_restored_database(db: DatabaseRig) -> None:
    before, name = db.content(), db.back_up().file
    conn = connect(db.files.main)
    conn.execute("PRAGMA wal_autocheckpoint = 0")
    conn.execute("UPDATE monsters SET name = '别的'")
    crashed = {part: part.read_bytes() for part in db.files.parts[:2]}
    conn.close()
    for part, data in crashed.items():  # as after a crash: a main file and its unwritten log
        part.write_bytes(data)
    assert len(crashed[db.files.parts[1]]) > 0
    done = db.restore(name, LATER)
    assert db.content() == before
    assert done.previous is not None
    assert left_over(db) == []


def test_restore_when_the_database_is_gone(db: DatabaseRig) -> None:
    before, name = db.content(), db.back_up().file
    shutil.rmtree(db.files.directory)
    done = db.restore(name)
    assert db.content() == before
    assert (done.previous, done.set_aside, done.images_copied) == (None, None, 2)


@pytest.mark.parametrize("damage", ["header", "pages", "foreign keys"])
def test_a_damaged_database_is_set_aside_not_deleted(db: DatabaseRig, damage: str) -> None:
    before, name = db.content(), db.back_up().file
    if damage == "foreign keys":
        with closing(sqlite3.connect(db.files.main, autocommit=True)) as conn:
            conn.execute("DELETE FROM runs")
    else:
        data = bytearray(db.files.main.read_bytes())
        if damage == "header":
            data[:100] = b"\x00" * 100
        else:
            data[4096:] = b"\xff" * (len(data) - 4096)
        db.files.main.write_bytes(data)
    broken = db.files.main.read_bytes()
    done = db.restore(name, LATER)
    assert db.content() == before
    assert done.previous is None
    assert done.set_aside is not None
    assert (done.set_aside / "agl.db").read_bytes() == broken
    assert left_over(db) == [done.set_aside.name]


def test_the_workbench_must_be_stopped(db: DatabaseRig) -> None:
    before, name = db.content(), db.back_up().file
    db.add_reading(99)
    changed = db.content()
    with WriterLock(db.files), pytest.raises(DatabaseInUseError, match="stop it first"):
        db.restore(name)
    assert db.content() == changed != before


def test_another_program_must_close_the_database(
    db: DatabaseRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agl_workbench.db.schema.BUSY_TIMEOUT_S", 0.1)
    name = db.back_up().file
    db.add_reading(99)
    changed = db.content()
    with closing(connect(db.files.main)) as viewer:
        viewer.execute("SELECT count(*) FROM runs").fetchone()
        with pytest.raises(RestoreError):
            db.restore(name, LATER)
        assert db.content() == changed
    assert left_over(db) == []


def test_a_bad_backup_changes_nothing(db: DatabaseRig) -> None:
    name = db.back_up().file
    path = db.backup_root / name
    path.write_bytes(path.read_bytes()[:-1])
    db.add_reading(99)
    changed = db.content()
    with pytest.raises(BackupError):
        db.restore(name, LATER)
    assert db.content() == changed
    assert [entry.path.name for entry in db.folder.entries()] == [name]


def test_a_backup_from_a_newer_program_is_refused(db: DatabaseRig) -> None:
    newest = len(db.migrations)
    db.write(f"PRAGMA user_version = {newest + 1}")
    name = db.back_up().file
    db.write(f"PRAGMA user_version = {newest}")
    before = db.content()
    with pytest.raises(RestoreError, match="git pull"):
        db.restore(name, LATER)
    assert db.content() == before


def test_without_a_backup_of_the_present_database_nothing_is_restored(
    db: DatabaseRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = db.back_up().file
    db.add_reading(99)
    changed = db.content()

    def full(*_: object, **__: object) -> None:
        raise BackupError("no backup was made: No space left on device")

    monkeypatch.setattr(db.folder, "create", full)
    with pytest.raises(RestoreError, match=r"nothing was restored: .* No space left"):
        db.restore(name, LATER)
    assert db.content() == changed
    assert left_over(db) == []


def nothing(_: sqlite3.Connection) -> None:
    """In place of a function that reads a database."""


@pytest.mark.parametrize("damaged", [False, True])
@pytest.mark.parametrize("step", ["swap", "row_counts", "schema_version"])
def test_a_failed_swap_puts_the_database_back(
    db: DatabaseRig, monkeypatch: pytest.MonkeyPatch, step: str, damaged: bool
) -> None:
    name = db.back_up().file
    db.add_reading(99)
    if damaged:
        with closing(sqlite3.connect(db.files.main, autocommit=True)) as conn:
            conn.execute("DELETE FROM runs")
    changed = db.content()
    if step == "swap":
        real_replace = os.replace

        def replace(source: Path, target: Path) -> None:
            if source.name == "agl.db.restoring":
                raise PermissionError(13, "in use")
            real_replace(source, target)

        monkeypatch.setattr("os.replace", replace)
    else:  # the check of the restored database finds something else than the backup had
        monkeypatch.setattr(maintain, step, nothing)
    with pytest.raises(RestoreError) as failed:
        db.restore(name, LATER)
    assert "could not be put back" not in str(failed.value)
    assert db.content() == changed
    assert left_over(db) == []


def test_a_program_that_holds_the_file_of_a_damaged_database(db: DatabaseRig) -> None:
    name = db.back_up().file
    broken = b"\x00" * 100 + db.files.main.read_bytes()[100:]
    db.files.main.write_bytes(broken)
    with db.files.main.open("rb"), pytest.raises(RestoreError, match="nothing was restored"):
        db.restore(name, LATER)
    assert db.files.main.read_bytes() == broken
    assert left_over(db) == []


def test_pictures_that_are_there_are_not_replaced_and_changed_ones_are(db: DatabaseRig) -> None:
    good, bad = db.pictures()
    name = db.back_up().file
    whole, written = bad.read_bytes(), good.stat().st_mtime_ns
    bad.write_bytes(b"x" * len(whole))
    assert db.restore(name, LATER).images_copied == 1
    assert bad.read_bytes() == whole
    assert good.stat().st_mtime_ns == written


def test_a_picture_nobody_has_is_reported(db: DatabaseRig) -> None:
    name = db.back_up().file
    lost = db.pictures()[0].relative_to(db.files.images)
    (db.files.images / lost).unlink()
    (db.backup_root / lost).unlink()
    done = db.restore(name, LATER)
    assert done.images_missing == (lost.as_posix(),)


def test_an_older_backup_comes_back_as_it_was_and_is_upgraded_when_opened(db: DatabaseRig) -> None:
    before, name = db.content(), db.back_up().file
    old = len(db.migrations)
    db.migrations = (
        *db.migrations,
        Migration(old + 1, "next", "ALTER TABLE maps ADD COLUMN biome TEXT;"),
    )
    assert db.restore(name, LATER).info.schema_version == old
    assert db.content() == before
    opened = open_for_writing(db.files, db.folder, db.migrations, commit=COMMIT, moment=LATER)
    opened.conn.close()
    assert opened.backup is not None
    assert db.query("PRAGMA user_version") == [(old + 1,)]
    assert db.query("SELECT count(*) FROM observations") == [(3,)]
