"""The tables and their upgrades (Issue #137, criterion 2)."""

import hashlib
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from agl_workbench.db.backup import BackupError
from agl_workbench.db.images import image_path
from agl_workbench.db.maintain import open_for_writing
from agl_workbench.db.records import utc_text
from agl_workbench.db.schema import (
    LocalDatabaseError,
    Migration,
    SchemaTooNewError,
    connect,
    load_migrations,
    migrate,
    problems,
    row_counts,
    schema_version,
    transaction,
)
from agl_workbench.db.testing import COMMIT, MOMENT, DatabaseRig, png, table_sql

SAMPLES = Path(__file__).parent / "data" / "db"
NEWEST = len(load_migrations())
MERGED = {
    "0001_initial": "e80df64a5c30d8586a8df98bdd435217b0a431a67388b04a8cd94337a68b5c65",
    "0002_monster_archive": "e001bb39e919e4fbc0e45edb96db6683ca134f2a9436cb45e21cfae494f655db",
}
"""SHA-256 of every merged script. A new script adds a line; a line never changes, because
databases that have run the old text would silently differ from those that run the new one."""


@pytest.fixture
def db(tmp_path: Path) -> DatabaseRig:
    return DatabaseRig(tmp_path)


def test_merged_scripts_are_never_edited() -> None:
    actual = {m.name: hashlib.sha256(m.sql.encode("utf-8")).hexdigest() for m in load_migrations()}
    assert actual == MERGED, "add a new script instead of editing one (docs/modules/database.md)"


def test_scripts_leave_transactions_to_the_program() -> None:
    for migration in load_migrations():
        code = re.sub(r"--.*", "", migration.sql)
        assert not re.search(r"\b(BEGIN|COMMIT|ROLLBACK|PRAGMA|VACUUM)\b", code, re.IGNORECASE)


def test_an_empty_database_gets_every_table(db: DatabaseRig) -> None:
    db.create()
    with closing(connect(db.files.main)) as conn:
        assert schema_version(conn) == NEWEST
        assert set(row_counts(conn)) == {
            "runs",
            "maps",
            "images",
            "characters",
            "character_versions",
            "monsters",
            "monster_versions",
            "encounters",
            "observations",
        }
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert problems(conn) == []
        tables = conn.execute("PRAGMA table_list").fetchall()
        assert all(strict for _, name, _, _, _, strict in tables if not name.startswith("sqlite_"))


@pytest.mark.parametrize("version", range(1, NEWEST + 1))
def test_a_database_of_every_older_version_upgrades_with_its_rows(version: int) -> None:
    migrations = load_migrations()
    with (
        closing(sqlite3.connect(":memory:", autocommit=True)) as old,
        closing(sqlite3.connect(":memory:", autocommit=True)) as new,
    ):
        migrate(old, migrations[:version])
        with transaction(old):
            old.executescript((SAMPLES / f"v{version}.sql").read_text(encoding="utf-8"))
        before = row_counts(old)
        assert all(before.values()), "the sample has rows for every table"
        migrate(old, migrations)
        migrate(new, migrations)
        assert schema_version(old) == NEWEST
        assert problems(old) == []
        after = row_counts(old)
        assert {name: after.get(name) for name in before} == before
        assert table_sql(old) == table_sql(new)


def next_version(db: DatabaseRig, sql: str) -> tuple[Migration, ...]:
    return (*db.migrations, Migration(NEWEST + 1, f"{NEWEST + 1:04}_next", sql))


def test_an_upgrade_backs_up_first(db: DatabaseRig) -> None:
    db.fill()
    migrations = next_version(db, "ALTER TABLE maps ADD COLUMN biome TEXT;")
    opened = open_for_writing(db.files, db.folder, migrations, commit=COMMIT, moment=MOMENT)
    with closing(opened.conn) as conn:
        assert schema_version(conn) == NEWEST + 1
        assert row_counts(conn)["observations"] == 3
    assert opened.backup is not None
    assert opened.backup.file == f"agl-20261225-013045-pre-v{NEWEST + 1}.db"
    assert opened.backup.schema_version == NEWEST
    again = open_for_writing(db.files, db.folder, migrations, commit=COMMIT, moment=MOMENT)
    again.conn.close()
    assert again.backup is None


def test_without_a_backup_there_is_no_upgrade(db: DatabaseRig, tmp_path: Path) -> None:
    db.fill()
    migrations = next_version(db, "ALTER TABLE maps ADD COLUMN biome TEXT;")
    db.backup_root.write_text("a file where the folder should be", encoding="utf-8")
    for folder in (None, db.folder):
        with pytest.raises(BackupError):
            open_for_writing(db.files, folder, migrations, commit=COMMIT, moment=MOMENT)
        assert db.query("PRAGMA user_version") == [(NEWEST,)]


@pytest.mark.parametrize(
    "sql",
    [
        "CREATE TABLE extra (a INTEGER) STRICT; CREATE TABLE extra (a INTEGER) STRICT;",
        "CREATE TABLE extra (a INTEGER) STRICT; DELETE FROM runs;",  # readings point to them
    ],
)
def test_a_script_that_fails_changes_nothing(db: DatabaseRig, sql: str) -> None:
    db.fill()
    before = db.content()
    with pytest.raises((sqlite3.Error, LocalDatabaseError)):
        open_for_writing(db.files, db.folder, next_version(db, sql), commit=COMMIT, moment=MOMENT)
    assert db.content() == before
    assert db.query("PRAGMA user_version") == [(NEWEST,)]


def test_a_newer_database_is_refused_and_left_alone(db: DatabaseRig) -> None:
    db.fill()
    db.write(f"PRAGMA user_version = {NEWEST + 1}")
    before = db.files.main.read_bytes()
    with pytest.raises(SchemaTooNewError, match=r"git pull"):
        open_for_writing(db.files, db.folder, db.migrations, commit=COMMIT, moment=MOMENT)
    assert db.files.main.read_bytes() == before


def test_a_file_of_another_program_is_refused(db: DatabaseRig) -> None:
    db.files.directory.mkdir(parents=True)
    with closing(sqlite3.connect(db.files.main, autocommit=True)) as conn:
        conn.execute("CREATE TABLE theirs (a)")
    with pytest.raises(LocalDatabaseError, match="did not create it"):
        open_for_writing(db.files, db.folder, db.migrations, commit=COMMIT, moment=MOMENT)


def test_script_names_must_be_numbered_without_gaps(tmp_path: Path) -> None:
    (tmp_path / "0001_a.sql").write_text("SELECT 1;", encoding="utf-8")
    (tmp_path / "0003_c.sql").write_text("SELECT 1;", encoding="utf-8")
    with pytest.raises(LocalDatabaseError, match="not numbered"):
        load_migrations(tmp_path)
    (tmp_path / "2_b.sql").write_text("SELECT 1;", encoding="utf-8")
    with pytest.raises(LocalDatabaseError, match="not named"):
        load_migrations(tmp_path)


T = utc_text(MOMENT)
READING = "INSERT INTO observations (run_id, frame_id, subject, seen_at) VALUES "
MONSTER = "INSERT INTO monsters (name, tier, first_seen_at, last_seen_at) VALUES "


@pytest.mark.parametrize(
    ("why", "sql"),
    [
        ("same name and tier", f"{MONSTER} ('偷猎者', 3, '{T}', '{T}')"),
        ("merged into nothing", "UPDATE monsters SET status = 'merged'"),
        ("merged into itself", "UPDATE monsters SET status = 'merged', merged_into = 1"),
        ("unknown status", "UPDATE monsters SET status = 'maybe'"),
        ("confirmed without a name", "UPDATE monsters SET status = 'confirmed', name = NULL"),
        ("confirmed without a level", "UPDATE monsters SET status = 'confirmed', tier = NULL"),
        ("a run that is not there", f"{READING} ('no', 1, 'self', '{T}')"),
        ("the same reading twice", f"{READING} ('r1', 0, 'target', '{T}')"),
        ("text in a number", "UPDATE monster_versions SET max_hp = 'many'"),
        ("a time without zone", "UPDATE runs SET ended_at = '2026-12-25T01:30:45.000'"),
        ("not JSON", "UPDATE runs SET params_json = '{'"),
        ("a path as a hash", "UPDATE images SET sha256 = '../../../etc/passwd'"),
        ("a picture in use", "DELETE FROM images"),
    ],
)
def test_the_tables_refuse(db: DatabaseRig, why: str, sql: str) -> None:
    db.fill()
    before = db.content()
    with pytest.raises(sqlite3.IntegrityError):
        db.write(sql)
    assert db.content() == before, why


def test_target_and_self_are_read_from_the_same_frame(db: DatabaseRig) -> None:
    db.fill()
    db.write(f"{READING} ('r1', 0, 'self', '{T}')")


def test_a_picture_is_kept_once_and_named_by_its_content(db: DatabaseRig) -> None:
    db.fill()
    db.write("UPDATE monsters SET name = 'x'")  # no other picture is written
    digest = hashlib.sha256(png(10)).hexdigest()
    row = db.query(f"SELECT path, width, height FROM images WHERE sha256 = '{digest}'")
    assert row == [(image_path(digest), 6, 4)]
    assert (db.files.images / image_path(digest)).read_bytes() == png(10)
    assert len(db.pictures()) == 2


def test_times_are_utc_text_that_sorts() -> None:
    assert T == "2026-12-24T16:30:45.000+00:00"
    with pytest.raises(ValueError, match="time zone"):
        utc_text(MOMENT.replace(tzinfo=None))
