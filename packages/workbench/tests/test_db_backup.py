"""Backups: whole, checked, named, and pruned without touching anything else (Issue #137,
criteria 4 and 6)."""

import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from agl_workbench.db import backup as backup_module
from agl_workbench.db.backup import BackupError, BackupFolder, BackupInfo, Reason
from agl_workbench.db.files import NoDatabaseError
from agl_workbench.db.schema import connect, connect_file, transaction
from agl_workbench.db.testing import COMMIT, MOMENT, DatabaseRig


@pytest.fixture
def db(tmp_path: Path) -> DatabaseRig:
    rig = DatabaseRig(tmp_path)
    rig.fill()
    return rig


def names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir() if path.is_file())


def test_a_backup_is_described_and_stands_on_its_own(db: DatabaseRig) -> None:
    info = db.back_up()
    assert names(db.backup_root) == [
        "agl-20261225-013045-manual.db",
        "agl-20261225-013045-manual.json",
    ]
    assert (info.reason, info.commit, info.created_at) == (Reason.MANUAL, COMMIT, MOMENT)
    assert (info.rows["observations"], info.rows["monsters"], info.images) == (3, 1, 2)
    path = db.backup_root / info.file
    assert db.folder.verify(path) == info
    with closing(connect_file(path)) as conn:
        assert list(conn.iterdump()) == db.content()
    assert names(db.backup_root)[0] == info.file, "opening a backup leaves nothing next to it"
    copied = {p.name: p.read_bytes() for p in db.backup_root.glob("images/*/*.png")}
    assert copied == {p.name: p.read_bytes() for p in db.pictures()}


@pytest.mark.parametrize(
    ("reason", "issues", "version", "name"),
    [
        (Reason.ISSUE, (127,), None, "agl-20261225-013045-i127.db"),
        (Reason.ISSUE, (81, 116), None, "agl-20261225-013045-i81.db"),
        (Reason.DAILY, (), None, "agl-20261225-013045-daily.db"),
        (Reason.UPGRADE, (), 2, "agl-20261225-013045-pre-v2.db"),
        (Reason.RESTORE, (), None, "agl-20261225-013045-pre-restore.db"),
    ],
)
def test_the_name_says_when_and_why(
    db: DatabaseRig, reason: Reason, issues: tuple[int, ...], version: int | None, name: str
) -> None:
    info = db.folder.create(reason, commit=COMMIT, moment=MOMENT, issues=issues, to_version=version)
    assert (info.file, info.issues) == (name, issues)
    assert db.folder.entries()[0].info == info


def test_two_backups_in_one_second_get_two_names(db: DatabaseRig) -> None:
    assert db.back_up().file == "agl-20261225-013045-manual.db"
    assert db.back_up().file == "agl-20261225-013046-manual.db"


def test_a_backup_while_the_workbench_writes_is_whole(db: DatabaseRig) -> None:
    stop, written = threading.Event(), 0

    def write() -> None:
        nonlocal written
        with closing(connect(db.files.main)) as conn:
            conn.execute("PRAGMA wal_autocheckpoint = 0")  # the rows stay in agl.db-wal
            while not stop.is_set():
                with transaction(conn):
                    conn.execute(
                        "INSERT INTO observations (run_id, frame_id, subject, seen_at) VALUES "
                        "('r1', ?, 'self', '2026-12-25T00:00:00.000+00:00')",
                        (written,),
                    )
                written += 1

    writer = threading.Thread(target=write)
    writer.start()
    try:
        while written < 20:
            pass
        before = written
        info = db.back_up()
        after = written
    finally:
        stop.set()
        writer.join()
    assert before + 3 <= info.rows["observations"] <= after + 1 + 3
    db.folder.verify(db.backup_root / info.file)


def test_new_pictures_only_are_copied(db: DatabaseRig) -> None:
    db.back_up()
    kept = next(db.backup_root.glob("images/*/*.png"))
    written = kept.stat().st_mtime_ns
    db.back_up()
    assert kept.stat().st_mtime_ns == written


def test_a_lost_picture_is_reported_and_does_not_stop_the_backup(db: DatabaseRig) -> None:
    lost = db.pictures()[0]
    lost.unlink()
    info = db.back_up()
    assert info.images_missing == (lost.relative_to(db.files.images).as_posix(),)
    assert db.back_up().images == 2


def test_there_is_nothing_to_back_up_without_a_database(tmp_path: Path) -> None:
    with pytest.raises(NoDatabaseError):
        DatabaseRig(tmp_path).back_up()


@pytest.mark.parametrize("step", ["copy_images", "write_whole", "sha256_of"])
def test_a_failure_leaves_nothing_that_looks_like_a_backup(
    db: DatabaseRig, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    def full(*_: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(backup_module, step, full)
    with pytest.raises(BackupError, match="No space left"):
        db.back_up()
    assert names(db.backup_root) == []


def test_a_failure_to_give_the_real_name_leaves_nothing(
    db: DatabaseRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: object) -> None:
        raise PermissionError(13, "in use")

    monkeypatch.setattr("os.rename", refuse)
    with pytest.raises(BackupError, match="in use"):
        db.back_up()
    assert names(db.backup_root) == []


def test_a_damaged_database_is_not_backed_up(db: DatabaseRig) -> None:
    with closing(sqlite3.connect(db.files.main, autocommit=True)) as conn:
        conn.execute("DELETE FROM runs")  # foreign keys are off in a plain connection
    with pytest.raises(BackupError, match="missing row of runs"):
        db.back_up()
    assert names(db.backup_root) == []


def test_a_backup_folder_that_is_not_there(db: DatabaseRig, tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("not a folder", encoding="utf-8")
    folder = BackupFolder(blocked / "backup", db.files)
    assert folder.entries() == []
    with pytest.raises(BackupError, match="no backup was made"):
        folder.create(Reason.MANUAL, commit=COMMIT, moment=MOMENT)


def test_the_backup_folder_must_be_absolute_and_elsewhere(db: DatabaseRig) -> None:
    with pytest.raises(BackupError, match="absolute"):
        BackupFolder(Path("backup"), db.files)
    with pytest.raises(BackupError, match="inside"):
        BackupFolder(db.files.directory / "backup", db.files)


# --- only backups, and only in the backup folder -----------------------------------------------


def test_find_takes_a_name_or_a_path_in_the_folder(db: DatabaseRig) -> None:
    path = db.backup_root / db.back_up().file
    assert db.folder.find(path.name) == path
    assert db.folder.find(str(path)) == path


def test_find_refuses_everything_else(db: DatabaseRig, tmp_path: Path) -> None:
    name = db.back_up().file
    outside = tmp_path / name
    outside.write_bytes(b"x")
    (db.backup_root / "notes.db").write_bytes(b"x")
    for given in (
        str(outside),
        f"../{name}",
        f"..\\{name}",
        str(db.backup_root / ".." / name),
        str(db.files.main),
        "notes.db",
        name.replace("manual", "other"),
        name.replace("013045", "013046"),
        name.replace(".db", ".json"),
        "",
    ):
        with pytest.raises(BackupError):
            db.folder.find(given)


@pytest.mark.parametrize("damage", ["content", "size", "description", "no description", "name"])
def test_a_changed_backup_is_not_used(db: DatabaseRig, damage: str) -> None:
    path = db.backup_root / db.back_up().file
    described = path.with_suffix(".json")
    if damage == "content":
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
    elif damage == "size":
        path.write_bytes(path.read_bytes()[:-4096])
    elif damage == "description":
        described.write_text("{", encoding="utf-8")
    elif damage == "no description":
        described.unlink()
    else:
        path = path.rename(path.with_name("agl-20261225-013045-daily.db"))
        described.rename(path.with_suffix(".json"))
    with pytest.raises(BackupError):
        db.folder.verify(path)


# --- daily backups -------------------------------------------------------------------------------


def daily(db: DatabaseRig, moment: datetime) -> BackupInfo:
    return db.back_up(Reason.DAILY, moment)


def test_pruning_keeps_the_newest_dailies_and_everything_else(db: DatabaseRig) -> None:
    old = MOMENT - timedelta(days=400)
    others = [
        db.back_up(Reason.MANUAL, old),
        db.back_up(Reason.RESTORE, old),
        db.folder.create(Reason.ISSUE, commit=COMMIT, moment=old, issues=(1,)),
        db.folder.create(Reason.UPGRADE, commit=COMMIT, moment=old, to_version=2),
    ]
    dailies = [daily(db, MOMENT + timedelta(days=day)) for day in (3, 0, 4, 1, 2)]
    strangers = [
        "agl-20200101-000000-daily.db",  # no description: not known to be ours
        "agl-20200101-000000-daily.db.bak",
        "copy of agl-20200101-000000-daily.db",
        "agl-2020-daily.db",
        "important.txt",
    ]
    for name in strangers:
        (db.backup_root / name).write_bytes(b"x")
    pictures = sorted(db.backup_root.glob("images/*/*.png"))
    assert db.folder.prune_daily(keep=2) == [
        "agl-20261227-013045-daily.db",
        "agl-20261226-013045-daily.db",
        "agl-20261225-013045-daily.db",
    ]
    kept = [info.file for info in others] + [dailies[0].file, dailies[2].file]
    described = [name.replace(".db", ".json") for name in kept]
    assert names(db.backup_root) == sorted(kept + described + strangers)
    assert sorted(db.backup_root.glob("images/*/*.png")) == pictures
    assert db.folder.prune_daily(keep=2) == []


def test_a_manual_backup_renamed_to_daily_is_not_pruned(db: DatabaseRig) -> None:
    path = db.backup_root / db.back_up().file
    renamed = path.rename(path.with_name("agl-20261225-013045-daily.db"))
    path.with_suffix(".json").rename(renamed.with_suffix(".json"))
    assert db.folder.prune_daily(keep=0) == []
    assert renamed.is_file()


def test_has_daily_looks_at_the_day_only(db: DatabaseRig) -> None:
    db.back_up(Reason.MANUAL)
    assert not db.folder.has_daily(MOMENT.date())
    daily(db, MOMENT)
    assert db.folder.has_daily(MOMENT.date())
    assert not db.folder.has_daily((MOMENT + timedelta(days=1)).date())


def test_the_newest_backup_is_found_by_its_time(db: DatabaseRig) -> None:
    db.back_up(Reason.RESTORE, MOMENT + timedelta(hours=1))
    db.back_up(Reason.MANUAL, MOMENT)
    newest = db.folder.newest()
    assert newest is not None
    assert newest.reason is Reason.RESTORE
