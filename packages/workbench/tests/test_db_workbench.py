"""The database inside the workbench: one bounded thread that nothing else depends on (Issue #137,
criteria 3 and 6)."""

import json
import shutil
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agl_contracts import Actor, AuditOutcome, KeyTap
from agl_workbench.db.backup import Reason
from agl_workbench.db.database import Database
from agl_workbench.db.files import WriterLock
from agl_workbench.db.records import Job
from agl_workbench.db.schema import connect_query
from agl_workbench.db.testing import COMMIT, MOMENT, DatabaseRig
from agl_workbench.status import NO_BACKUP_ROOT, DatabaseStatus
from agl_workbench.testing import BASE_URL, RUN_ID, WorkbenchRig, ready_to_act
from agl_workbench.web import create_app

TIMEOUT_S = 10


@pytest.fixture
def db(tmp_path: Path) -> DatabaseRig:
    return DatabaseRig(tmp_path)


@pytest.fixture
def said() -> list[str]:
    return []


@pytest.fixture
def open_database(db: DatabaseRig, said: list[str]) -> Iterator[Callable[..., Database]]:
    """Makes databases with the rig's files and clock; closes them at the end."""
    opened: list[Database] = []

    def make(backup_root: Path | None = db.backup_root, queue_size: int = 8) -> Database:
        database = Database(
            db.files,
            backup_root,
            commit=COMMIT,
            queue_size=queue_size,
            now=lambda: MOMENT,
            say=said.append,
        )
        opened.append(database)
        return database

    yield make
    for database in opened:
        database.close()


def settle(database: Database) -> DatabaseStatus:
    """Close it, which finishes the waiting jobs, and return its last status."""
    database.close(TIMEOUT_S)
    return database.status()


def wait_ready(database: Database) -> None:
    ready = threading.Event()
    assert database.submit(lambda _: ready.set())
    assert ready.wait(TIMEOUT_S)


def wait_for(event: threading.Event, started: threading.Event | None = None) -> Job:
    """A job that hangs, like a disk that does not answer."""

    def job(_: sqlite3.Connection) -> None:
        if started is not None:
            started.set()
        event.wait(TIMEOUT_S)

    return job


def add_map(name: str) -> Job:
    def job(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT INTO maps (name, first_seen_at, last_seen_at) VALUES (?, ?, ?)",
            (name, "2026-12-25T00:00:00.000+00:00", "2026-12-25T00:00:00.000+00:00"),
        )

    return job


type Make = Callable[..., Database]


def test_jobs_are_written_in_order_on_one_thread(db: DatabaseRig, open_database: Make) -> None:
    database = open_database()
    threads: set[str] = set()

    def note(_: sqlite3.Connection) -> None:
        threads.add(threading.current_thread().name)

    database.start()
    for name in ("a", "b", "c"):
        assert database.submit(add_map(name))
    assert database.submit(note)
    status = settle(database)
    assert db.query("SELECT name FROM maps ORDER BY map_id") == [("a",), ("b",), ("c",)]
    assert (status.failed, status.dropped, status.problem) == (0, 0, None)
    assert threads == {"agl-db"}


def test_a_failed_job_is_undone_counted_and_does_not_stop_the_next(
    db: DatabaseRig, open_database: Make, said: list[str]
) -> None:
    def half(conn: sqlite3.Connection) -> None:
        add_map("half")(conn)
        add_map("half")(conn)

    database = open_database()
    database.start()
    for job in (half, half, add_map("whole")):
        assert database.submit(job)
    status = settle(database)
    assert db.query("SELECT name FROM maps") == [("whole",)]
    assert status.failed == 2
    assert status.problem is not None
    assert "UNIQUE" in status.problem
    assert len([line for line in said if "a write failed" in line]) == 1, "said once, not twice"


def test_a_full_disk_loses_rows_and_nothing_else(db: DatabaseRig, open_database: Make) -> None:
    def no_more_pages(conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA max_page_count = 1")  # SQLite takes the present size instead

    def big(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT INTO runs (run_id, started_at, commit_sha) VALUES "
            "('big', '2026-12-25T00:00:00.000+00:00', hex(zeroblob(1000000)))"
        )

    database = open_database()
    database.start()
    for job in (no_more_pages, big, add_map("small")):
        assert database.submit(job)
    status = settle(database)
    assert status.problem is not None
    assert "disk is full" in status.problem
    assert db.query("SELECT count(*) FROM runs") == [(0,)]
    assert db.query("SELECT name FROM maps") == [("small",)]


def test_a_full_queue_refuses_at_once(db: DatabaseRig, open_database: Make) -> None:
    database, hang = open_database(queue_size=2), threading.Event()
    database.start()
    wait_ready(database)
    try:
        started = threading.Event()
        database.submit(wait_for(hang, started))
        assert started.wait(TIMEOUT_S)
        assert [database.submit(add_map(name)) for name in "abcd"] == [True, True, False, False]
        assert (database.status().waiting, database.status().dropped) == (2, 2)
    finally:
        hang.set()
    settle(database)
    assert db.query("SELECT name FROM maps") == [("a",), ("b",)]
    assert not database.submit(add_map("late")), "closed"


def test_only_one_process_writes(db: DatabaseRig, open_database: Make, said: list[str]) -> None:
    with WriterLock(db.files):
        database = open_database()
        database.start()
        status = settle(database)
    assert status.state == "unavailable"
    assert status.problem is not None
    assert "in use" in status.problem
    assert not db.files.main.exists()
    assert said[-1].startswith("warning: running without the database")


# --- nothing in the workbench depends on it ------------------------------------------------------


def works_as_usual(rig: WorkbenchRig) -> None:
    """Stop, lease, input, audit log and decisions, as without a database."""
    snapshot_id = ready_to_act(rig)
    result = rig.workbench.act(KeyTap(scan_code=0x1E), snapshot_id, "press a", "test", 100)
    assert result.outcome is AuditOutcome.EXECUTED
    assert rig.workbench.status().input.lease_holder is not None
    rig.workbench.emergency_stop(Actor.CLAUDE, "test")
    status = rig.workbench.status().input
    assert (status.emergency_stopped, status.lease_holder) == (True, None)
    assert status.audit_problem is None
    assert {record.outcome for record in rig.audit.records} >= {
        AuditOutcome.EXECUTED,
        AuditOutcome.TRIPPED,
    }


def test_the_workbench_works_while_the_database_hangs(
    db: DatabaseRig, open_database: Make, tmp_path: Path
) -> None:
    database, hang = open_database(queue_size=2), threading.Event()
    rig = WorkbenchRig(tmp_path / "bench", database)
    rig.workbench.start()
    wait_ready(database)
    try:
        started = threading.Event()
        database.submit(wait_for(hang, started))
        assert started.wait(TIMEOUT_S)
        for _ in range(4):
            database.submit(wait_for(hang))
        works_as_usual(rig)
        status = database.status()
        assert (status.waiting, status.dropped) == (2, 2), "it hung all the time"
    finally:
        hang.set()
    rig.workbench.close()


def test_the_workbench_works_without_a_usable_database(
    db: DatabaseRig, open_database: Make, tmp_path: Path
) -> None:
    db.files.directory.mkdir(parents=True)
    db.files.main.write_bytes(b"not a database, but the user's file" * 100)
    before = db.files.main.read_bytes()
    database = open_database()
    rig = WorkbenchRig(tmp_path / "bench", database)
    works_as_usual(rig)
    rig.workbench.close()
    status = database.status()
    assert status.state == "unavailable"
    assert status.dropped >= 1
    assert db.files.main.read_bytes() == before


def test_a_run_is_recorded_from_start_to_close(
    db: DatabaseRig, open_database: Make, tmp_path: Path
) -> None:
    rig = WorkbenchRig(tmp_path / "bench", open_database())
    rig.workbench.start()
    rig.workbench.close()
    with closing(connect_query(db.files.main)) as conn:
        rows = conn.execute(
            "SELECT run_id, commit_sha, tree_version > 0, ended_at >= started_at, params_json "
            "FROM runs"
        ).fetchall()
    assert [row[:4] for row in rows] == [(RUN_ID, "abc1234", 1, 1)]
    assert json.loads(rows[0][4])["agent"]["node_done"]["player"]["space"] == "client_px"


# --- the daily backup ----------------------------------------------------------------------------


def start_once(database: Database) -> DatabaseStatus:
    database.start()
    return settle(database)


def test_the_first_start_of_a_day_backs_up(db: DatabaseRig, open_database: Make) -> None:
    db.fill()
    for day in range(1, 31):
        db.back_up(Reason.DAILY, MOMENT - timedelta(days=day))
    status = start_once(open_database())
    assert status.last_backup == "agl-20261225-013045-daily.db"
    assert status.backup_problem is None
    dailies = [entry.path.name for entry in db.folder.entries()]
    assert len(dailies) == 30
    assert "agl-20261125-013045-daily.db" not in dailies, "the oldest made room"
    start_once(open_database())
    assert [entry.path.name for entry in db.folder.entries()] == dailies, "once a day"


def test_an_old_backup_that_cannot_be_deleted_is_only_mentioned(
    db: DatabaseRig, open_database: Make, said: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: object) -> list[str]:
        raise PermissionError(13, "in use")

    monkeypatch.setattr("agl_workbench.db.backup.BackupFolder.prune_daily", refuse)
    status = start_once(open_database())
    assert (status.state, status.backup_problem) == ("closed", None)
    assert status.last_backup == "agl-20261225-013045-daily.db"
    assert "could not be deleted" in said[-1]


def test_a_lost_database_is_not_replaced_silently(
    db: DatabaseRig, open_database: Make, said: list[str]
) -> None:
    db.fill()
    name = db.back_up().file
    shutil.rmtree(db.files.directory)
    start_once(open_database())
    assert f"restore {name}" in "\n".join(said)


def test_without_a_backup_place_it_only_says_so(
    db: DatabaseRig, open_database: Make, said: list[str]
) -> None:
    database = open_database(backup_root=None)
    database.start()
    database.submit(add_map("a"))
    status = settle(database)
    assert db.query("SELECT name FROM maps") == [("a",)]
    assert status.backup_problem == NO_BACKUP_ROOT
    assert said[-1] == f"warning: no daily backup: {NO_BACKUP_ROOT}"


@pytest.mark.parametrize("wrong", ["a file is in the way", "a relative path"])
def test_an_unusable_backup_place_does_not_stop_the_database(
    db: DatabaseRig, open_database: Make, said: list[str], wrong: str
) -> None:
    blocked = db.backup_root
    blocked.parent.mkdir(parents=True, exist_ok=True)
    blocked.write_text("x", encoding="utf-8")
    database = open_database(blocked if wrong.startswith("a file") else Path("backup"))
    database.start()
    database.submit(add_map("a"))
    status = settle(database)
    assert db.query("SELECT name FROM maps") == [("a",)]
    assert status.backup_problem is not None
    assert status.last_backup is None
    assert "warning: no daily backup" in said[-1]


# --- what the user sees --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("backup", "text"),
    [(True, "最近的备份 agl-20261225-013045-daily.db"), (False, "没有备份位置")],
)
def test_the_overview_shows_the_database(
    db: DatabaseRig, open_database: Make, tmp_path: Path, backup: bool, text: str
) -> None:
    database = open_database(db.backup_root if backup else None)
    rig = WorkbenchRig(tmp_path / "bench", database)
    with TestClient(create_app(rig.workbench, rig.config), base_url=BASE_URL) as client:
        wait_ready(database)
        page = client.get("/").text
    assert "能写，结构版本 1" in page
    assert text in page


def test_the_overview_shows_why_there_is_no_database(
    db: DatabaseRig, open_database: Make, tmp_path: Path
) -> None:
    with WriterLock(db.files):
        database = open_database()
        rig = WorkbenchRig(tmp_path / "bench", database)
        with TestClient(create_app(rig.workbench, rig.config), base_url=BASE_URL) as client:
            settle(database)
            page = client.get("/").text
    assert "用不了，其他功能照常" in page
