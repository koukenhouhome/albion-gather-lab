"""Which zone the player is in, as the rest of the workbench asks it (Issue #92)."""

import json
import threading
from collections.abc import Iterator
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agl_agent.ocr import OcrGroupMissingError, TextRecognizer
from agl_agent.ocr.testing import FakeTextRecognizer
from agl_agent.zone.reader import LEARN_SCENES
from agl_agent.zone.testing import draw_zone
from agl_contracts import ZoneReading
from agl_io.capture import Frame
from agl_workbench.db.database import Database
from agl_workbench.db.maps import record_map
from agl_workbench.db.schema import connect, transaction
from agl_workbench.db.testing import COMMIT, MOMENT, DatabaseRig
from agl_workbench.evidence import frame_path
from agl_workbench.testing import RUN_ID, WorkbenchRig
from agl_workbench.zone_files import ZoneFiles
from agl_workbench.zones import LAST_SEEN_EVERY_S, STALE_S, UNKNOWN_LOOKS, ZoneMonitor

HOPE, GROUND = "Prospector's Hope", "Fractured Ground"
NEW = "Amber Hollow"


def read_new() -> TextRecognizer:
    return FakeTextRecognizer(lambda _: NEW)


def look(rig: WorkbenchRig, name: str | None, scene: int = 0) -> ZoneReading:
    """A new frame half a second later, and one look at it."""
    rig.clock.advance(0.5)
    rig.push(pixels=draw_zone(name, scene))
    reading = rig.workbench.zones.look_once()
    assert reading is not None
    return reading


def learn(rig: WorkbenchRig) -> None:
    for scene in range(1, LEARN_SCENES + 1):
        look(rig, NEW, scene)


@pytest.fixture
def seeing(rig: WorkbenchRig) -> WorkbenchRig:
    rig.see_game()
    return rig


@pytest.fixture
def db(tmp_path: Path) -> DatabaseRig:
    return DatabaseRig(tmp_path / "store")


@pytest.fixture
def database(db: DatabaseRig) -> Iterator[Database]:
    database = Database(db.files, None, commit=COMMIT, now=lambda: MOMENT, say=lambda _: None)
    database.start()
    yield database
    database.close()


# --- the two questions --------------------------------------------------------------------------


def test_the_zone_and_whether_it_allows_self_defence(seeing: WorkbenchRig) -> None:
    zones = seeing.workbench.zones
    assert (zones.current(), zones.in_allowed_zone()) == (None, False)  # before the first look
    for _ in range(2):
        look(seeing, HOPE)
        assert (zones.current(), zones.in_allowed_zone()) == (None, False)
    look(seeing, HOPE)
    current = zones.current()
    assert current is not None
    assert (current.name, current.tier) == (HOPE, 3)
    assert zones.in_allowed_zone()

    look(seeing, None)
    assert (zones.current(), zones.in_allowed_zone()) == (None, False)
    for _ in range(3):
        look(seeing, GROUND)
    current = zones.current()
    assert current is not None
    assert (current.name, zones.in_allowed_zone()) == (GROUND, False)


def test_an_old_picture_is_no_answer(seeing: WorkbenchRig) -> None:
    for _ in range(3):
        look(seeing, HOPE)
    seeing.clock.advance(STALE_S - 0.1)
    assert seeing.workbench.zones.in_allowed_zone()
    seeing.clock.advance(0.2)
    zones = seeing.workbench.zones
    zones.look_once()  # the same frame: nothing new to say
    assert (zones.current(), zones.in_allowed_zone()) == (None, False)
    assert zones.status().unknown_because == "no_picture"


def test_a_frame_is_counted_once(seeing: WorkbenchRig) -> None:
    look(seeing, HOPE)
    for _ in range(5):
        seeing.workbench.zones.look_once()
    assert seeing.workbench.zones.current() is None


def test_a_failing_look_leaves_the_zone_unknown(
    seeing: WorkbenchRig, capsys: pytest.CaptureFixture[str]
) -> None:
    failing = False

    def latest() -> Frame | None:
        if failing:
            raise RuntimeError("no frame")
        return seeing.eyes.latest()

    store = ZoneFiles(seeing.config.zones_dir)
    monitor = ZoneMonitor(latest, store, run_id=RUN_ID, now_ns=seeing.clock.now_ns)
    for _ in range(3):
        look(seeing, HOPE)
        monitor.look_once()
    assert monitor.in_allowed_zone()
    failing = True
    assert (monitor.look_once(), monitor.look_once()) == (None, None)
    assert not monitor.in_allowed_zone()
    assert monitor.status().problem == "RuntimeError: no frame"
    assert capsys.readouterr().err.count("the zone look failed") == 1  # said once, not each time
    failing = False
    look(seeing, HOPE)
    monitor.look_once()
    assert monitor.status().problem is None


# --- what is kept --------------------------------------------------------------------------------


def test_a_learned_zone_is_known_to_the_next_run(tmp_path: Path) -> None:
    first = WorkbenchRig(tmp_path, recognizer=read_new)
    first.see_game()
    learn(first)
    current = first.workbench.zones.current()
    assert current is not None
    assert current.name == NEW
    (file,) = first.config.zones_dir.glob("*.json")
    record = json.loads(file.read_text(encoding="utf-8"))
    assert (record["name"], record["tier"], record["run_id"]) == (NEW, 3, RUN_ID)
    assert file.name.startswith("amber-hollow-")
    assert file.with_suffix(".png").is_file()

    second = WorkbenchRig(tmp_path)  # without the text recogniser
    second.see_game()
    for _ in range(3):
        look(second, NEW, scene=7)
    current = second.workbench.zones.current()
    assert current is not None
    assert (current.name, current.tier) == (NEW, 3)


def test_a_broken_picture_is_left_out(
    seeing: WorkbenchRig, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = seeing.config.zones_dir
    directory.mkdir()
    (directory / "broken.json").write_text("{", encoding="utf-8")
    for _ in range(3):
        look(seeing, HOPE)
    assert seeing.workbench.zones.current() is not None
    assert "broken.json is left out" in capsys.readouterr().err


def test_zones_get_one_row_each(db: DatabaseRig, database: Database, tmp_path: Path) -> None:
    rig = WorkbenchRig(tmp_path / "data", database=database, recognizer=read_new)
    rig.see_game()
    for _ in range(5):
        look(rig, HOPE)
    look(rig, None)
    learn(rig)
    look(rig, None)
    for _ in range(3):
        look(rig, HOPE)
    database.close()
    assert db.query("SELECT name, tier FROM maps ORDER BY map_id") == [(HOPE, 3), (NEW, 3)]


def test_an_unconfirmed_name_gets_no_row(
    db: DatabaseRig, database: Database, tmp_path: Path
) -> None:
    rig = WorkbenchRig(tmp_path / "data", database=database, recognizer=read_new)
    rig.see_game()
    for _ in range(2):
        look(rig, HOPE)
    look(rig, None)
    for scene in range(1, LEARN_SCENES):
        look(rig, NEW, scene)
    database.close()
    assert db.query("SELECT count(*) FROM maps") == [(0,)]


def test_the_last_seen_time_is_written_once_a_minute(seeing: WorkbenchRig) -> None:
    moments = iter(MOMENT + timedelta(minutes=minute) for minute in range(100))
    jobs = 0

    class Counting(Database):
        def submit(self, job: object) -> bool:
            nonlocal jobs
            jobs += 1
            return False  # e.g. no database: asking again every look would count it as lost

    monitor = ZoneMonitor(
        seeing.eyes.latest,
        ZoneFiles(seeing.config.zones_dir),
        run_id=RUN_ID,
        database=Counting(DatabaseRig(seeing.config.data_root).files, None),
        now_ns=seeing.clock.now_ns,
        wall=lambda: next(moments),
    )
    for _ in range(3 + round(LAST_SEEN_EVERY_S / 0.5)):
        look(seeing, HOPE)
        monitor.look_once()
    assert jobs == 2


def test_a_map_row_keeps_its_id_its_tier_and_the_widest_times(db: DatabaseRig) -> None:
    db.create()
    with closing(connect(db.files.main)) as conn, transaction(conn):
        later, earlier = MOMENT + timedelta(hours=1), MOMENT - timedelta(hours=1)
        map_id = record_map(conn, HOPE, None, MOMENT)
        assert record_map(conn, HOPE, 3, later) == map_id
        assert record_map(conn, HOPE, None, earlier) == map_id
        assert record_map(conn, GROUND, 3, MOMENT) != map_id
    assert db.query("SELECT tier, first_seen_at, last_seen_at FROM maps WHERE map_id = 1") == [
        (3, "2026-12-24T15:30:45.000+00:00", "2026-12-24T17:30:45.000+00:00")
    ]


def test_the_frame_of_an_unread_zone_is_saved_once(tmp_path: Path) -> None:
    def missing() -> TextRecognizer:
        raise OcrGroupMissingError("onnxruntime is not installed")

    rig = WorkbenchRig(tmp_path, recognizer=missing)
    rig.see_game()
    frames = [look(rig, NEW).frame.frame_id for _ in range(3 * UNKNOWN_LOOKS)]
    saved = [
        frame for frame in frames if frame_path(rig.config.frames_dir, RUN_ID, frame).is_file()
    ]
    assert saved == [frames[UNKNOWN_LOOKS - 1]]


# --- the page and the thread ----------------------------------------------------------------------


def test_the_page_says_the_zone_or_why_not(client: TestClient, rig: WorkbenchRig) -> None:
    rig.see_game()
    look(rig, None)
    assert "没有小地图下方那一行" in client.get("/").text
    look(rig, NEW)
    text = client.get("/").text
    assert "文字识别用不了" in text
    for _ in range(3):
        look(rig, HOPE)
    text = client.get("/").text
    assert "Prospector&#39;s Hope（等级 3）" in text
    assert "可以自卫" in text


def test_the_thread_looks_on_its_own(seeing: WorkbenchRig) -> None:
    looked = threading.Event()

    def latest() -> Frame | None:
        looked.set()
        return None

    monitor = ZoneMonitor(latest, ZoneFiles(seeing.config.zones_dir), run_id=RUN_ID)
    monitor.start()
    assert looked.wait(10)
    monitor.close()
