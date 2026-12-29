"""The archive inside the workbench: it collects without a lease, and nothing depends on it (Issue
#127, criteria 1, 2, 6 and 12)."""

import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agl_agent.ocr import TextRecognizer
from agl_agent.policy import FightRule
from agl_agent.state.combat import KeptBaseline, Watched
from agl_agent.state.combat.testing import Skills, draw_hud
from agl_agent.zone.testing import draw_zone
from agl_contracts import AuditOutcome, HudReading, KeyTap
from agl_io.capture import Frame, Pixels
from agl_io.input import Reason
from agl_workbench.archive.monitor import ArchiveMonitor
from agl_workbench.archive.testing import SCAVENGER, draw_name, draw_target, read_drawn
from agl_workbench.avatars import AvatarFiles
from agl_workbench.combat import CombatMonitor
from agl_workbench.db.database import Database
from agl_workbench.db.testing import COMMIT, MOMENT, DatabaseRig
from agl_workbench.testing import BASE_URL, RUN_ID, WorkbenchRig, ready_to_act
from agl_workbench.web import create_app

TIMEOUT_S = 10
HOPE = "Prospector's Hope"
READS = read_drawn({SCAVENGER: SCAVENGER})


def no_model() -> TextRecognizer:
    raise RuntimeError("onnxruntime is not installed")


type Start = Callable[..., WorkbenchRig]


@pytest.fixture
def db(tmp_path: Path) -> DatabaseRig:
    return DatabaseRig(tmp_path)


@pytest.fixture
def start(db: DatabaseRig, tmp_path: Path) -> Iterator[Start]:
    """A started workbench that sees the game, with a real database."""
    rigs: list[WorkbenchRig] = []

    def make(
        recognizer: Callable[[], TextRecognizer] = lambda: READS, queue_size: int = 256
    ) -> WorkbenchRig:
        database = Database(
            db.files,
            None,
            commit=COMMIT,
            queue_size=queue_size,
            now=lambda: MOMENT,
            say=lambda _: None,
        )
        rig = WorkbenchRig(tmp_path / "bench", database, recognizer)
        rig.workbench.start()
        rig.see_game()
        rigs.append(rig)
        return rig

    yield make
    for rig in rigs:
        rig.workbench.close()


def draw_fight() -> Pixels:
    """Attacked by the creature of `draw_target`."""
    image = draw_hud(glow=True, target_hp="171/171", skills=Skills.READY)
    image[18:80, 257:457] = draw_target()[18:80, 257:457]
    return image


def look(rig: WorkbenchRig, pixels: Pixels, count: int = 1) -> HudReading:
    reading = None
    for _ in range(count):
        rig.clock.advance(0.05)
        rig.push(pixels=pixels)
        reading = rig.workbench.combat.look_once()
    assert reading is not None
    return reading


def settled(rig: WorkbenchRig) -> None:
    """Every job so far is done."""
    done = threading.Event()
    assert rig.workbench.database is not None
    assert rig.workbench.database.submit(lambda _: done.set())
    assert done.wait(TIMEOUT_S)


def archive_of(rig: WorkbenchRig) -> ArchiveMonitor:
    archive = rig.workbench.archive
    assert archive is not None
    return archive


def newest(rig: WorkbenchRig) -> Frame:
    frame = rig.eyes.latest()
    assert frame is not None
    return frame


# --- collecting -----------------------------------------------------------------------------------


def test_a_target_is_archived_while_nobody_holds_the_lease(start: Start, db: DatabaseRig) -> None:
    rig = start()
    look(rig, draw_hud(), 5)
    reading = look(rig, draw_target(), 30)
    settled(rig)
    assert rig.workbench.status().input.lease_holder is None
    assert db.query("SELECT name, tier, status FROM monsters") == [(SCAVENGER, 3, "confirmed")]
    assert db.query("SELECT max_hp, max_mp FROM monster_versions") == [(171, 71)]
    ((run_id, first_frame),) = db.query("SELECT run_id, first_frame_id FROM encounters")
    assert run_id == RUN_ID
    assert isinstance(first_frame, int)
    assert 0 < reading.frame.frame_id - first_frame < 30
    assert len(db.pictures()) == 2, "the name and the portrait, once each"
    look(rig, draw_target(), 100)
    settled(rig)
    assert len(db.pictures()) == 2


def test_an_encounter_is_filed_under_the_current_map(start: Start, db: DatabaseRig) -> None:
    """The zone monitor (#92) writes the map's row and tells the archive its name."""
    rig = start()
    for _ in range(3):
        rig.clock.advance(0.5)
        rig.push(pixels=draw_zone(HOPE))
        rig.workbench.zones.look_once()
    look(rig, draw_target(), 30)
    settled(rig)
    assert db.query("SELECT m.name FROM encounters e JOIN maps m USING (map_id)") == [(HOPE,)]


ATTACKS = {FightRule.ATTACK_BASIC, FightRule.ATTACK_SKILL}


def fight(rig: WorkbenchRig, zone: str) -> list[FightRule]:
    """What the counterattack rules say in a fight on `zone`, in order."""
    look(rig, draw_hud(skills=Skills.READY), 60)
    for _ in range(3):
        rig.clock.advance(0.5)
        rig.push(pixels=draw_zone(zone))
        rig.workbench.zones.look_once()
    said: list[FightRule] = []
    for _ in range(12):
        look(rig, draw_fight())
        settled(rig)
        view = rig.workbench.fight_shadow.view()
        if view.last is not None and view.last.fight == view.fights:
            said.append(FightRule(view.last.rule))
    return list(dict.fromkeys(said))


def test_the_shadow_rules_wait_until_the_archive_has_confirmed_the_target(start: Start) -> None:
    """The archive (#127) and the map (#92) answer the counterattack rules (#139). They still press
    nothing: what they would do is only written down."""
    rig = start()
    first = fight(rig, HOPE)
    assert first[0] is FightRule.WAIT_TARGET, "a creature never seen before"
    assert ATTACKS & set(first), "confirmed after a few looks"
    assert fight(rig, HOPE)[0] is not FightRule.WAIT_TARGET, "known from the last time"


def test_the_shadow_rules_never_attack_a_target_whose_name_cannot_be_read(start: Start) -> None:
    rig = start(no_model)
    said = fight(rig, HOPE)
    assert said
    assert not ATTACKS & set(said)


def test_the_shadow_rules_play_a_fight_on_any_known_map(start: Start) -> None:
    """They press nothing, so they need no authorisation, only a map to write down."""
    rig = start()
    look(rig, draw_target(), 30)
    settled(rig)
    said = fight(rig, "Fractured Ground")
    assert FightRule.FIGHT_MAP_NOT_ALLOWED not in said
    assert ATTACKS & set(said)


def test_the_rules_can_ask_whether_the_target_is_confirmed(start: Start) -> None:
    """The question of the counterattack rules (#139)."""
    rig = start()
    reading = look(rig, draw_target(), 5)
    archive = archive_of(rig)
    assert archive.identify(newest(rig), reading.target) is None, "not known yet"
    look(rig, draw_target(), 30)
    settled(rig)
    reading = look(rig, draw_target("95/171"))
    known = archive.identify(newest(rig), reading.target)
    assert known is not None
    assert (known.name, known.tier, known.confirmed) == (SCAVENGER, 3, True)
    assert archive.identify(newest(rig), None) is None
    other = draw_target()
    other[20:42, 338:450, :3] = draw_name("瘦削的采集者")
    reading = look(rig, other)
    assert archive.identify(newest(rig), reading.target) is None, "the name decides at once"


def test_what_is_known_survives_a_restart(start: Start) -> None:
    first = start()
    look(first, draw_target(), 30)
    first.workbench.close()
    second = start(no_model)
    reading = look(second, draw_target(), 5)
    settled(second)
    known = archive_of(second).identify(newest(second), reading.target)
    assert known is not None
    assert known.confirmed


# --- nothing depends on it ------------------------------------------------------------------------


def test_without_the_text_model_it_collects_candidates(
    start: Start, db: DatabaseRig, capsys: pytest.CaptureFixture[str]
) -> None:
    rig = start(no_model)
    look(rig, draw_target(), 80)
    settled(rig)
    assert db.query("SELECT name, tier, status FROM monsters") == [(None, 3, "candidate")]
    problem = archive_of(rig).status().names_problem
    assert problem is not None
    assert "onnxruntime" in problem
    assert capsys.readouterr().err.count("names cannot be read") == 1


def test_a_name_never_decides_whether_there_is_a_target(start: Start) -> None:
    """The guard takes the lease for a target frame whose name nobody can read (criterion 6)."""
    rig = start(no_model)
    ready_to_act(rig)
    rig.push(pixels=draw_target())
    assert rig.workbench.guard_once() is Reason.ENGAGED


def test_a_failing_archive_changes_nothing_else(
    start: Start, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(*_: object) -> None:
        raise OSError("no")

    monkeypatch.setattr("agl_workbench.archive.evidence.Look.cut", broken)
    rig = start()
    assert look(rig, draw_target(), 5).target is not None
    assert rig.workbench.combat.view().problem is None
    assert archive_of(rig).status().problem == "OSError: no"
    assert capsys.readouterr().err.count("the archive missed a look") == 1


def test_the_workbench_works_while_the_database_does_not_answer(start: Start) -> None:
    """Criterion 12: looks, lease, guard and input go on; the lost jobs are counted."""
    rig = start(queue_size=4)
    settled(rig)
    hang, started = threading.Event(), threading.Event()

    def wait(_: object) -> None:
        started.set()
        hang.wait(TIMEOUT_S)

    assert rig.workbench.database is not None
    try:
        assert rig.workbench.database.submit(wait)
        assert started.wait(TIMEOUT_S)
        look(rig, draw_target(), 100)
        assert rig.workbench.database.status().dropped > 0
        look(rig, draw_hud(), 50)
        snapshot_id = ready_to_act(rig)
        result = rig.workbench.act(KeyTap(scan_code=0x1E), snapshot_id, "press a", "test", 100)
        assert result.outcome is AuditOutcome.EXECUTED
        rig.push(pixels=draw_target())
        assert rig.workbench.guard_once() is Reason.ENGAGED
    finally:
        hang.set()


def test_a_full_queue_drops_looks_and_never_waits(db: DatabaseRig, start: Start) -> None:
    """On its own thread, while reading a name hangs."""
    rig, hang = start(), threading.Event()

    def slow() -> TextRecognizer:
        hang.wait(TIMEOUT_S)
        return READS

    database = rig.workbench.database
    assert database is not None
    archive = ArchiveMonitor(database, slow, run_id="r9", queue_size=2)
    archive.start()
    watched: list[tuple[Frame, Watched]] = []

    def keep(frame: Frame, seen: Watched, _: object, __: KeptBaseline | None) -> None:
        watched.append((frame, seen))

    monitor = CombatMonitor(
        rig.eyes.latest,
        AvatarFiles(rig.config.avatars_dir),
        run_id="r9",
        watch=(keep,),
        background=False,
    )
    for _ in range(5):
        rig.clock.advance(0.05)
        rig.push(pixels=draw_target())
        monitor.look_once()
    try:
        for frame, seen in watched:
            archive.see(frame, seen, MOMENT, None)
        assert archive.status().dropped == 3
    finally:
        hang.set()
    archive.close()
    assert archive.status().encounters == 1


# --- what the user sees ---------------------------------------------------------------------------


def test_the_overview_shows_the_archive(start: Start) -> None:
    rig = start(no_model)
    look(rig, draw_target(), 80)
    settled(rig)
    with TestClient(create_app(rig.workbench, rig.config), base_url=BASE_URL) as client:
        page = client.get("/").text
    assert "怪物档案" in page
    assert "已确认 0 种，候选 1 种，这次运行遇到 1 次" in page
    assert "读不了名称，新的怪停在候选" in page
