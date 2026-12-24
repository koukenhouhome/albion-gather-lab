"""The fast look at the health bars: its pace, what it keeps, its files (Issues #134, #135)."""

import datetime
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agl_agent.state.combat import PORTRAIT_RECT, BaselineChange, KeptBaseline
from agl_agent.state.combat.testing import draw_hud
from agl_contracts import AvatarBaseline, FrameRef, HudReading, Situation, Timestamp
from agl_io.capture import Frame, Pixels
from agl_io.testing import GEOMETRY, make_frame
from agl_workbench.avatars import AvatarFiles
from agl_workbench.combat import (
    HITS_KEPT,
    LOOK_PERIOD_S,
    UNKNOWN_LEVEL_FRAMES,
    UNKNOWN_LEVEL_LOOKS,
    CombatMonitor,
)
from agl_workbench.evidence import frame_path
from agl_workbench.live import LiveMonitor, combat_lines
from agl_workbench.testing import RUN_ID, WorkbenchRig

LOOK_S = 0.05
QUIET_LOOKS = 70


def look(rig: WorkbenchRig, pixels: Pixels) -> HudReading:
    """A new frame 50 ms later, and one look at it."""
    rig.clock.advance(LOOK_S)
    rig.push(pixels=pixels)
    reading = rig.workbench.combat.look_once()
    assert reading is not None
    return reading


@pytest.fixture
def watching(rig: WorkbenchRig) -> WorkbenchRig:
    """In the game for some quiet seconds: the numbers are believed and a baseline is taken."""
    rig.see_game()
    for _ in range(QUIET_LOOKS):
        look(rig, draw_hud())
    return rig


# --- what a look gives -------------------------------------------------------------------------


def test_the_newest_frame_is_read_once(watching: WorkbenchRig) -> None:
    reading = look(watching, draw_hud())
    assert reading.situation is Situation.NO_TARGET
    assert reading.hp is not None
    assert (reading.hp.current, reading.hp.maximum) == (2307, 2307)
    newest = watching.eyes.latest()
    assert newest is not None
    assert reading.frame == newest.meta.ref
    assert reading.ts == newest.meta.ts
    assert watching.workbench.combat.look_once() is reading  # no new frame: nothing to do
    assert watching.workbench.combat.reading() is reading


def test_a_hit_is_listed_newest_first_in_its_last_revision(watching: WorkbenchRig) -> None:
    look(watching, draw_hud(hp="2278/2307", glow=True))
    look(watching, draw_hud(hp="2278/2307", glow=True, red=True))  # confirms it
    look(watching, draw_hud(hp="2249/2307", glow=True, red=True))
    second, first = watching.workbench.combat.view().hits
    assert (first.damage, first.revision, first.flash) == (29, 1, True)
    assert (second.damage, second.revision) == (29, 0)


def test_only_the_last_hits_are_kept(watching: WorkbenchRig) -> None:
    for _ in range(HITS_KEPT + 5):
        look(watching, draw_hud(hp="2278/2307"))
        look(watching, draw_hud(hp="2249/2307"))
        look(watching, draw_hud())
    hits = watching.workbench.combat.view().hits
    assert len(hits) == HITS_KEPT
    assert hits[0].ts.monotonic_ns > hits[-1].ts.monotonic_ns


def test_without_a_picture_there_is_no_reading(rig: WorkbenchRig) -> None:
    assert rig.workbench.combat.look_once() is None
    assert rig.workbench.combat.view().reading is None


def test_a_failing_look_is_shown_and_the_next_one_goes_on(
    rig: WorkbenchRig, capsys: pytest.CaptureFixture[str]
) -> None:
    rig.see_game()
    frames: list[Frame | Exception] = [RuntimeError("no frame"), RuntimeError("no frame")]

    def latest() -> Frame | None:
        if frames:
            raise frames.pop()  # pyright: ignore[reportGeneralTypeIssues]
        return rig.eyes.latest()

    monitor = CombatMonitor(
        latest, AvatarFiles(rig.config.avatars_dir), run_id=RUN_ID, background=False
    )
    assert monitor.look_once() is None
    assert monitor.look_once() is None
    assert monitor.view().problem == "RuntimeError: no frame"
    assert capsys.readouterr().err.count("the combat look failed") == 1  # said once, not each time
    assert monitor.look_once() is not None
    assert monitor.view().problem is None


# --- 20 looks a second (criterion 4) ---------------------------------------------------------


def test_the_loop_keeps_its_pace_and_never_makes_up_for_lost_time(tmp_path: Path) -> None:
    """On the real clock with a new frame for every look; one look takes far too long."""
    image = draw_hud()
    calls: list[float] = []
    lock = threading.Lock()

    def latest() -> Frame | None:
        with lock:
            calls.append(time.perf_counter())
            number = len(calls)
        if number == 10:
            time.sleep(0.3)
        return make_frame(number, time.monotonic_ns(), GEOMETRY, image)

    monitor = CombatMonitor(latest, AvatarFiles(tmp_path), run_id=RUN_ID)
    monitor.start()
    time.sleep(1.5)
    monitor.close()
    gaps = np.diff(calls)
    assert len(calls) >= 1.2 / LOOK_PERIOD_S * 0.7  # the pace itself is measured, not tested in CI
    assert np.sort(gaps)[1] > LOOK_PERIOD_S * 0.4  # no burst after the slow look


def test_the_thread_starts_and_stops_with_the_workbench(tmp_path: Path) -> None:
    rig = WorkbenchRig(tmp_path)
    rig.workbench._background = True  # pyright: ignore[reportPrivateUsage]
    rig.workbench.start()
    thread = rig.workbench.combat._thread  # pyright: ignore[reportPrivateUsage]
    assert thread is not None
    assert thread.is_alive()
    rig.workbench.close()
    assert not thread.is_alive()


# --- the avatar baselines on disk (criterion 3) ------------------------------------------------


def test_the_baseline_is_a_picture_and_a_record(watching: WorkbenchRig) -> None:
    (record_file,) = watching.config.avatars_dir.glob("*.json")
    record = AvatarBaseline.model_validate_json(record_file.read_bytes())
    assert record_file.with_suffix(".png").is_file()
    assert record.run_id == RUN_ID
    avatar = watching.workbench.combat.view().avatar
    assert avatar is not None
    (kept,) = AvatarFiles(watching.config.avatars_dir).load()
    assert kept.record == record == avatar.record
    assert (kept.portrait == avatar.portrait).all()


def test_the_next_run_starts_with_the_baseline_of_the_last(
    watching: WorkbenchRig, tmp_path: Path
) -> None:
    rig = WorkbenchRig(tmp_path)  # the same data directory
    rig.see_game()
    look(rig, draw_hud(glow=True, red=True))  # it starts in a fight
    avatar = rig.workbench.combat.view().avatar
    assert avatar is not None
    assert avatar.record.run_id == RUN_ID
    assert len(list(rig.config.avatars_dir.glob("*.png"))) == 1


def test_another_avatar_adds_a_pair_and_leaves_the_old_one_alone(watching: WorkbenchRig) -> None:
    before = {p.name: p.read_bytes() for p in watching.config.avatars_dir.glob("*.png")}
    for _ in range(QUIET_LOOKS):
        look(watching, draw_hud(avatar=(60, 160, 60)))
    after = {p.name: p.read_bytes() for p in watching.config.avatars_dir.glob("*.png")}
    assert len(after) == 2
    assert before.items() <= after.items()


def test_a_broken_baseline_is_left_out_and_left_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    files = AvatarFiles(tmp_path)
    files.save(BaselineChange(baseline("good"), new=True))
    files.save(BaselineChange(baseline("cut-off"), new=True))
    (tmp_path / "cut-off.png").write_bytes(b"not a picture")
    (tmp_path / "nonsense.json").write_text("{}", encoding="utf-8")
    assert [kept.record.baseline_id for kept in files.load()] == ["good"]
    said = capsys.readouterr().err
    assert "cut-off" in said
    assert "nonsense" in said
    assert len(list(tmp_path.iterdir())) == 5


def baseline(name: str) -> KeptBaseline:
    now = datetime.datetime(2026, 12, 25, 1, 0, tzinfo=datetime.UTC)
    record = AvatarBaseline(
        baseline_id=name,
        run_id=RUN_ID,
        ts=Timestamp(monotonic_ns=2, session_ns=1),
        frame=FrameRef(frame_id=1),
        taken_at=now,
        last_seen_at=now,
        redness=28.0,
    )
    return KeptBaseline(
        record, np.full((PORTRAIT_RECT.height, PORTRAIT_RECT.width, 3), 90, dtype=np.uint8)
    )


# --- a level nobody knows (Issue #135) ------------------------------------------------------------


def test_a_target_of_unknown_level_has_one_frame_saved(watching: WorkbenchRig) -> None:
    for _ in range(UNKNOWN_LEVEL_LOOKS * 3 - 1):
        look(watching, draw_hud(target_hp="171/171", level=None))
    reading = look(watching, draw_hud(target_hp="171/171", level=None))
    assert reading.target is not None
    assert reading.target.level is None
    (saved,) = watching.workbench.frames_dir.glob("*.png")
    first = reading.frame.frame_id - 2 * UNKNOWN_LEVEL_LOOKS
    assert saved == frame_path(watching.config.frames_dir, RUN_ID, first)


def test_only_so_many_of_them_are_saved(watching: WorkbenchRig) -> None:
    for _ in range(UNKNOWN_LEVEL_FRAMES + 3):
        for _ in range(UNKNOWN_LEVEL_LOOKS):
            look(watching, draw_hud(target_hp="171/171", level=None))
        look(watching, draw_hud())
    assert len(list(watching.workbench.frames_dir.glob("*.png"))) == UNKNOWN_LEVEL_FRAMES


# --- the live page -----------------------------------------------------------------------------


def test_the_live_page_shows_the_reading_and_the_hits(
    rig: WorkbenchRig, client: TestClient
) -> None:
    rig.see_game()
    assert "左上角没有玩家名牌" in _shown(rig, client)
    for _ in range(QUIET_LOOKS):
        look(rig, draw_hud())
    assert "没有目标" in _shown(rig, client)
    for _ in range(3):
        look(rig, draw_hud(glow=True, target_hp="95/171"))
    look(rig, draw_hud(hp="2278/2307", glow=True, red=True, target_hp="95/171"))
    html = _shown(rig, client)
    assert "战斗中" in html
    assert "HP 2278/2307，MP 352/352" in html
    assert "等级 3，HP 95/171，MP 71/71" in html
    assert "掉 29（2307 → 2278），变红，置信度" in html
    newest = rig.eyes.latest()
    assert newest is not None
    assert f'href="/frames/{RUN_ID}/{newest.meta.frame_id}"' in html


def _shown(rig: WorkbenchRig, client: TestClient) -> str:
    rig.workbench.combat.look_once()
    return client.get("/live/state").text


def test_a_picture_of_another_size_is_said_to_be_that(rig: WorkbenchRig) -> None:
    rig.see_game()
    rig.workbench.combat.look_once()
    view = rig.workbench.combat.view()
    now_ns = rig.workbench.now_ns()
    situation = combat_lines(view, now_ns, (3840, 2160))[0]
    assert situation.text == "读不了：画面是 3840x2160，只校准过 1920x1080"
    assert situation.alert
    assert combat_lines(view, now_ns, (1920, 1080))[0].text == "左上角没有玩家名牌"


def test_an_old_reading_is_marked_as_old(watching: WorkbenchRig) -> None:
    live = LiveMonitor(watching.workbench)
    assert not any(line.alert for line in live.view().combat)
    watching.clock.advance(2)
    (late,) = [line for line in live.view().combat if line.alert]
    assert "已经停了" in late.text


def test_unread_numbers_say_why(watching: WorkbenchRig) -> None:
    look(watching, draw_hud(target_hp="171/171"))
    lines = {line.name: line.text for line in LiveMonitor(watching.workbench).view().combat}
    assert "HP 未知（new_maximum，读到 171/171）" in lines["目标"]
