"""The obstacle map on the live page (Issue #178): only while asked, only shown."""

import re
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import agl_workbench
from agl_agent.motion import Shift, WorldPoint
from agl_agent.terrain import Chart, Ground, MapKeeper, Reason, Source, TerrainMapper, Unusable
from agl_agent.terrain.camera import to_ground
from agl_agent.terrain.relief import TERRAIN
from agl_io.capture import Pixels
from agl_workbench.terrain_live import (
    COLOURS,
    IDLE_S,
    LOOK_PERIOD_S,
    ORE_COLOUR,
    OUTLINED_COLOUR,
    REASONS,
    STALE_S,
    TerrainWatch,
    overlay_png,
    say,
)
from agl_workbench.testing import WorkbenchRig

STEP = 40


def _ground() -> Pixels:
    rng = np.random.default_rng(1)
    grain = np.zeros((1400, 2600), np.float32)
    for cells, strength in ((30, 25.0), (90, 30.0), (260, 25.0)):
        noise = rng.normal(0, strength, (cells, 2 * cells)).astype(np.float32)
        grain += cv2.resize(noise, (2600, 1400), interpolation=cv2.INTER_CUBIC)
    grey = np.clip(grain + 120, 0, 255).astype(np.uint8)
    return np.dstack([grey, grey, grey, np.full_like(grey, 255)])


TEXTURE = _ground()
Y, X = np.mgrid[0:1080, 0:1920].astype(np.float64)
PLACES = to_ground(np.dstack([X, Y])) + np.array([1100.0, 800.0])
"""Where on the texture each client pixel looks, as the game's tilted camera shows the ground."""


def step(rig: WorkbenchRig, at: int) -> None:
    """A quarter of a second later the picture has moved to `at`."""
    rig.clock.advance(0.25)
    x, y = (PLACES[..., i].astype(np.float32) for i in range(2))
    seen = cv2.remap(TEXTURE, x + at, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rig.push(pixels=np.asarray(seen, np.uint8))
    rig.workbench.terrain.look_once()


def walk(rig: WorkbenchRig, steps: int = 5) -> None:
    rig.open_game()
    rig.eyes.tick()
    rig.workbench.terrain.ask()
    for i in range(steps):
        step(rig, i * STEP)


def test_a_slow_look_does_not_put_off_the_next_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """After half a second on the run the picture's shift is often unknown (Issue #193)."""
    took_s = [0.1, 0.4, 0.0]
    waits: list[float] = []
    now_ns = 0

    class Stop(threading.Event):
        def wait(self, timeout: float | None = None) -> bool:
            waits.append(-1.0 if timeout is None else timeout)
            return False

    def look() -> bool:
        nonlocal now_ns
        now_ns += round(took_s.pop(0) * 1e9)
        return bool(took_s)

    monkeypatch.setattr("agl_workbench.terrain_live.threading.Event", Stop)
    watch = TerrainWatch(lambda: None, now_ns=lambda: now_ns)
    monkeypatch.undo()
    monkeypatch.setattr(watch, "look_once", look)
    watch.ask()
    watch.close()
    assert waits == pytest.approx([LOOK_PERIOD_S - 0.1, 0.0])


def test_nothing_is_worked_out_until_the_box_is_ticked(
    rig: WorkbenchRig, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[None] = []
    monkeypatch.setattr(rig.workbench.terrain, "ask", lambda: asked.append(None))
    rig.see_game()
    page = client.get("/live").text
    assert re.search(r'<input type="checkbox" id="show-terrain" name="terrain"[^>]*>', page)
    assert 'id="show-terrain" name="terrain" autocomplete="off" />' in page  # not ticked
    assert 'hx-include="#show-terrain"' in page
    assert "terrain.png" not in client.get("/live/state").text
    assert not asked
    assert "障碍图：" in client.get("/live/state?terrain=on").text
    assert asked


def test_the_map_is_drawn_over_the_frame_shown(rig: WorkbenchRig, client: TestClient) -> None:
    walk(rig)
    html = client.get("/live/state?terrain=on").text
    assert "正常更新" in html
    found = re.search(r'src="(/live/terrain\.png\?frame=\d+)"', html)
    assert found is not None
    response = client.get(found[1])
    assert response.headers["content-type"] == "image/png"
    picture = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_UNCHANGED)
    assert picture is not None
    assert picture.shape == (360, 640, 4)
    blue, green, red, alpha = (int(v) for v in picture[230, 200])
    assert green > max(blue, red)  # flat ground
    assert 0 < alpha < 255
    assert picture[1031 // 3, 932 // 3, 3] == 0  # a skill stays clear
    assert picture[1040 // 3, 1400 // 3, 3] > 0  # the ground beside the skill bar does not
    assert client.get("/live/terrain.png?frame=99999").status_code == 404


def test_measured_outlined_and_ore_have_colours_of_their_own() -> None:
    size = 600
    cells = np.full((size, size), Ground.OBSTACLE, np.uint8)
    sources = np.full((size, size), Source.PARALLAX, np.uint8)
    sources[:, 320:380] = Source.OUTLINE
    sources[:, 380:] = Source.THING
    heights = np.zeros((size, size), np.float32)
    corner = (-size // 2, -size // 2)
    chart = Chart(cells, sources, heights, corner, WorldPoint(0, 0))
    png = overlay_png(chart, Shift(0, 0), TERRAIN)
    picture = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    assert picture is not None
    seen = [tuple(picture[470 // 3, x // 3]) for x in (700, 1200, 1500)]
    assert seen == [tuple(COLOURS[i]) for i in (Ground.OBSTACLE, OUTLINED_COLOUR, ORE_COLOUR)]
    css = (Path(agl_workbench.__file__).parent / "static" / "workbench.css").read_text("utf-8")
    for name, i in (("obstacle", 2), ("walked", 3), ("outlined", 4), ("ore", 5)):
        blue, green, red, _ = COLOURS[i]
        assert re.search(rf"\.swatch\.{name} {{\s*background: rgb\({red} {green} {blue}\)", css)


def test_the_text_says_standing_still_and_how_old_the_map_is(rig: WorkbenchRig) -> None:
    walk(rig)
    for _ in range(8):
        step(rig, 4 * STEP)
    frame = rig.eyes.latest()
    assert frame is not None
    view = rig.workbench.terrain.view(frame)
    assert "站着不动，所以不更新。图是 2 秒前更新的" in view.text
    assert not view.alert
    assert view.overlay is not None


def test_an_old_picture_is_not_shown_as_new(rig: WorkbenchRig) -> None:
    walk(rig)
    rig.clock.advance(STALE_S + 1)
    frame = rig.eyes.latest()
    assert frame is not None
    view = rig.workbench.terrain.view(frame)
    assert view.alert
    assert view.overlay is None
    assert "没有新的画面" in view.text


def test_a_cleared_map_says_why(rig: WorkbenchRig) -> None:
    walk(rig)
    rig.clock.advance(0.25)
    noise = np.random.default_rng(2).integers(0, 255, (1080, 1920, 4), dtype=np.uint8)
    rig.push(pixels=noise)
    rig.workbench.terrain.look_once()
    frame = rig.eyes.latest()
    assert frame is not None
    view = rig.workbench.terrain.view(frame)
    assert view.alert
    assert "刚刚清空" in view.text
    assert "跟丢了位置" in view.text


def test_cleared_heights_are_told_from_a_cleared_map(rig: WorkbenchRig) -> None:
    walk(rig)
    state = MapKeeper()
    frame = rig.eyes.latest()
    assert frame is not None
    state.see(frame, None)
    found = state.state()
    assert found is not None
    at_s = found.look.at_s
    for reason, now, later in (
        (Reason.LITTLE_GROUND, "刚刚清空高低，走过的路还在", "3 秒前清空过高低："),
        (Reason.NEW_ZONE, "刚刚清空，重新开始", "3 秒前清空过："),
    ):
        why = Unusable(reason)
        cleared = replace(found, look=replace(found.look, seen=why), cleared=(at_s, why))
        assert now in say(cleared, at_s)[0]
        still = replace(cleared, look=replace(found.look, seen=Unusable(Reason.SHORT_WALK)))
        still = replace(still, cleared=(at_s - 3, why))
        assert later in say(still, at_s)[0]


def test_a_failed_look_shows_and_the_next_one_goes_on(
    rig: WorkbenchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    walk(rig)

    def broken(*_: object, **__: object) -> Unusable:
        raise ValueError("broken")

    with monkeypatch.context() as patch:
        patch.setattr(TerrainMapper, "see", broken)
        step(rig, 5 * STEP)
        frame = rig.eyes.latest()
        assert frame is not None
        assert rig.workbench.terrain.view(frame).text == "出错：ValueError: broken"
    step(rig, 6 * STEP)
    frame = rig.eyes.latest()
    assert frame is not None
    assert "出错" not in rig.workbench.terrain.view(frame).text


def test_the_map_ends_when_nobody_asks_any_more(rig: WorkbenchRig) -> None:
    terrain = rig.workbench.terrain
    walk(rig)
    assert terrain.look_once()
    rig.clock.advance(IDLE_S + 1)
    assert not terrain.look_once()
    terrain.ask()
    frame = rig.eyes.latest()
    assert frame is not None
    assert terrain.view(frame).text == "正在启动"


def test_the_thread_starts_with_the_first_request_and_stops() -> None:
    now = [0]
    watch = TerrainWatch(lambda: None, now_ns=lambda: now[0])
    assert not watch.running
    watch.ask()
    assert watch.running
    now[0] = int((IDLE_S + 1) * 1e9)
    deadline = time.monotonic() + 5
    while watch.running and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not watch.running
    watch.close()
    watch.ask()
    assert not watch.running


def test_every_reason_a_map_is_kept_or_cleared_has_words() -> None:
    quiet = {Reason.SHORT_WALK, Reason.LONG_WALK, Reason.FIRST_FRAME}
    assert set(REASONS) == set(Reason) - quiet
